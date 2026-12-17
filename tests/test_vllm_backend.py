import json
import os
import signal
import stat
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.request
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

from clemcore.backends import ModelSpec
from clemcore.backends.vllm_api import find_free_port
from clemcore.cli import run

# Stand-in for `vllm serve <model> --host H --port P ...`. Logs what it sees to $FAKE_VLLM_LOG.
# $FAKE_VLLM_MODE: "ok" (ready after 0.5s) or "fail" (prints an error and exits).
FAKE_VLLM = '''#!{python}
import json, os, subprocess, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

log_path = os.environ["FAKE_VLLM_LOG"]
def log(**event):
    with open(log_path, "a") as f:
        f.write(json.dumps(event) + chr(10))

argv = sys.argv[1:]
log(event="start", argv=argv)
if os.environ.get("FAKE_VLLM_MODE") == "fail":
    print("Traceback: unrecognized argument --bad-setting", file=sys.stderr)
    sys.exit(2)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
log(event="child", pid=child.pid)
ready_at = time.time() + 0.5

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        answers = {{"/version": {{"version": "0.9.9"}},
                   "/v1/models": {{"data": [{{"id": "org/fake", "max_model_len": 4096}}]}}}}
        if self.path in answers and time.time() >= ready_at:
            data = json.dumps(answers[self.path]).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_response(200 if time.time() >= ready_at else 503)
        self.end_headers()
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        log(event="request", ready=time.time() >= ready_at, port=port, body=body)
        # "think": reply with reasoning; "long": cut off by the token limit, with an empty answer
        text = body["messages"][-1]["content"]
        message = {{"role": "assistant", "content": "pong"}}
        finish = "stop"
        if text == "think":
            message.update(reasoning="hmm", reasoning_content="hmm")  # new and old vLLM field names
        if text == "long":
            message.update(content=None, reasoning="hmm, still thinking")
            finish = "length"
        reply = {{"id": "1", "object": "chat.completion", "created": 0, "model": body["model"],
                 "choices": [{{"index": 0, "finish_reason": finish, "message": message}}]}}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

port = int(argv[argv.index("--port") + 1])
ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''

MESSAGES = [{"role": "user", "content": "ping"}]


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class VLLMBackendTestCase(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.log = self.dir / "fake_vllm.log"
        self.bin = self.dir / "bin"
        self.bin.mkdir()
        fake = self.bin / "vllm"
        fake.write_text(FAKE_VLLM.format(python=sys.executable))
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        # a bystander that must survive everything
        self.bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(self.bystander.kill)

        self.env = patch.dict(os.environ, {"PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}",
                                           "FAKE_VLLM_LOG": str(self.log), "FAKE_VLLM_MODE": "ok"})
        self.env.start()
        self.addCleanup(self.env.stop)
        cwd = os.getcwd()
        os.chdir(self.dir)  # the model registry is read from here
        self.addCleanup(os.chdir, cwd)
        self.addCleanup(self.kill_leftovers)

    def kill_leftovers(self):
        for event in self.events("child"):
            if alive(event["pid"]):
                os.kill(event["pid"], signal.SIGKILL)

    def events(self, kind):
        if not self.log.exists():
            return []
        lines = [json.loads(line) for line in self.log.read_text().splitlines()]
        return [e for e in lines if e["event"] == kind]

    def register(self, **model_config):
        entry = {"model_name": "fake", "model_id": "org/fake", "backend": "vllm", "model_config": model_config}
        (self.dir / "model_registry.json").write_text(json.dumps([entry]))

    def register_all(self, *entries):
        (self.dir / "model_registry.json").write_text(json.dumps(
            [{"backend": "vllm", **entry} for entry in entries]))

    def play(self, games=("g1", "g2"), models=("fake",), on_game=None, batch_size=1, save_run_file=False):
        """Run cli.run with stand-in games; on_game(models) is called once per game."""
        def fake_dispatch(benchmark, instances, player_models, callbacks, **kwargs):
            callbacks.on_benchmark_start(SimpleNamespace(game_path="", game_name="g"))
            on_game(player_models)

        on_game = on_game or (lambda player_models: player_models[0].generate_response(MESSAGES))
        specs = [MagicMock(**{"__getitem__.return_value": g}) for g in games]
        with ExitStack() as stack:
            stack.enter_context(patch("clemcore.cli.dispatch.run", fake_dispatch))
            stack.enter_context(patch("clemcore.cli.GameRegistry")).from_directories_and_cwd_files \
                .return_value.get_game_specs_that_unify_with.side_effect = [[s] for s in specs]
            keep = ["ResultsFolder", "RunFileSaver", "GameBenchmarkCallbackList"] if save_run_file else []  # real, to read run.json
            for name in ["GameBenchmark", "GameInstances", "ResultsFolder", "GameBenchmarkCallbackList",
                         "InstanceFileSaver", "ExperimentFileSaver", "InteractionsFileSaver", "RunFileSaver",
                         "PlayerFileSaver", "SignalFileSaver"]:
                if name not in keep:
                    stack.enter_context(patch(f"clemcore.cli.{name}"))
            run(list(games), list(models), gen_args=dict(temperature=0.0, max_tokens=10), batch_size=batch_size,
                results_dir_path=self.dir / "results")

    def read_run_file(self):
        return json.loads(next((self.dir / "results").rglob("run.json")).read_text())

    def assert_server_stopped(self, skip=0):
        """All servers started by the run are gone; skip the first few children (stand-ins started by the test)."""
        deadline = time.time() + 5
        for child in [e["pid"] for e in self.events("child")][skip:]:
            while alive(child) and time.time() < deadline:
                time.sleep(0.05)
            self.assertFalse(alive(child), "server child process is still running")
        self.assertIsNone(self.bystander.poll(), "an unrelated process was stopped")

    def test_one_server_for_two_games_and_no_request_before_ready(self):
        self.register()
        self.play()
        self.assertEqual(len(self.events("start")), 1)
        requests = self.events("request")
        self.assertEqual(len(requests), 2)
        self.assertTrue(all(r["ready"] for r in requests))
        self.assert_server_stopped()

    def test_self_play_shares_one_server_and_the_next_run_gets_a_fresh_one(self):
        self.register()
        for run_number in (1, 2):
            self.play(games=("g1",), models=("fake", "fake"),
                      on_game=lambda models: (self.assertIs(models[0], models[1]),
                                              [m.generate_response(MESSAGES) for m in models]))
            self.assertEqual(len(self.events("start")), run_number)
            self.assert_server_stopped()
        self.assertEqual(len(self.events("request")), 4)

    def test_two_different_managed_models_fail_before_any_server_starts(self):
        self.register_all({"model_name": "fake", "model_id": "org/fake"},
                          {"model_name": "other", "model_id": "org/other"})
        same_model_other_settings = ModelSpec(model_name="fake", model_config={"timeout": 5})
        for second in ("other", same_model_other_settings):
            with self.assertRaises(ValueError) as cm:
                self.play(models=("fake", second))
            self.assertIn("base_url", str(cm.exception))
        self.assertEqual(self.events("start"), [])

    def test_local_and_remote_player_each_use_their_own_server(self):
        port = find_free_port()
        remote = subprocess.Popen([str(self.bin / "vllm"), "serve", "org/remote", "--port", str(port)])
        self.addCleanup(remote.kill)
        wait_for_health(port)
        self.register_all({"model_name": "fake", "model_id": "org/fake"},
                          {"model_name": "remote", "model_id": "org/remote",
                           "model_config": {"base_url": f"http://127.0.0.1:{port}/v1"}})
        self.play(games=("g1",), models=("fake", "remote", "fake"), batch_size=4,
                  on_game=lambda models: [m.generate_response(MESSAGES) for m in models])
        starts = {e["argv"][1]: e["argv"][e["argv"].index("--port") + 1] for e in self.events("start")}
        self.assertEqual(len(starts), 2)  # ours and the stand-in remote: one server for the two local players
        self.assertEqual([str(r["port"]) for r in self.events("request")],
                         [starts["org/fake"], str(port), starts["org/fake"]])
        self.assertEqual([r["body"]["model"] for r in self.events("request")], ["org/fake", "org/remote", "org/fake"])
        self.assert_server_stopped(skip=1)

    def test_server_stops_after_error_interrupt_and_sigterm(self):
        self.register()
        failures = {
            "error": lambda: 1 / 0,
            "interrupt": lambda: (_ for _ in ()).throw(KeyboardInterrupt()),
            "sigterm": lambda: os.kill(os.getpid(), signal.SIGTERM),
        }
        for name, fail in failures.items():
            with self.subTest(name):
                self.log.unlink(missing_ok=True)
                try:
                    self.play(games=("g1",), on_game=lambda models: fail())
                except (SystemExit, KeyboardInterrupt):
                    pass
                self.assertEqual(len(self.events("start")), 1)
                self.assert_server_stopped()

    def test_server_args_reach_the_command_and_clemcore_sets_only_its_own(self):
        self.register(server_args={"max_model_len": 4096, "enable_prefix_caching": True,
                                   "reasoning_parser": "qwen3"})
        self.play(games=("g1",), on_game=lambda models: None)
        argv = self.events("start")[0]["argv"]
        self.assertEqual(argv[:2], ["serve", "org/fake"])
        self.assertEqual(argv[2:4], ["--host", "127.0.0.1"])
        self.assertEqual(argv[4], "--port")
        self.assertEqual(argv[6:], ["--max-model-len", "4096", "--enable-prefix-caching",
                                    "--reasoning-parser", "qwen3"])

    def test_failed_startup_stops_the_run_and_shows_the_servers_message(self):
        self.register()
        with patch.dict(os.environ, {"FAKE_VLLM_MODE": "fail"}):
            with self.assertRaises(RuntimeError) as cm:
                self.play()
        self.assertIn("unrecognized argument --bad-setting", str(cm.exception))
        self.assertEqual(len(self.events("request")), 0)

    def test_base_url_starts_nothing_and_needs_no_vllm(self):
        port = find_free_port()
        server = subprocess.Popen([str(self.bin / "vllm"), "serve", "x", "--port", str(port)])
        self.addCleanup(server.kill)
        wait_for_health(port)
        self.register(base_url=f"http://127.0.0.1:{port}/v1")
        with patch.dict(os.environ, {"PATH": "/nonexistent"}):  # vllm is not installed
            self.play()
        self.assertEqual(len(self.events("start")), 1)  # only ours
        self.assertEqual(len(self.events("request")), 2)
        self.assertIsNone(server.poll(), "a server we did not start was stopped")

    def test_missing_vllm_gives_install_instructions_and_other_backends_run(self):
        self.register()
        with patch.dict(os.environ, {"PATH": "/nonexistent"}):
            with self.assertRaises(SystemExit) as cm:
                self.play()
            self.assertIn("pip install vllm", str(cm.exception))
            ran = []
            self.play(games=("g1",), models=("mock",), on_game=lambda models: ran.append(models))
            self.assertEqual(len(ran), 1)

    def test_extra_body_is_sent_and_timeout_can_be_set_per_model(self):
        self.register(extra_body={"chat_template_kwargs": {"enable_thinking": False}}, timeout=123)
        seen = {}

        def on_game(models):
            create = models[0].client.chat.completions.create
            with patch.object(models[0].client.chat.completions, "create", wraps=create) as spy:
                models[0].generate_response(MESSAGES)
            seen["timeout"] = spy.call_args.kwargs["timeout"]

        self.play(games=("g1",), on_game=on_game)
        self.assertEqual(self.events("request")[0]["body"]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(seen["timeout"], 123)

    def test_thinking_reply_game_gets_answer_record_keeps_reasoning_history_has_none(self):
        self.register()
        seen = {}

        def on_game(models):
            _, response, text = models[0].generate_response([{"role": "user", "content": "think"}])
            seen["text"], seen["message"] = text, response["choices"][0]["message"]
            models[0].generate_response([{"role": "user", "content": "think"},
                                         {"role": "assistant", "content": text},
                                         {"role": "user", "content": "again"}])

        self.play(games=("g1",), on_game=on_game)
        self.assertEqual(seen["text"], "pong")
        self.assertEqual(seen["message"]["reasoning"], "hmm")  # newer vLLM
        self.assertEqual(seen["message"]["reasoning_content"], "hmm")  # older vLLM
        history = self.events("request")[1]["body"]["messages"]
        self.assertEqual(history[1], {"role": "assistant", "content": "pong"})

    def test_cut_off_reply_warns_and_is_marked_also_with_empty_answer(self):
        self.register()
        seen = {}

        def on_game(models):
            seen["long"] = models[0].generate_response([{"role": "user", "content": "long"}])
            seen["short"] = models[0].generate_response(MESSAGES)

        with self.assertLogs("clemcore.backends.utils", "WARNING") as logs:
            self.play(games=("g1",), on_game=on_game)
        self.assertIn("-l", logs.output[0])
        self.assertEqual(seen["long"][2], "")
        self.assertTrue(seen["long"][1]["clem_player"]["cut_off"])
        self.assertNotIn("cut_off", seen["short"][1]["clem_player"])

    def test_run_file_has_batch_size_and_version_of_a_managed_server(self):
        self.register(server_args={"seed": 7})
        for batch_size in (1, 4):  # the second run goes into the same folder
            self.play(games=("g1",), on_game=lambda models: None, batch_size=batch_size, save_run_file=True)
            data = self.read_run_file()
            self.assertEqual(data["games"]["g"]["batch_size"], batch_size)
        self.assertEqual(data["player_models"]["0"]["model_spec"]["model_config"]["server_args"], {"seed": 7})
        self.assertEqual(data["games"]["g"]["servers"]["0"]["vllm_version"], "0.9.9")

    def test_run_file_for_base_url_has_what_the_server_reports_and_unknown_for_the_rest(self):
        port = find_free_port()
        server = subprocess.Popen([str(self.bin / "vllm"), "serve", "x", "--port", str(port)])
        self.addCleanup(server.kill)
        wait_for_health(port)
        self.register(base_url=f"http://127.0.0.1:{port}/v1")
        self.play(games=("g1",), on_game=lambda models: None, save_run_file=True)
        self.assertEqual(self.read_run_file()["games"]["g"]["servers"]["0"]["model"]["max_model_len"], 4096)
        server.kill()  # unreachable now: the lookup fails, the run does not
        server.wait()
        self.play(games=("g1",), on_game=lambda models: None, save_run_file=True)
        info = self.read_run_file()["games"]["g"]["servers"]["0"]
        self.assertEqual((info["vllm_version"], info["model"]), ("unknown", "unknown"))


def wait_for_health(port):
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
            return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError("stand-in server did not start")


if __name__ == "__main__":
    unittest.main()

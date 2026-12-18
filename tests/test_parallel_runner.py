import _thread
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from clemcore.backends import Model, ModelSpec, ServerDied
from clemcore.backends.vllm_api import VLLMModel, VLLMServer
from clemcore.clemgame import (GameBenchmark, GameBenchmarkCallback, GameBenchmarkCallbackList, GameInstances,
                               GameSpec, ResultsFolder, InstanceFileSaver, ExperimentFileSaver,
                               InteractionsFileSaver, RunFileSaver)
from clemcore.clemgame.callbacks.files import PlayerFileSaver, SignalFileSaver
from clemcore.clemgame.master import DialogueGameMaster
from clemcore.clemgame.player import Player
from clemcore.clemgame.runners import dispatch, parallel

TURNS = 2


class EchoPlayer(Player):
    def _custom_response(self, context):
        return "unused"


class TinyGameMaster(DialogueGameMaster):
    """One player who answers TURNS times."""

    def _on_setup(self, **kwargs):
        self.add_player(EchoPlayer(self.player_models[0]), initial_context=kwargs["prompt"])
        self.turns = 0

    def _parse_response(self, player, response):
        return response

    def _advance_game(self, player, parsed_response):
        self.turns += 1
        if self.turns == TURNS:
            self.state.succeed()
        self.set_context_for(player, f"turn {self.turns}")


class PairGameMaster(DialogueGameMaster):
    """Two players take turns, TURNS times each. Everything player 1 sees starts with "<prompt>-1", player 2 "<prompt>-2"."""

    def _on_setup(self, **kwargs):
        self.prompts = {}
        for tag in ("1", "2"):
            player = EchoPlayer(self.player_models[int(tag) - 1], name=f"P{tag}")
            self.prompts[player] = f"{kwargs['prompt']}-{tag}"
            self.add_player(player, initial_context=self.prompts[player])
        self.turns = 0

    def _parse_response(self, player, response):
        return response

    def _advance_game(self, player, parsed_response):
        self.turns += 1
        if self.turns == 2 * TURNS:
            self.state.succeed()
        self.set_context_for(player, f"{self.prompts[player]} turn {self.turns}")


class TinyGame(GameBenchmark):
    def create_game_master(self, experiment, player_models):
        return TinyGameMaster(self.game_spec, experiment, player_models)


class PairGame(GameBenchmark):
    def create_game_master(self, experiment, player_models):
        return PairGameMaster(self.game_spec, experiment, player_models)


class ScriptedModel(Model):
    """Replies "<prompt>/<n>"; the test controls when. Records how many requests are open at once."""
    supports_parallel_requests = True

    def __init__(self):
        super().__init__(ModelSpec(model_name="scripted"))
        self.gates = {}  # prompt -> Event that must be set before a reply is given
        self.fail_on = set()  # prompts whose request fails
        self.delays = {}  # prompt -> seconds
        self.requests = []
        self.histories = []
        self.open = self.max_open = 0
        self._lock = threading.Lock()

    def generate_response(self, messages):
        prompt = messages[0]["content"].split("\n")[0]
        with self._lock:
            self.requests.append(prompt)
            self.histories.append(list(messages))
            self.open += 1
            self.max_open = max(self.max_open, self.open)
        try:
            if prompt in self.gates:
                self.gates[prompt].wait(10)
            time.sleep(self.delays.get(prompt, 0))
            if prompt in self.fail_on:
                raise ConnectionError("model is gone")
            text = f"{prompt}/{len(messages)}"
            return messages, dict(reply=text), text
        finally:
            with self._lock:
                self.open -= 1


class DeadServerModel(ScriptedModel):
    """A model whose managed server process has already exited, with a last line in its output."""

    def __init__(self):
        super().__init__()
        self.server = VLLMServer("org/fake", {})
        self.server.output = tempfile.TemporaryFile()
        self.server.process = subprocess.Popen([sys.executable, "-c", "print('boom: out of memory')"],
                                               stdout=self.server.output)
        self.server.process.wait()

    check_server = VLLMModel.check_server


class NotParallelModel(ScriptedModel):
    supports_parallel_requests = False


class EventLog(GameBenchmarkCallback):
    def __init__(self):
        self.events = []

    def on_game_start(self, game_master, game_instance):
        self.events.append((game_instance["game_id"], "start"))

    def on_game_step(self, game_master, game_instance, game_step):
        self.events.append((game_instance["game_id"], "step"))

    def on_game_end(self, game_master, game_instance, exception=None, rewards=None):
        self.events.append((game_instance["game_id"], "end"))


def rows(experiments):
    """experiments: {"A": [0, 1]} -> instance rows; the prompt of an instance is "A0"."""
    return GameInstances("tiny", [
        {"game_name": "tiny", "experiment": {"name": name},
         "game_instance": {"game_id": game_id, "prompt": f"{name}{game_id}"}}
        for name, ids in experiments.items() for game_id in ids])


class ParallelRunnerTestCase(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.benchmark = TinyGame(GameSpec(game_name="tiny", game_path=str(self.dir), players=1))
        self.event_log = EventLog()

    def play(self, model, instances, batch_size=None, results="results"):
        folder = ResultsFolder(self.dir / results, run_dir="run")
        infos = Model.to_infos([model])
        callbacks = GameBenchmarkCallbackList([
            InstanceFileSaver(folder), ExperimentFileSaver(folder, player_model_infos=infos),
            InteractionsFileSaver(folder, player_model_infos=infos), RunFileSaver(folder, player_model_infos=infos),
            PlayerFileSaver(folder), SignalFileSaver(folder), self.event_log])
        kwargs = {} if batch_size is None else dict(batch_size=batch_size)
        dispatch.run(self.benchmark, instances, [model], callbacks=callbacks, **kwargs)
        return self.dir / results / "run" / "tiny"

    def read_tree(self, root):
        """All results files, without anything that depends on timing."""
        def strip(value):
            if isinstance(value, dict):
                return {k: strip(v) for k, v in value.items() if not re.search("time|duration|created", k)}
            if isinstance(value, list):
                return [strip(v) for v in value]
            return value
        return {str(p.relative_to(root)): strip(json.loads(p.read_text()))
                for p in sorted(root.rglob("*.json"))}

    def test_a_held_back_reply_delays_only_its_own_episode(self):
        model = ScriptedModel()
        model.gates["A0"] = threading.Event()
        root = self.dir / "results" / "run" / "tiny"
        runner = threading.Thread(target=self.play, args=(model, rows({"A": [0, 1, 2]}), 2))
        runner.start()
        deadline = time.time() + 10
        while time.time() < deadline and not (
                (root / "A" / "instance_00001" / "completed.json").exists() and "A2" in model.requests):
            time.sleep(0.02)
        self.assertTrue((root / "A" / "instance_00001" / "completed.json").exists())
        self.assertIn("A2", model.requests)  # the third episode started
        self.assertFalse((root / "A" / "instance_00000" / "completed.json").exists())
        model.gates["A0"].set()
        runner.join(10)
        self.assertLessEqual(model.max_open, 2)
        self.assertEqual(sorted(p.name for p in root.rglob("completed.json")), ["completed.json"] * 3)

    def test_same_records_at_batch_size_1_and_8_with_two_instance_0s(self):
        instances = rows({"A": [0, 1], "B": [0, 1]})
        trees = []
        for batch_size in (1, 8):
            model = ScriptedModel()
            model.delays = {"A0": 0.3, "B0": 0.1}  # the episodes end in a different order than they start
            trees.append(self.read_tree(self.play(model, instances, batch_size, results=f"b{batch_size}")))
        self.assertEqual(trees[0], trees[1])
        self.assertIn("A/instance_00000/interactions.json", trees[0])
        self.assertIn("B/instance_00000/interactions.json", trees[0])

    def test_a_failed_request_marks_only_its_episode(self):
        for batch_size in (1, 3):  # the sequential runner marks it too
            with self.subTest(batch_size=batch_size):
                model = ScriptedModel()
                model.fail_on.add("A1")
                root = self.play(model, rows({"A": [0, 1, 2]}), batch_size, results=f"b{batch_size}")
                for game_id, signal in [(0, "completed"), (1, "error"), (2, "completed")]:
                    self.assertTrue((root / "A" / f"instance_{game_id:05d}" / f"{signal}.json").exists())
                error = json.loads((root / "A" / "instance_00001" / "error.json").read_text())
                self.assertEqual(error["error"], "ConnectionError")
                self.assertEqual(len(list(root.rglob("error.json"))), 1)  # reported exactly once

    def test_an_interrupt_ends_the_run_while_replies_are_pending(self):
        model = ScriptedModel()
        model.gates = {"A0": threading.Event(), "A1": threading.Event()}
        self.addCleanup(lambda: [gate.set() for gate in model.gates.values()])

        def interrupt_when_both_wait():
            while len(model.requests) < 2:
                time.sleep(0.01)
            _thread.interrupt_main()

        threading.Thread(target=interrupt_when_both_wait, daemon=True).start()
        started = time.time()
        with self.assertRaises(KeyboardInterrupt):
            self.play(model, rows({"A": [0, 1, 2]}), 2)
        self.assertLess(time.time() - started, 5)
        for gate in model.gates.values():  # the replies arrive late
            gate.set()
        while model.open:
            time.sleep(0.01)
        time.sleep(0.1)
        self.assertEqual(list(self.dir.rglob("completed.json")), [])
        self.assertTrue({"step", "end"}.isdisjoint(e for _, e in self.event_log.events))  # no turn after the interrupt
        self.assertNotIn("A2", model.requests)

    def test_a_dead_server_stops_the_parallel_run_with_its_last_output(self):
        model = DeadServerModel()
        model.fail_on.add("A0")
        model.gates["A1"] = threading.Event()  # still waiting when the server is found dead
        self.addCleanup(model.gates["A1"].set)
        with self.assertRaises(ServerDied) as cm:
            self.play(model, rows({"A": [0, 1, 2]}), 2)
        self.assertIn("boom: out of memory", str(cm.exception))
        model.gates["A1"].set()
        time.sleep(0.2)
        self.assertNotIn("A2", model.requests)
        self.assertEqual(list(self.dir.rglob("completed.json")), [])  # the unfinished episode is not complete

    def test_a_dead_server_stops_the_sequential_run(self):
        model = DeadServerModel()
        model.fail_on.add("A0")
        with self.assertRaises(ServerDied) as cm:
            self.play(model, rows({"A": [0, 1]}), 1)
        self.assertIn("boom: out of memory", str(cm.exception))
        self.assertEqual(model.requests, ["A0"])
        self.assertEqual(list(self.dir.rglob("completed.json")), [])

    def test_self_play_requests_hold_only_that_players_history(self):
        model = ScriptedModel()  # one model object for both players, as load_models gives it for self-play
        folder = ResultsFolder(self.dir / "results", run_dir="run")
        callbacks = GameBenchmarkCallbackList([InteractionsFileSaver(folder, player_model_infos=Model.to_infos([model] * 2))])
        pair_game = PairGame(GameSpec(game_name="tiny", game_path=str(self.dir), players=2))
        dispatch.run(pair_game, rows({"A": [0, 1, 2]}), [model, model], callbacks=callbacks, batch_size=3)
        self.assertEqual(len(model.histories), 3 * 2 * TURNS)
        for messages in model.histories:
            own = messages[0]["content"]  # the player's initial context, e.g. "A0-1"
            for message in messages:
                self.assertTrue(message["content"].startswith(own), messages)
            self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user"][:len(messages)])

    def test_callbacks_of_one_episode_stay_in_order(self):
        model = ScriptedModel()
        model.delays = {"A0": 0.1}
        self.play(model, rows({"A": [0, 1, 2, 3]}), 4)
        for game_id in range(4):
            events = [e for i, e in self.event_log.events if i == game_id]
            self.assertEqual(events, ["start", "step", "step", "end"])

    def test_a_model_without_parallel_requests_plays_as_today(self):
        model = NotParallelModel()
        with patch.object(parallel, "run") as parallel_run:
            root = self.play(model, rows({"A": [0, 1, 2]}), 8)
        parallel_run.assert_not_called()
        self.assertEqual(model.max_open, 1)
        self.assertEqual(len(list(root.rglob("completed.json"))), 3)

    def test_default_batch_size_plays_one_at_a_time(self):
        model = ScriptedModel()
        with patch.object(parallel, "run") as parallel_run:
            root = self.play(model, rows({"A": [0, 1, 2]}))
        parallel_run.assert_not_called()
        self.assertEqual(model.max_open, 1)
        self.assertEqual(len(list(root.rglob("completed.json"))), 3)


if __name__ == "__main__":
    unittest.main()

import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import urllib.request

import openai

import clemcore.backends as backends
import clemcore.backends.openai_api as openai_api

logger = logging.getLogger(__name__)

STARTUP_TIMEOUT = 3600  # seconds; loading large models can take a while
LOG_TAIL_LINES = 30

NOT_INSTALLED = ("vLLM is not installed, but this model needs it to start a server.\n"
                 "Install it with `pip install vllm` (see https://docs.vllm.ai for GPU requirements),\n"
                 "or set `base_url` in the model's model_config to use a server that is already running.")


def to_cli_args(server_args: dict) -> list:
    """Turn {"max_model_len": 4096, "enable_x": True} into ["--max-model-len", "4096", "--enable-x"]."""
    args = []
    for key, value in server_args.items():
        flag = "--" + key.replace("_", "-")
        if value is True:
            args.append(flag)
        elif value is False:
            args.append("--no-" + key.replace("_", "-"))
        else:
            args += [flag, json.dumps(value) if isinstance(value, (dict, list)) else str(value)]
    return args


def find_free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class VLLMServer:
    """A `vllm serve` process started by clemcore, in its own process group."""

    def __init__(self, model_id: str, server_args: dict):
        self.model_id = model_id
        self.server_args = server_args
        self.port = find_free_port()
        self.process = None
        self.output = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self):
        """Start the server and wait until it is ready. A failed startup stops the server again."""
        executable = shutil.which("vllm")
        if executable is None:
            raise SystemExit(NOT_INSTALLED)
        command = [executable, "serve", self.model_id, "--host", "127.0.0.1", "--port", str(self.port),
                   *to_cli_args(self.server_args)]
        logger.info("Starting vLLM server: %s", " ".join(command))
        self.output = tempfile.TemporaryFile()
        # own session, so that we can stop the server together with its child processes
        self.process = subprocess.Popen(command, stdout=self.output, stderr=subprocess.STDOUT,
                                        start_new_session=True)
        try:
            self._wait_until_ready()
        except BaseException:
            self.stop()
            raise

    def _wait_until_ready(self):
        no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + STARTUP_TIMEOUT
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"vLLM server exited during startup (code {self.process.returncode}). "
                                   f"The end of its output:\n{self._output_tail()}")
            try:
                with no_proxy.open(f"http://127.0.0.1:{self.port}/health", timeout=2):
                    logger.info("vLLM server is ready on port %s", self.port)
                    return
            except OSError:  # not listening yet, or not ready (503)
                time.sleep(0.2)
        raise RuntimeError(f"vLLM server not ready after {STARTUP_TIMEOUT}s. "
                           f"The end of its output:\n{self._output_tail()}")

    def _output_tail(self) -> str:
        self.output.seek(0)
        lines = self.output.read().decode(errors="replace").splitlines()
        return "\n".join(lines[-LOG_TAIL_LINES:])

    def check(self):
        """Raise ServerDied, with the end of the server's output, if the process has exited."""
        if self.process is not None and self.process.poll() is not None:
            raise backends.ServerDied(f"The vLLM server exited (code {self.process.returncode}). "
                                      f"The end of its output:\n{self._output_tail()}")

    def stop(self):
        """Stop the server and its child processes. Only touches the process group we started."""
        if self.process is None:
            return
        group = self.process.pid
        try:
            os.killpg(group, signal.SIGTERM)
            self.process.wait(timeout=30)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass
        try:
            os.killpg(group, signal.SIGKILL)  # stragglers
        except ProcessLookupError:
            pass
        self.process.wait()
        self.output.close()
        self.process = None
        logger.info("Stopped vLLM server on port %s", self.port)


def get_json(url: str):
    """Read a JSON answer from the server, or None if that is not possible."""
    try:
        no_proxy = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with no_proxy.open(url, timeout=10) as response:
            return json.load(response)
    except Exception as e:  # a failed lookup must never stop a run
        logger.warning("Could not read %s: %s", url, e)
        return None


class VLLM(backends.Backend):
    """Backend for models served by vLLM: starts its own server, or connects to the one at `base_url`."""

    def get_model_for(self, model_spec: backends.ModelSpec) -> backends.Model:
        model_config = getattr(model_spec, "model_config", {})
        server = None
        base_url = model_config.get("base_url")
        if base_url is None:
            server = VLLMServer(model_spec.model_id, model_config.get("server_args", {}))
            server.start()
            base_url = server.base_url
        try:
            client = openai.OpenAI(base_url=base_url, api_key="EMPTY")  # vLLM needs no key
            return VLLMModel(client, model_spec, server)
        except BaseException:
            if server:
                server.stop()
            raise


class VLLMModel(openai_api.OpenAIModel):
    supports_parallel_requests = True

    def __init__(self, client: openai.OpenAI, model_spec: backends.ModelSpec, server: VLLMServer = None):
        super().__init__(client, model_spec)
        self.server = server

    def close(self):
        if self.server:
            self.server.stop()

    def check_server(self):
        if self.server:
            self.server.check()

    def server_info(self) -> dict:
        """What the server reports, for the run settings. Whatever cannot be read is "unknown"."""
        base_url = str(self.client.base_url).rstrip("/")
        root = base_url.removesuffix("/v1")  # /version is on the server root
        info = dict(base_url=base_url, vllm_version=(get_json(f"{root}/version") or {}).get("version", "unknown"))
        if self.server is None:  # a server that is already running: its settings are not in our registry
            models = (get_json(f"{base_url}/models") or {}).get("data", [])
            info["model"] = next((m for m in models if m.get("id") == self.model_spec.model_id), "unknown")
        return info

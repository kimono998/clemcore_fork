# Self-hosted vLLM inference and parallel episodes

*Approved. For all clemgames. Design notes: [shared model lock](../adr/0001-shared-model-lock.md), [managed vLLM](../adr/0002-managed-vllm-inference.md). Terms: [glossary](../../GLOSSARY.md).*

## Problem Statement

We host our own models and want to finish more episodes per hour. Only the local Hugging Face backend can play several episodes at once, and it waits for the slowest reply in each batch. With an OpenAI-compatible server, clemcore plays one episode at a time. We also have to start and stop the server ourselves.

## Solution

Add a `vllm` backend and use `clem run` as usual. Clemcore starts the server, or connects to one that is already running. With `-b 8`, up to eight episodes play at the same time. Each sends its next turn as soon as it is ready, and vLLM forms the batches.

Playing episodes in parallel is a feature of the runner, so other backends that can safely take several requests at once get it too.

## User Stories

1. As a researcher, I want to start a run with one command, so that I don't manage a server by hand.
2. As a researcher, I want to connect to a server that is already running, so that I can share it or debug against it.
3. As a researcher, I want to use clemcore without installing vLLM, so that other backends stay light.
4. As a researcher, I want one loaded model for all games in a run, so that I wait for startup once.
5. As a researcher, I want to pass any vLLM server setting from the model registry, so that a new setting needs no clemcore change.
6. As an evaluator, I want to set how many episodes play at once, so that I can tune speed to my hardware.
7. As an evaluator, I want a slow reply to delay only its own episode, so that the GPU stays busy.
8. As an evaluator, I want the same for remote APIs, so that those runs get faster too.
9. As an evaluator, I want self-play to use one server with separate histories, so that players share a GPU but no information.
10. As an evaluator, I want to pair a local model with a remote one, so that I need only one local model.
11. As an evaluator, I want games to see only a thinking model's answer, so that its reasoning never breaks the reply format.
12. As an evaluator, I want the reasoning kept in the records, so that I can analyse it.
13. As an evaluator, I want to know when a reply was cut off by the token limit, so that I don't mistake it for a wrong answer.
14. As an evaluator, I want a failed episode marked while the others continue, so that I can re-run only that one.
15. As an evaluator, I want the server settings saved with the results, so that I can reproduce a run.
16. As a GPU user, I want clemcore to stop the server it started even if I interrupt the run, so that the GPU is freed.
17. As a contributor, I want to test all of this on a laptop, so that I don't need a GPU to review it.

## Implementation Decisions

### Parallel episodes

- **Setting:** the existing `-b` / `batch_size`, the number of episodes played at the same time. The default stays 1, which plays as today.
- **Design:** up to `-b` threads. Each plays one whole episode with its own game master, then takes the next. An episode therefore never has more than one unanswered turn, and replies need no routing.
- **Which runner:** with `-b` above 1, play in parallel if every player's backend is marked safe for it. Otherwise choose as today: Hugging Face batching if every player supports it, else one by one.
- **Safe backends:** `vllm` and the OpenAI-compatible backend, which keep no state between requests. Their models skip the lock that allows one request at a time. All others keep it.
- **Shared parts:** one lock covers everything except waiting for a model's reply. Game code and callbacks therefore run one at a time. Callbacks of different episodes may alternate, but those of one episode stay in order. The results folder layout doesn't change.
- **Game code:** no changes. Games already play with several open episodes, each with its own game master, in Hugging Face batching.
- **Rate limits:** for remote APIs, the user picks a `-b` that the provider allows.

### The vLLM backend

- **Managed server:** by default clemcore starts `vllm serve`, waits until the model is ready, reuses the server for all games in the run, and stops it at the end, on an error and on an interrupt. It picks a free port, so that two runs can share a machine.
- **Existing server:** if the entry's `model_config` has a `base_url`, clemcore connects to it and never stops it. vLLM need not be installed for this.
- **Missing vLLM:** explain how to install it and exit. Clemcore never installs it.
- **Server settings:** everything in the entry's `server_args` is passed to `vllm serve` unchanged. Clemcore sets only the model, host and port. vLLM reports unknown or wrong settings at startup, and clemcore shows its message.
- **GPUs:** the server uses the GPUs visible to the run (`CUDA_VISIBLE_DEVICES`). A model that needs several sets `tensor_parallel_size`.
- **Models per run:** one local vLLM model. Self-play shares its server, and the other player may be remote. Two different local vLLM models give a clear error before anything starts.
- **Requests:** reuse the OpenAI-compatible chat handling. The server applies the chat template. Request options, such as turning thinking off, go through the existing `extra_body`.

A registry entry, with example values:

```json
{
  "model_name": "my-model",
  "model_id": "org/my-model-FP8",
  "backend": "vllm",
  "model_config": {
    "server_args": {"max_model_len": 32768, "reasoning_parser": "<parser for this model>"},
    "extra_body": {"chat_template_kwargs": {"enable_thinking": true}}
  }
}
```

### Thinking models

- The server's `reasoning_parser` separates the reasoning from the answer. The game sees only the answer.
- The reasoning is saved with the raw response of its turn. It is not sent back in later turns.
- Reasoning counts towards the token limit, which is 300 per turn by default. When a reply is cut off, clemcore logs a warning and marks the turn in the records. The user raises the limit with `-l`.

### Errors

- **A request fails after its retries:** the episode is marked with `error.json`, and the next one starts. To re-run failed episodes, use the existing instances file option (`-i`) or the `instances_filter` argument in Python.
- **The server dies:** stop the run and report it with the end of the server's log. Unfinished episodes are not saved as complete.
- **Timeout:** a registry setting per model, since long reasoning can take minutes.

### Reproducibility

vLLM's output can change with the batch size, even at temperature 0. Save the vLLM version, `server_args`, `-b` and the seed, if one is set, with the run. For an existing server, save what it reports and mark the rest as unknown.

## Testing Decisions

### Part 1: on a laptop

Test through the public run interface, with scripted replies and a stand-in for the server process. No vLLM, model weights, API keys or network needed. The tests decide when each reply arrives, so they don't depend on machine speed.

| Scenario | Expected result |
|---|---|
| Three episodes, `-b 2`, the first reply held back | The second episode finishes and the third starts. Never more than two requests are open, or one per episode. |
| The same fixed replies at `-b 1` and `-b 8` | Every episode has the same records and scores, apart from timings. Includes two experiments that both have an instance 0. |
| A backend not marked safe, `-b 8` | Plays as today. |
| Two games, one model | One server starts. No request is sent before it is ready. It stops after the last game. |
| An entry with a `base_url` | No server is started or stopped. |
| vLLM not installed | A managed model gives install instructions. Other backends still run. |
| `server_args` | They reach the server command unchanged. A failed startup shows the server's message. |
| Self-play | One server. Each request holds only that player's history and settings. |
| A local and a remote player | One server. Each player's turns go to the right address. |
| Two different local models | A clear error, and no server starts. |
| A reply with reasoning | The game gets only the answer. The record has both. Later requests don't contain the reasoning. |
| A reply cut off by the token limit | A warning, and the turn is marked. |
| One request fails for good | One episode has an error. The others finish. |
| Startup fails, the run is interrupted, or the server dies | The run ends and its server is stopped. Other servers are untouched. |

### Part 2: on the GPU

On one H100 NVL with an 8-bit 35B model, run by the user:

1. Run the cognitive games. Check the chat format, the split between reasoning and answer, and that the GPU is freed after a normal end and after an interrupt.
2. Play the same puzzles at `-b 1` and `-b 8`. Report startup time, episodes per hour and failed episodes. Scores should agree within noise.

## Order of work

1. The vLLM backend: managed or existing server, and server settings. Everything after it is tested through this backend.
2. Parallel episodes.
3. Thinking models and cut-off replies.
4. Server failures during parallel play.
5. Saved settings.
6. Two-player games.
7. Part 2 on the GPU, once this is on the server.

## Out of Scope

- **Future work:** two different local vLLM models in one run, each on its own GPUs.
- **Separate spec, in the playpen repo:** passing the batch size through Playpen and keeping training trajectories apart.
- A `--resume` option (clemcore issue #231), installing vLLM, choosing server settings automatically, SLURM support, parallel episodes for other API backends, and changes to game rules.

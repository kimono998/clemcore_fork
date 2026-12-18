# Let clemcore manage vLLM and play episodes in parallel

Selecting the `vllm` backend gives clemcore responsibility for launching the server, reusing it across games in the run, and stopping it on completion, error or interruption. If the model's registry entry names a running server, clemcore connects to it instead and never stops it. vLLM stays optional because it has its own hardware and dependency requirements. If it is missing, clemcore gives installation instructions and lets the user choose how to install it.

We reuse the OpenAI-compatible chat protocol and let vLLM apply the model's chat template. This keeps tokenizer dependencies on the server. Server settings are passed to vLLM unchanged, so new ones need no clemcore change. The cost is that mistakes only show when the server starts.

## GPU placement

A run has at most one local vLLM model, which uses the GPUs visible to the run. Self-play shares its server, and a remote API player needs no GPU. Two different local models would need rules for dividing the GPUs, so we leave that for later.

## Scheduling

`-b N` plays up to N episodes at the same time, each in its own thread with its own game master. Each episode moves on as soon as its reply arrives. Waiting for the slowest reply in each group would leave the GPU idle, so vLLM forms the inference batches. We chose threads over a central request scheduler because an episode then plays exactly as it does alone.

This belongs to the runner, not to vLLM: any backend that keeps no state between requests can be marked safe for it, and its models skip the lock described in [ADR 1](0001-shared-model-lock.md). Local Hugging Face models keep their batch generation and the lock.

If a request fails after its retries, the error is recorded for that episode and the others continue. If the managed server dies, the run stops because the remaining episodes depend on it.

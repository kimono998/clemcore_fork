# Let clemcore manage vLLM and overlap requests across episodes

Selecting the `vllm` backend gives clemcore responsibility for launching the server, reusing it across games in the run, and stopping it on completion, error or interruption. The first release targets self-hosted vLLM only. It stays optional because it has its own hardware and dependency requirements. If the executable is missing, clemcore will give installation instructions and let the user choose how to install it.

We will reuse the OpenAI-compatible chat protocol and let vLLM apply the model's chat template. This keeps tokenizer dependencies on the server. Model-specific settings can travel in `extra_body`.

## Scheduling

For vLLM, `-b N` will allow up to N outstanding turn requests across independent episodes. As each reply arrives, its episode can advance immediately. Waiting for the slowest reply in each group would leave capacity idle, so vLLM will form the inference batches. Local Hugging Face models retain their existing batch generation and the protection described in [ADR 1](0001-shared-model-lock.md).

If a turn request exhausts its retries, record the error for that episode and keep the other episodes running. If the managed server exits unexpectedly, stop the run because the remaining episodes depend on it.

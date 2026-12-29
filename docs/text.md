# Local text input

The Qwen3.5-35B tokenizer reads the checkpoint's 248,320 vocabulary entries and 247,587 ranked merges. The optional text target uses Foundation for Unicode-aware splitting and an independent C++ byte-pair encoder. It accepts valid UTF-8 up to 4,096 bytes. The decoder's token limit applies separately. Control strings typed in the prompt are ordinary input and never inserted as privileged template markers.

## Verify the tokenizer

Build `check-tokenizer` with CMake and run `python3 -m bench.check_tokenizer`. The test compares the 15 code, 16 prose and 23 math prompt IDs against the recorded b13791 traces. It also round-trips text containing whitespace, accented words, combining marks, Japanese, emoji and a literal end marker. These cases do not cover the full Unicode input space. The split expression follows the [Qwen3.5 tokenizer pattern](https://github.com/ggml-org/llama.cpp/blob/b13791/src/llama-vocab.cpp#L600-L614).

## Generate text locally

The macOS executable `build/spillway-run` reads the 35B checkpoint, formats a single user turn with the checkpoint's non-thinking assistant prefix and streams greedy output. It does not use llama.cpp at runtime. The default limit is 32 generated tokens with 384 expert slots (696 MiB of payload), plus mapped model pages and working state. The total prompt and continuation must fit within 128 model steps.

```sh
build/spillway-run .local/models/Qwen3.5-35B-A3B-Q4_K_M.gguf --tokens 16 "What is the capital of France?"
```

Place flags before the final prompt. Use `--raw` for an unformatted continuation, `--ids` to return generated token IDs as JSON, `--slots N` to select the expert cache size, and `--prefetch` to try speculative reads. Both end-of-turn and end-of-text markers stop generation. The terminal output filters ASCII escape and other nonprinting controls. This command is a standalone engine. Only the Python benchmark harness monitors workload and memory pressure.

`python3 -m bench.check_text code` runs the executable under the resource guards, feeding it the original code prompt text and asking for 12 greedy predictions. It checks each against the continuation from the saved reference trace. Only the prompt is supplied to the engine, so it must feed back its own choices.

Run `python3 -m bench.check_text chat` for a guarded smoke test of the default chat formatter and plain-text decoding. The test asks for the capital of France and checks for “Paris”. These checks use only public test prompts because the benchmark harness records its command arguments.

Use `--metal-head` to run the final vocabulary projection on the GPU. It works with `--prefetch`. Both flags are experimental and off by default.

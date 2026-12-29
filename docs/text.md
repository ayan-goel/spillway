# Local text input

The Qwen3.5-35B tokenizer reads the checkpoint's 248,320 vocabulary entries and 247,587 ranked merges. The optional text target uses Foundation for Unicode-aware splitting and an independent C++ byte-pair encoder. It accepts valid UTF-8 up to 4,096 bytes. The decoder's token limit applies separately. Control strings typed in the prompt are ordinary input and never inserted as privileged template markers.

## Verify the tokenizer

Build `check-tokenizer` with CMake and run `python3 -m bench.check_tokenizer`. The test compares the 15 code, 16 prose and 23 math prompt IDs against the recorded b13791 traces. It also round-trips text containing whitespace, accented words, combining marks, Japanese, emoji and a literal end marker. These cases do not cover the full Unicode input space. The split expression follows the [Qwen3.5 tokenizer pattern](https://github.com/ggml-org/llama.cpp/blob/b13791/src/llama-vocab.cpp#L600-L614).

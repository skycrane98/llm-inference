# Step 03: How fast is llama.cpp?

**Task:** 03 · **PR:** [#21](https://github.com/skycrane98/llm-inference/pull/21) · **Previous step:** [14, Reading the INT4 weights fast](14-opt-int4-gemv.md)

This step was done after step 14, although its number is lower.

## In short

[llama.cpp](https://github.com/ggml-org/llama.cpp) is the best-known program for running language models on one's own computer. On this laptop, with exactly the same INT4 weights as our engine, it writes 50.5 tokens per second. Our engine writes 28.0 after step 14, or 55% of that. llama.cpp uses 86% of the measured memory bandwidth, and we use 47%.

## The problem

Our engine became six times as fast since step 12. But is 28 tokens per second good? The memory allows at most 59. That is a calculated limit, and no real program reaches it. A mature program on the same machine shows what is possible in practice.

## The idea

A fair comparison changes only one thing: the program. Everything else must be the same.

| | How we make sure |
|---|---|
| Weights | Our model was converted from a GGUF file in [step 06](06-int4-weights.md), and the conversion stored the file's checksum. The script calculates the checksum again and stops if it is another file |
| Work | The same prompt, 256 generated tokens, always the token with the highest score |
| Measurement | The same code: one warm-up, then five runs, with the same clock and energy counter |
| Computer | The same power mode, and nothing else on the GPU |

For this, [`run.py`](../../benchmarks/llamacpp/run.py) puts llama.cpp's library behind the interface of our own engines. Our benchmark does not know which of them it measures.

llama.cpp keeps its default settings, and all layers run on the GPU. Only the size of the context is set, to the same value as in our engine. It is the ready-made Windows build b13713. It has no speculative decoding here, because our engine has none either.

### The weights in the file

| Type | Tensors | Weights | Size | Bits per weight |
|---|---|---|---|---|
| Q4_0, the INT4 matrices | 506 | 27,318,026,240 | 15.366 GB | 4.5 |
| FP32, norms and other small ones | 360 | 2,671,616 | 0.011 GB | 32 |
| **All** | **866** | **27,320,697,856** | **15.377 GB** | **4.503** |

4.5 bits are 4 for the code and 0.5 for the share of the group's scale. The file also contains the embedding table (0.715 GB) and a layer for speculative decoding (0.239 GB). Neither is read for a token, except one row of the table.

## Code walkthrough

**1. `LlamaCppEngine`** loads the library with `ctypes`, Python's way to call C functions. It has only the functions that the benchmark needs. The structures come from [`llama_cpp_scores.py`](../../tests/reference/llama_cpp_scores.py), which step 06 used to compare the scores.

**2. `decode`** does the same as our engine, in the same order: choose a token, calculate, wait for the GPU, report the token. The wait is important. `llama_decode` returns before the GPU is finished, and without the wait we would measure too little time.

**3. `bytes_per_token`** counts like our engine: all weights once, DeltaNet's memory twice, and the average KV cache.

**4. `require_same_weights`** compares the checksums.

## Run it yourself

You need both models from [step 06](06-int4-weights.md#run-it-yourself), and the llama.cpp build from there. Connect the power supply, set the power mode to Turbo, and close other programs that use the GPU.

### 1. Look at the weights

```powershell
uv run python benchmarks/llamacpp/run.py --tensors
```

Expected: the table from above, after a second.

### 2. Measure

Set `$llama` to the folder with the build:

```powershell
$llama = "C:\tools\llama.cpp\b13713"
```

```powershell
uv run python tools/gpu_lock.py acquire --task 03
```

```powershell
uv run python benchmarks/llamacpp/run.py --llama-cpp $llama --power-mode "Turbo"
```

Expected: after less than a minute, the speeds and `Result written: ...`. For longer prompts, add `--prompt-tokens 4096` (one minute) or `--prompt-tokens 32768` (three minutes).

### 3. Compare with llama.cpp's own tool

```powershell
& "$llama\llama-bench.exe" -m "$env:ENGINE_MODELS_DIR\Qwen3.8-27B-GGUF\Qwen3.8-27B-all-INT4.gguf" -ngl 99 -p "128,4096,32768" -n 256
```

Expected: a table after about two minutes. The speed in the row `tg256` should be close to part 2.

```powershell
uv run python tools/gpu_lock.py release --task 03
```

| If you see | Do this |
|---|---|
| `was not converted from` | The folder has another GGUF file than the one you converted. Repeat the conversion from step 06 |
| `Could not find module` | `--llama-cpp` is not the folder with `llama.dll` |
| `llama.cpp cannot load` or `cannot create a context` | Not enough GPU memory. Close other programs that use the GPU |

## Results

256 generated tokens, median of five runs. The files in `results/` start with `03-llama.cpp`.

| Prompt | Generated tokens per second | Lowest to highest | Prompt tokens per second | First token after | Joules per token, with the prompt | Of the measured bandwidth |
|---|---|---|---|---|---|---|
| 128 | **50.5** | 50.4 to 50.9 | 1,459 | 0.11 s | 3.5 | 86% |
| 4,096 | 49.6 | 49.5 to 49.7 | 1,946 | 2.1 s | 4.9 | 86% |
| 32,768 | 44.9 | 44.9 to 45.1 | 1,663 | 19.7 s | 17.2 | 87% |

As a check, `llama-bench` measured 50.6 tokens per second when generating. For prompts of 128, 4,096 and 32,768 tokens, it measured 1,297, 1,884 and 1,629 prompt tokens per second. That is 2 to 3% below our values, and 11% for the shortest prompt, where a run takes only 0.1 s.

### Our engine against llama.cpp

128 prompt tokens and 256 generated ones:

| | Step 12 | Step 14 | llama.cpp |
|---|---|---|---|
| Generated tokens per second | 4.7 | 28.0 | 50.5 |
| Share of llama.cpp's speed | 9% | 55% | |
| Prompt tokens per second | 4.8 | 29.6 | 1,459 |
| Joules per generated token, with the prompt | 42.3 | 6.1 | 3.5 |
| Average GPU clock | 2,827 MHz | 1,734 MHz | 1,922 MHz |

The prompt is the largest difference: llama.cpp is 49 times as fast there. It processes up to 512 prompt tokens at once, and we still process one at a time. This also raises our energy per token: about a third of our time goes into the prompt.

One difference in the calculation itself is known to us. llama.cpp rounds the inputs of a matrix to INT8 before it multiplies. We calculate in FP32. [Step 07](07-start-speed.md) showed that this rounding does not cost quality.

## What we learned

- **Check a measurement against a second one.** Our first version used llama.cpp's own function for choosing the most likely token, and measured 39.8 tokens per second. `llama-bench` measured 50.4 on the same day. The function first builds a list of all 248,320 candidates, which takes 1 ms for each token. Now we search the scores directly, in 0.08 ms. Without the second measurement, we would have published an unfair comparison. We did not keep the result files of the first version.
- **One millisecond on the CPU cost five in total.** With the slow function, each token took about 5 ms longer, not 1 ms. The GPU's clock was also lower, 1,190 instead of 1,922 MHz. We do not know why. It cannot be the pauses alone: our engine of step 12 had many pauses, and ran at 2,827 MHz.

## Check your understanding

1. Why does the script compare checksums?
   <details><summary>Answer</summary>

   Two files with the same name and format can contain different numbers, for example another mix of formats. With other weights, the amount of data could differ, and so could the speed.
   </details>

2. Why must the script wait for the GPU before it stops the clock?
   <details><summary>Answer</summary>

   `llama_decode` only starts the work. Without the wait, the clock would stop while the GPU is still calculating the last token.
   </details>

3. Why does llama.cpp become slower with a longer prompt, although the weights stay the same?
   <details><summary>Answer</summary>

   The attention layers read the keys and values of all tokens so far. With 32,768 tokens, that is 2.1 GB more for every generated token.
   </details>

4. llama.cpp uses 87% of the bandwidth with the longest prompt, more than with the shortest, but it is slower. How does this fit together?
   <details><summary>Answer</summary>

   The share says how much data is read per second. Every token needs more data there, 16.9 instead of 14.7 GB, so fewer tokens are finished per second.
   </details>

5. Why do the joules per token rise so much with the prompt?
   <details><summary>Answer</summary>

   The energy for the whole prompt is divided by the 256 generated tokens. With 32,768 prompt tokens, most of the energy goes into the prompt.
   </details>

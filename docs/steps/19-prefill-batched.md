# Step 19: Process many prompt tokens at once

**Task:** 19 · **PR:** [#27](https://github.com/skycrane98/llm-inference/pull/27) and [#28](https://github.com/skycrane98/llm-inference/pull/28) · **Previous step:** [13, Choose the next token on the GPU](13-opt-sync.md)

## In short

The engine used to read a prompt one token at a time, as slowly as it writes. Now it processes up to 512 tokens together: 568 instead of 44 prompt tokens per second with a prompt of 128 tokens, so the answer starts after 0.25 instead of 2.96 seconds. To get there, the inputs of the matrices are rounded to 8 bits. This changes the scores, but on natural text we could not measure worse predictions. In a second part, a faster attention kernel shortens the wait after a prompt of 32,768 tokens from 101 to 61 seconds.

## The problem

When the engine **writes**, it needs the token before to calculate the next one. When it **reads** a prompt, it knows all tokens already. Still, it treated both the same. For every token, it read all 14.7 GB of weights from the GPU's memory. This limits both to about 59 tokens per second.

A prompt of 4,096 tokens would have taken about a minute and a half. llama.cpp needs 2.1 seconds.

## The idea

### Read the weights once for many tokens

Multiplying a matrix by one vector needs every weight once. Multiplying it by 128 vectors needs the same weights, only 128 times as many calculations. So the weights are read once and used 128 times, and reading is not the limit any more. Now it is calculating.

### Four multiplications in one instruction

The GPU has 82 core clusters. Each can start 4 instructions per clock, for 32 threads each. We measured two of them:

| Instruction | What it does | Per cluster and clock | Products per cluster and clock |
|---|---|---|---|
| FP32 multiply-add | 1 product of two FP32 numbers | 4.0 | 128 |
| `dp4a` | 4 products of small whole numbers, and their sum | 2.0 | 256 |

`dp4a` needs whole numbers with 8 bits. The weights are whole numbers from 0 to 15 already. The inputs are FP32, so they must be rounded first: 32 neighbours get a common scale, so that the largest becomes 127 or -127.

Example with the scale 0.02: the inputs 2.54, 0.31 and -1.00 become 127, 16 and -50. The second one now stands for 0.32 instead of 0.31. That is the price. llama.cpp rounds in the same way.

Only prompts are processed like this. When writing, the limit is reading the weights, so rounding would gain nothing, and the engine stays with FP32.

### Three parts that need care (part 1)

- **Attention.** A token must not see the tokens after it, although they are calculated at the same time. So each token stops at its own place in the cache.
- **DeltaNet.** Its table changes with every token, and each token needs the table that the one before it left. So the tokens still go one after the other here. But the table stays in the fast shared memory until all 512 are finished.
- **Short batches.** The matrix kernel always calculates tiles of 128 tokens. A batch of 4 takes as long as one of 128, so fewer than 10 tokens are processed one at a time.

### Scores without sums between threads (part 2)

With long prompts, attention took most of the time: every token looks at all tokens before it. For each pair of tokens, a query and a key with 256 numbers each are multiplied and added up. The result is the score of the pair.

In part 1, 32 threads shared this work, 8 numbers each. Then their 32 sums had to be added up, which takes 5 rounds of passing numbers between threads. This was more work than the 8 multiplications before it.

In part 2, one thread calculates whole scores alone: for 6 query heads and 8 tokens of the cache at the same time, from the first of the 256 numbers to the last. That is 48 scores, and nothing has to be passed on. Only turning 128 scores into shares still needs that, once for all of them. This is the same trick as in the matrix product. The values are mixed in the same way: each thread calculates 16 of the 256 columns, for 6 query heads.

## Code walkthrough

**1. [`int4_matmul_int8.cu`](../../cpp/kernels/prefill/int4_matmul_int8.cu).** `round_inputs` rounds. The codes from 0 to 15 mean -8 to 7, so every sum is too large by 8 times the sum of the inputs. `round_inputs` prepares the correction, and each sum starts with it. In the product, a thread calculates 4 rows for 16 tokens. While it uses one group of weights, it already loads the next.

**2. [`int4_matmul.cu`](../../cpp/kernels/prefill/int4_matmul.cu)** is the same product in FP32, for comparison.

**3. [`deltanet.cu`](../../cpp/kernels/prefill/deltanet.cu), [`attention.cu`](../../cpp/kernels/prefill/attention.cu) and [`mlp.cu`](../../cpp/kernels/prefill/mlp.cu)** contain the other kernels for many tokens. In `attention.cu`, `attention_batch_kernel` is from part 1 and `attention_tiles_kernel` from part 2.

**4. [`engine_prefill.cpp`](../../cpp/runtime/engine_prefill.cpp)** connects them. `add_many` goes through all layers with one row per token. Its arrays need more working memory on the GPU: 256 instead of 64 MiB.

## Run it yourself

You need the converted 27B from [step 06](06-int4-weights.md#run-it-yourself), the saved outputs and WikiText-2 from [step 07](07-start-speed.md#run-it-yourself).

### 1. Build and test

```powershell
uv run python tools/build.py
```

```powershell
uv run python tools/gpu_lock.py acquire --task 19
```

```powershell
uv run pytest tests/kernels/test_prefill.py tests/runtime/test_engine.py -s
```

Expected: all tests pass in about a minute and a half.

### 2. Measure

```powershell
uv run python -m llm_inference.bench engine --task 19 --power-mode "Turbo" --backend cuda --variant tiled-attention --model Qwen3.8-27B-INT4
```

Expected: about 570 prompt tokens per second after less than a minute. `--variant batched-prompt` is part 1, and `batched-prompt-fp32` also uses the product without rounding. With `--prompt-tokens 32768`, it takes about 7 minutes.

```powershell
uv run python tests/runtime/measure_timeline.py --prompt 4096
```

Expected: the times of all kernels in a prompt, after less than a minute.

```powershell
uv run python tests/golden/measure_rounding.py
```

Expected: the perplexity with and without rounding, after about four minutes.

```powershell
uv run python tools/gpu_lock.py release --task 19
```

| If you see | Do this |
|---|---|
| `incompatible function arguments` | The build is older than this step: do part 1 |

## Results

### Speed

Median of five runs with 256 generated tokens each:

| Prompt | Version | Prompt tokens per second | First token after | Generated tokens per second | llama.cpp: prompt, first token |
|---|---|---|---|---|---|
| 128 | [one at a time](../../results/13-cuda-Qwen3.8-27B-INT4-int4-128-20261226-132531.json) | 43.6 | 2.96 s | 41.5 | 1,459, 0.11 s |
| 128 | [at once, FP32](../../results/19-cuda-Qwen3.8-27B-INT4-int4-128-20261226-143904.json) | 263 | 0.51 s | 41.7 | |
| 128 | [at once, INT8](../../results/19-cuda-Qwen3.8-27B-INT4-int4-128-20261226-143818.json) | 568 | 0.25 s | 41.6 | |
| 128 | [part 2](../../results/19-cuda-Qwen3.8-27B-INT4-int4-128-20261226-152005.json) | **570** | **0.25 s** | 41.6 | |
| 4,096 | [at once, INT8](../../results/19-cuda-Qwen3.8-27B-INT4-int4-4096-20261226-143952.json) | 625 | 6.6 s | 39.6 | 1,946, 2.1 s |
| 4,096 | [part 2](../../results/19-cuda-Qwen3.8-27B-INT4-int4-4096-20261226-152050.json) | **689** | **6.0 s** | 39.6 | |
| 32,768 | [at once, INT8](../../results/19-cuda-Qwen3.8-27B-INT4-int4-32768-20261226-144118.json) | 323 | 101 s | 32.9 | 1,663, 19.7 s |
| 32,768 | [part 2](../../results/19-cuda-Qwen3.8-27B-INT4-int4-32768-20261226-152212.json) | **533** | **61 s** | 32.9 | |

One token at a time was not measured with 4,096 and 32,768 tokens.

### Where the time goes

Measured inside the engine with `measure_timeline.py --prompt`, in microseconds per prompt token. We kept no file of the profiles:

| Part | 4,096 tokens, part 1 | Part 2 | 32,768 tokens, part 1 | Part 2 |
|---|---|---|---|---|
| All matrices | 1,082 (63%) | 1,101 (70%) | 1,024 (32%) | 1,054 (54%) |
| Attention | 249 (14%) | **66** (4%) | 1,866 (58%) | **507** (26%) |
| DeltaNet table, one token after the other | 320 (19%) | 331 (21%) | 284 (9%) | 314 (16%) |
| Everything else, with the gaps | 70 (4%) | 73 (5%) | 66 (2%) | 70 (4%) |
| Total | 1,721 | 1,571 | 3,240 | 1,945 |

With the profiler, the engine is a little slower than in the benchmark (1,601 and 1,451 with 4,096 tokens, 3,092 and 1,876 with 32,768).

### Size of a batch

Trial with part 1, prompt tokens per second, median of five:

| Tokens in a batch | Prompt of 1,024 | Prompt of 4,096 |
|---|---|---|
| 128 | 569 | 521 |
| 256 | 681 | 618 |
| **512** | **697** | **630** |

### Correctness

| Check | Result |
|---|---|
| FP32, saved prompt of the 27B (64 tokens) | Error of the scores 0.000036, limit 0.005. The next 32 tokens are the same |
| FP32, 1,100 tokens in three batches | Error of the scores 0.0003, limit 0.005 |
| The same two checks with the attention of part 2 | 0.000021 and 0.0003, limit 0.005 |
| INT8, saved prompt of the 27B | Error of the scores 0.0156, and 0.0148 with part 2, limit 0.03. The next 32 tokens are the same |
| INT8, small model, the same prompt in different batches | Exactly the same scores |
| INT8 product against an exact one with the same rounded inputs | Error 0.0000006 at most |

The limit for INT8 is higher, because the rounding explains the error. To be sure of that, we replaced the INT8 product by the FP32 one, but kept the rounded inputs. On 24 prompts of 100 to 2,000 tokens, the median error was 0.061, and 0.058 with the INT8 product. So the rounding causes it, and not the kernel. So more than half of these prompts were above our usual limit of 0.03. (This was a trial, its code is not in the repository. The same is true for the table of batch sizes, the `dp4a` measurement and the test with some of the matrices.)

Does the rounding make the model worse? [`measure_rounding.py`](../../tests/golden/measure_rounding.py) compares 409 places in 4,096 tokens of WikiText-2:

| | One at a time, FP32 | At once, INT8 | Part 2 |
|---|---|---|---|
| Perplexity (lower is better) | 5.771 | 5.780 (+0.14%, standard error 0.13%) | 5.781 (+0.17%, standard error 0.13%) |
| Same most likely token | | 98.8% | 99.5% |
| Error of the scores | | 0.011 (median), 0.106 (largest) | 0.011 (median), 0.107 (largest) |

Both differences in perplexity are about as large as their uncertainty. So we cannot tell them apart from zero. For part 1, add `--variant batched-prompt`.

## What we learned

- **A short test can hide a problem.** With made-up tokens, the error of INT8 was 0.004. On the first long texts, it was up to 0.58.
- **But the text of the test matters, too.** Those long texts were one short text, repeated. From the third copy of our prose on, the model itself loses track, and predicts badly even without any rounding. PyTorch shows exactly the same. In such a state, any tiny change grows. A natural text gave a fair answer.
- **Rounding only some of the matrices did not help.** Each kind of matrix alone (inputs or outputs of attention and DeltaNet, or either half of the MLP) already gave errors of 0.2 to 0.4 on the worst of 14 prompts.
- **The start of an answer is a little slower now.** After a pause, the GPU needs about two seconds to reach its full speed. The slow prompts used to hide that. Now it falls into the first tokens of the answer: 26.9 ms per token for the first 32, 24.7 ms for the next, then 24.0 ms as before. The benchmark warms the GPU up first, so it does not show this.
- **Single kernels are measured too slow.** Started alone, the matrices took 1,489 microseconds per token, but only 1,082 inside the engine. So a table of where the time goes must come from the engine itself.
- **Passing numbers between threads is expensive.** The new attention kernel does at least as many multiplications as the old one, but takes only a quarter of the time (3.7 times faster inside the engine).
- **We are still 2.6 times slower than llama.cpp with 128 tokens, and 3 times with 32,768.** The matrices now take most of the time again. The DeltaNet table is the next step.

## Check your understanding

1. Why can a prompt be processed faster than text can be written?
   <details><summary>Answer</summary>

   All tokens of a prompt are known. So the weights are read once and used for many tokens. When writing, the next token is only known after the one before it is finished.
   </details>

2. Why does the engine not round the inputs when it writes?
   <details><summary>Answer</summary>

   Writing is limited by reading the weights from memory. Faster calculating would not help, but the rounding error would still be there.
   </details>

3. The sum of `code * input` must be corrected. Why, and how?
   <details><summary>Answer</summary>

   The stored codes go from 0 to 15, but mean -8 to 7. So every product is too large by 8 times the input. The correction is 8 times the sum of the inputs of the group. It is the same for all rows, so it is calculated only once.
   </details>

4. The scores change by 1%, but we call the result good. How can that be right?
   <details><summary>Answer</summary>

   The changes go in both directions. What counts is how well the model predicts the real text, and there the difference is as small as the uncertainty of the measurement.
   </details>

5. Why does the speed fall from 689 to 533 tokens per second with a longer prompt?
   <details><summary>Answer</summary>

   In the 16 attention layers, every token looks at all tokens before it. The later a token comes, the more there are. The other parts take the same time for every token.
   </details>

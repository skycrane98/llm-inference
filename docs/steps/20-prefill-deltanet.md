# Step 20: DeltaNet's table for 64 tokens at once

**Task:** 20 · **PR:** [#29](https://github.com/skycrane98/llm-inference/pull/29) · **Previous step:** [19, Process many prompt tokens at once](19-prefill-batched.md)

## In short

After step 19, the DeltaNet layers still went through a prompt one token after the other. With some algebra, 64 tokens become a few matrix products. This part is now 4.5 times faster. The engine reads a prompt of 4,096 tokens at 780 instead of 689 tokens per second.

## The problem

A DeltaNet layer keeps a table `S` for each of its 48 heads. Each token changes it, and the next token needs the changed table:

```
S          = decay · S                             forget a little
correction = beta · (value - key @ S)              what is new?
S          = S + key · correction                  write it
found      = query @ S                             read the answer
```

`key @ S` multiplies a row with the table. [Step 11](11-kernels-deltanet.md) explains these lines.

In step 19, this took 331 of the 1,571 microseconds per prompt token. It does not need many calculations. But one block handled one head, so only 48 of the GPU's 82 core clusters had work, and they often waited for the next number.

## The idea

### An example with two tokens

Take a table with a single number, 10. Both keys and queries are 1, both decays are 0.5, both betas are 0.5, and the values are 20 and 30.

One token after the other:

| Token | After forgetting | Correction | New table |
|---|---|---|---|
| 1 | 5 | 0.5 · (20 - 5) = 7.5 | 12.5 |
| 2 | 6.25 | 0.5 · (30 - 6.25) = 11.875 | 18.125 |

Now the same from the **old** table only. It fades to 0.5 · 10 for the first token and to 0.25 · 10 for the second. We compare the values with that, as if the first token had written nothing:

```
remainder 1 = 20 - 0.5 · 10  = 15
remainder 2 = 30 - 0.25 · 10 = 27.5
```

The second one ignores what token 1 wrote: 7.5, which has faded to 3.75. So we take it off:

```
correction 1 = 0.5 · 15               = 7.5
correction 2 = 0.5 · (27.5 - 3.75)    = 11.875
new table    = 0.25 · 10 + 0.5 · 7.5 + 11.875 = 18.125
```

The result is the same. And the table was read only once, before both tokens.

### The same for a whole chunk

**1. The table after token t.** `D(t)` is the product of the decays from the start of the chunk to token t. What token i wrote has faded by all decays after i, which is `D(t) / D(i)`:

```
S(t) = D(t) · S(0) + sum over i ≤ t of  D(t)/D(i) · key(i) · correction(i)
```

**2. Put this into the line for the correction.** Before token t corrects the table, it holds the same sum, but only for i < t:

```
correction(t) = beta(t) · ( value(t) - D(t) · key(t) @ S(0) - sum over i < t of A(t,i) · correction(i) )
                            \_________ remainder(t) ______/
A(t,i) = D(t)/D(i) · (key(t) · key(i))
```

`A(t,i)` is a single number: how much token t notices of what token i wrote.

**3. Solve for the corrections.** Line 2 still needs the corrections before it. For 64 tokens, these are 64 equations with 64 unknowns. All unknowns on one side:

```
(1 + beta · A) @ correction = beta · remainder
correction = W @ remainder        with  W = (1 + beta · A)⁻¹ · beta
```

`W` is a matrix with 64 × 64 numbers. In the example, it is

```
W = |  0.5     0   |        0.5 · 15                = 7.5
    | -0.125   0.5 |       -0.125 · 15 + 0.5 · 27.5 = 11.875
```

**4. Read the answers.** Putting line 1 into `found` gives a second matrix:

```
found = D · query @ S(0) + R @ correction        R(t,i) = D(t)/D(i) · (query(t) · key(i))
```

Here i goes up to t itself, because a token can find what it has just written. For `A`, i stops before t.

### Why this is faster

- `W` and `R` do not depend on the table. So they are calculated for all chunks of a batch **at the same time**.
- Only `S(0)` must wait for the chunk before. The remaining work is five matrix products per chunk.
- The columns of the table never need each other. So four blocks share each head, with 32 columns each. This gives work to all core clusters.

There are slightly more multiplications than before, because of `A`, `W` and `R`. But they are in a form that the GPU can do well: one thread calculates a small tile of the result alone, as in step 19.

## Code walkthrough

**1. [`deltanet_chunked.py`](../../python/llm_inference/reference/deltanet_chunked.py)** is the PyTorch version, close to the formulas above. Its [test](../../tests/reference/test_deltanet_chunked.py) compares it with one token after the other, and with the function that Hugging Face uses.

**2. [`deltanet_chunks.cu`](../../cpp/kernels/prefill/deltanet_chunks.cu)** has three kernels:

- `chunk_matrices_kernel` prepares `W`, `R` and the decays. `D(t)/D(i)` is the product of the decays after token i, up to t. The kernel adds up their logarithms, and only these. For `W`, each thread solves one column alone, from top to bottom.
- `state_chunks_kernel` goes through the chunks. Its table stays in shared memory until the end.
- `gated_norm_kernel` normalizes the answers and applies the gate. This needs all columns of a head, so it comes afterwards.

If the last chunk is not full, the missing tokens get a beta of 0 and no decay. They change nothing.

**3. [`engine_prefill.cpp`](../../cpp/runtime/engine_prefill.cpp)** uses them with the version `chunked-deltanet`. The older versions still go token by token.

## Run it yourself

You need the converted 27B from [step 06](06-int4-weights.md#run-it-yourself), and the saved outputs and WikiText-2 from [step 07](07-start-speed.md#run-it-yourself).

### 1. Build and test

```powershell
uv run python tools/build.py
```

```powershell
uv run pytest tests/reference/test_deltanet_chunked.py
```

Expected: `20 passed` in a few seconds. This needs no GPU.

```powershell
uv run python tools/gpu_lock.py acquire --task 20
```

```powershell
uv run pytest tests/kernels/test_prefill.py tests/runtime/test_engine.py -s
```

Expected: all tests pass in about two minutes.

### 2. Measure

```powershell
uv run python -m llm_inference.bench engine --task 20 --power-mode "Turbo" --backend cuda --variant chunked-deltanet --model Qwen3.8-27B-INT4 --prompt-tokens 4096
```

Expected: about 780 prompt tokens per second, after a bit more than a minute. `--variant tiled-attention` is the version before.

```powershell
uv run python tests/runtime/measure_timeline.py --prompt 4096
```

Expected: the times of all kernels, after less than a minute.

```powershell
uv run python tools/gpu_lock.py release --task 20
```

| If you see | Do this |
|---|---|
| `incompatible function arguments` | The build is older than this step: do part 1 |

## Results

### Speed

Median of five runs with 256 generated tokens each:

| Prompt | Measurement | Before (step 19) | After | llama.cpp |
|---|---|---|---|---|
| 128 | Prompt tokens per second | [570](../../results/19-cuda-Qwen3.8-27B-INT4-int4-128-20261226-152005.json) | [**645**](../../results/20-cuda-Qwen3.8-27B-INT4-int4-128-20261226-160928.json) | 1,459 |
| | First token after | 0.25 s | 0.22 s | 0.11 s |
| 4,096 | Prompt tokens per second | [689](../../results/19-cuda-Qwen3.8-27B-INT4-int4-4096-20261226-152050.json) | [**780**](../../results/20-cuda-Qwen3.8-27B-INT4-int4-4096-20261226-161014.json) | 1,946 |
| | First token after | 6.0 s | 5.3 s | 2.1 s |
| 32,768 | Prompt tokens per second | [533](../../results/19-cuda-Qwen3.8-27B-INT4-int4-32768-20261226-152212.json) | [**585**](../../results/20-cuda-Qwen3.8-27B-INT4-int4-32768-20261226-161132.json) | 1,663 |
| | First token after | 61.5 s | 56.0 s | 19.7 s |

The speed of generating does not change: 41.7, 39.7 and 32.9 tokens per second.

The three other files of this step in `results/` belong to a first version of the kernel, see "What we learned". It was equally fast.

### Where the time goes

Microseconds per prompt token inside the engine, from `measure_timeline.py --prompt`. We kept no file of the profiles:

| Part | 4,096 tokens, before | After | 32,768 tokens, before | After |
|---|---|---|---|---|
| All matrices | 1,101 | 1,108 (84%) | 1,054 | 1,083 (62%) |
| Attention | 66 | 71 (5%) | 507 | 534 (30%) |
| DeltaNet table | 331 | **73** (6%) | 314 | **72** (4%) |
| Everything else, with the gaps | 73 | 73 (6%) | 70 | 72 (4%) |
| Total | 1,571 | 1,325 | 1,945 | 1,761 |

### Correctness

| Check | Result |
|---|---|
| PyTorch: chunks against one token after the other, in FP64 | Difference below 10⁻¹² |
| Kernels against the ones from step 19: 1 to 150 tokens, four table sizes, slow, fast and mixed forgetting | All errors below the limit of 0.00005 |
| 27B in FP32, 1,100 tokens at once against one at a time | Error of the scores 0.00016, limit 0.005 |
| 27B in FP32, saved prompt of 64 tokens | Error of the scores 0.000019, limit 0.005 |
| 27B with INT8 inputs, saved prompt | Error of the scores 0.0145, limit 0.03. The next 32 tokens are the same |
| Perplexity on WikiText-2, INT8 against FP32 one at a time | 5.771 against 5.771 (+0.00%, standard error 0.14%) |

The perplexity is measured with 10 tokens at once, so its chunks are never full. Full chunks, and several in a row, are covered by the kernel tests and the prompts of 64 and 1,100 tokens.

## What we learned

- **"One after the other" is sometimes only a way of writing it.** The formulas look like a chain, but a chain of linear steps can be solved for a whole chunk.
- **Two correct formulas can round differently.** Our first version calculated `D(t)/D(i)` as the difference of two sums, both from the start of the chunk. If some tokens forget very fast, both sums are large, and FP32 has no digits left for the slow decays after them. In a test made for this case, the table was wrong by 1.3%. All our tests had passed, because in them all tokens of a chunk forgot at about the same speed. A separate review found it. Now the error in this case is 0.000002.
- **Prepare everything that does not depend on the state.** That part can use the whole GPU. Only the small rest has to wait.
- **The matrices are the limit now.** They take 84% of the time with 4,096 tokens. llama.cpp is still 2.5 times faster there, so its matrix product must be much faster than ours.

## Check your understanding

1. Why can the corrections of 64 tokens be calculated from the old table, although each token changes it?
   <details><summary>Answer</summary>

   Each change is known: the key times the correction, faded by the decays after it. So the effect of the earlier tokens can be calculated from the keys alone, without the table in between. That is the matrix `A`.
   </details>

2. Why is `A` zero on and above its diagonal, and why does that help?
   <details><summary>Answer</summary>

   A token does not notice what later tokens write, or what it writes itself when it calculates its correction. So the first equation has one unknown, the second one has two, and so on. They can be solved from top to bottom.
   </details>

3. Why are the decays added up as logarithms?
   <details><summary>Answer</summary>

   With fast forgetting, `D(t)` becomes so small that FP32 stores 0. Then `D(t) / D(i)` would be 0 / 0. With logarithms, the kernel only has to add up the decays between i and t.
   </details>

4. Why not use one chunk of 512 tokens instead of 8 chunks of 64?
   <details><summary>Answer</summary>

   `W` and `R` have as many rows and columns as the chunk has tokens. With 8 times as many tokens, each has 64 times as many numbers, 8 times as many per token. Solving for `W` grows even faster. We did not measure other sizes.
   </details>

5. Why can four blocks share the table of one head?
   <details><summary>Answer</summary>

   Every product works on the columns of the table separately: a column of the result needs only the same column of the table and of the values. The matrices `W` and `R` are the same for all columns.
   </details>

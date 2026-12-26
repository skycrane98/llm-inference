# Step 16: DeltaNet's memory in one pass

**Task:** 16 · **PR:** [#23](https://github.com/skycrane98/llm-inference/pull/23) · **Previous step:** [15, Fewer and larger kernels](15-opt-fusion.md)

## In short

Between its matrices, a DeltaNet layer used 12 small kernels. Now it uses two. They go over the layer's memory less often. The engine writes 37.7 tokens per second instead of 30.9, which is 75% of llama.cpp's speed.

## The problem

After [step 15](15-opt-fusion.md), a token takes 33.0 ms in the profile. The matrices need 22.8 ms of that. The rest is small kernels and the gaps between them. Of the 1,330 kernels, 576 belong to the small steps of the 48 DeltaNet layers: 12 for each layer.

They are slow for three reasons:

- **Gaps.** After each kernel, the GPU does nothing for about 3 µs.
- **Few threads.** `l2_norm` has one thread per head, so 16 threads calculate while the rest of the GPU waits. `head_norm` has 48.
- **Repeated reading.** The memory of a layer has 48 tables with 128 × 128 numbers, together 3.1 MB. Four kernels go over all of it.

## The idea

[Step 11](11-kernels-deltanet.md) explains what happens with a table `S` for each token:

```
S     = decay · S                       forget a little
delta = (value - Sᵀ·key) · beta         what is new?
S     = S + key · deltaᵀ                write it
found = Sᵀ·query                        read the answer
```

Every line needs the finished table of the line before it. That seems to require four passes: forget, read, write, read.

But the last line can be calculated before anything is written. We insert the third line into the fourth, with `S` as the table before this token:

```
found = (decay · S + key · deltaᵀ)ᵀ · query
      = decay · (Sᵀ·query) + (key·query) · delta
```

`key·query` is a single number for each head. So one pass over the old table is enough for both sums, `Sᵀ·key` and `Sᵀ·query`. A second pass writes the new table:

| | Reads of the table | Writes of the table | Per layer |
|---|---|---|---|
| Four kernels | 4 | 2 | 18.9 MB |
| One kernel | 2 | 1 | 9.4 MB |

These numbers count what the kernels ask for. The second read of the new kernel comes directly after the first one, and the table of a head has only 64 KB. So it should come from the cache of the core cluster, which has 128 KB. We did not measure how much really comes from the GPU's memory, because the profiler for that needs administrator rights. Before, some of the repeated reads probably came from a cache, too.

The number of bytes that we compare with the memory bandwidth does not change. It always counted one read and one write.

## Code walkthrough

Both kernels are in [`fused.cu`](../../cpp/kernels/deltanet/fused.cu).

**1. `conv_silu`** is the convolution followed by SiLU. Each number of the result depends on one channel only, so one thread can do both.

**2. `state_step`** does everything else. One block handles one head, and one thread handles one column of its table:

- `load_unit` brings the query and the key to length 1, together with all threads of the block, and puts them into shared memory. This is fast memory inside the core cluster that all threads of a block can read.
- Every thread walks down its column once for both sums. Then it knows `delta` and `found`.
- It walks down a second time and writes the new column.
- For the norm, the threads need the sum of all squares of the head. `block_sum` adds up one number of each thread.
- At the end, each thread writes one number of the output, multiplied with the gate.

**3. [`engine.cpp`](../../cpp/runtime/engine.cpp), `deltanet`.** The version `fused-deltanet` takes the short path. It needs the merged matrices of step 15, because all their results must be there before `state_step` starts.

## Run it yourself

You need the converted 27B from [step 06](06-int4-weights.md#run-it-yourself) and the saved outputs from [step 07](07-start-speed.md#run-it-yourself).

### 1. Build and test

```powershell
uv run python tools/build.py
```

```powershell
uv run python tools/gpu_lock.py acquire --task 16
```

```powershell
uv run pytest tests/kernels/test_deltanet_kernels.py tests/runtime/test_engine.py -s
```

Expected: `162 passed` (more after later steps) in one to two minutes. For three layers of the 27B, it prints the errors with the single kernels (`fused: False`) and with the new ones (`fused: True`).

### 2. Measure

```powershell
uv run python tests/runtime/measure_timeline.py --variant fused-deltanet
```

```powershell
uv run python -m llm_inference.bench engine --task 16 --power-mode "Turbo" --backend cuda --variant fused-deltanet --model Qwen3.8-27B-INT4
```

Expected: the times of all kernels after half a minute, and the speeds after about a minute.

```powershell
uv run python tools/gpu_lock.py release --task 16
```

| If you see | Do this |
|---|---|
| `incompatible function arguments` | The build is older than this step: do part 1 |
| `the fused kernels need merge_matrices` | You made your own version in `cuda.py`. Set `merge_matrices` to `True`, too |

## Results

### Per token, in the profile

| | Step 15 | Step 16 |
|---|---|---|
| Kernels | 1,330 | 850 |
| DeltaNet's small kernels | 3.7 ms | 1.2 ms |
| All matrices | 22.8 ms | 21.0 ms |
| Gaps | 4.4 ms | 2.9 ms |
| Total | 33.0 ms | 26.8 ms |

The matrices are the same as before. They probably became faster because the GPU ran at a higher clock.

### The whole engine

128 prompt tokens and 256 generated ones, median of five runs. The file is [`results/16-cuda-Qwen3.8-27B-INT4-int4-128-20261226-124616.json`](../../results/16-cuda-Qwen3.8-27B-INT4-int4-128-20261226-124616.json):

| Measurement | Step 15 | Step 16 | llama.cpp |
|---|---|---|---|
| **Generated tokens per second** | 30.94 | **37.71** (37.68 to 37.82) | 50.51 |
| Prompt tokens per second | 32.6 | 40.1 | 1,459 |
| Joules per generated token, with the prompt | 6.0 | 6.6 | 3.5 |
| Use of the measured bandwidth | 52% | 64% | 86% |
| Average GPU clock | 1,806 MHz | 2,274 MHz | 1,922 MHz |
| Average power | 127 W | 170 W | 173 W |

The GPU ran at a higher clock and with more power than in step 15. We do not know why the driver allowed that, and we did not measure how much of the gain comes from it. The profile gives a hint: 1.8 of the 6.2 ms that a token became faster are in the matrices, which did not change. In a short trial, both ran at a lower clock: this step reached 34.9 tokens per second at 1,749 MHz, and step 15 reached 28.8 at 1,571 MHz. We did not keep files of that trial.

### Accuracy

| Check | Error | Limit |
|---|---|---|
| Final scores of the 27B | 0.0000189 | 0.005 |
| Memory of layer 0 after 1,074 tokens | 0.0000031 | 0.00005 |
| The same with the 12 single kernels | 0.0000030 | 0.00005 |

All 32 generated tokens are the same as the saved ones.

## What we learned

- **Calculating on paper can save a pass over the data.** The formula for `found` looks as if it needs the new table. Written out, it needs only the old one.
- **Small kernels were not small.** Each of them took only a few microseconds. But 576 of them together, with their gaps, took as long as a quarter of the matrices.
- **Two ideas for `state_step` did not help.** It takes about 22 µs, and the matching kernel of llama.cpp 8 µs. We let each thread start 16 or 32 reads at once, and we kept the whole table in shared memory. In short trials, of which we kept no files, the time stayed between 1.0 and 1.1 ms per token for all versions. So we kept the simplest. If it became as fast as the one of llama.cpp, a token would take 0.7 ms less, or 2.5%.

## Check your understanding

1. Why is `key·query` calculated only once per head, and not once per column?
   <details><summary>Answer</summary>

   It multiplies the key and the query with each other, and both are the same for all columns of the head. Only `delta` is different in each column.
   </details>

2. Why can the threads not write the new table during the first pass?
   <details><summary>Answer</summary>

   Every new number contains `delta`, and `delta` needs the sum over the whole column. It is only known at the end of the first pass.
   </details>

3. Why does `conv_silu` not also do the work of `state_step`?
   <details><summary>Answer</summary>

   Three value heads share the same query and key. If each head's block calculated the convolution itself, three blocks would move the same saved inputs, and the result would be wrong.
   </details>

4. The energy per token went up, although the engine became faster. How is that possible?
   <details><summary>Answer</summary>

   The GPU used 170 instead of 127 watts, which is 34% more. The time per token fell only by 18%. Energy is power multiplied by time.
   </details>

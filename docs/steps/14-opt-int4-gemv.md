# Step 14: Reading the INT4 weights fast

**Task:** 14 · **PR:** [#19](https://github.com/skycrane98/llm-inference/pull/19) (matrices), [#20](https://github.com/skycrane98/llm-inference/pull/20) (`rms_norm`) · **Previous step:** [12, The complete CUDA engine](12-cuda-decode-loop.md)

Step 13 (removing waits) comes later: the profile of step 12 showed that this one matters far more.

## In short

A new version of the matrix product reads the INT4 weights at 668 GB/s instead of 85. All 497 matrix products of a token take 21.6 ms instead of 168.9, and the engine writes 15.1 tokens per second instead of 4.7. A second change, `rms_norm` with many threads, brings it to 28.0. In this final version, the GPU lowers its clock, and the matrices take 24.7 ms (584 GB/s).

## The problem

To write one token, the GPU multiplies 497 matrices with a vector and reads 14.4 GB of weights. In [step 12](12-cuda-decode-loop.md#where-does-the-time-go), this took 80% of the time. The memory delivers 870 GB/s ([step 02](02-bench-harness.md)), but the matrices were read at 1 to 203 GB/s.

The simple kernel has two weaknesses:

1. **One thread per row.** The GPU can work on tens of thousands of threads at a time. A matrix with 1,024 rows gives it only 1,024.
2. **One byte per load.** Every byte holds two weights, so a row of 5,120 weights needs 2,560 load instructions.

## The idea

### Many threads share a row

The weights of a row come in groups of 32, and each group has its own scale. Now every thread takes one group instead of a whole row. An example with 1,024 rows and 5,120 columns:

| | One thread per row | Shared rows |
|---|---|---|
| Threads for a row | 1 | 5,120 / 32 = 160 |
| Rows of a block | 256, all at once | 5, one after the other |
| Blocks | 4 | 205 |
| Threads | 1,024 | 32,800 |
| Weights for each thread | 5,120 | 5 × 32 = 160 |

At the end, the 160 partial results of a row must be added up. Threads run in **warps** of 32 that execute the same instruction together. Within a warp, threads can pass numbers to each other directly: in 5 steps, 32 numbers become 16, 8, 4, 2 and 1. The 5 sums of the 5 warps go into **shared memory**, a small and fast memory of the block, and one thread adds them up.

There is a second advantage. A thread stays with its 32 columns for all rows of the block. So it reads its 32 inputs once and keeps them in **registers**, the fastest memory there is.

### 16 bytes per load

A group of 32 weights has exactly 16 bytes, and a GPU thread can load 16 bytes with one instruction. The groups of neighbouring threads are neighbours in memory. So the 32 threads of a warp ask for 512 bytes in a row, and use every one of them. That is what the memory is good at: it always delivers pieces of 32 bytes ([CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html), section on coalesced memory access).

### How many blocks?

The GPU has 82 core clusters (NVIDIA calls them streaming multiprocessors), and each block runs on one of them. With too few blocks, the GPU has gaps. With too many, every block first loads its inputs again, and the last blocks start late while everything waits for them.

We measured it in the whole model. All times are for one token:

| Blocks per cluster | 2 | 3 | 4 | 8 |
|---|---|---|---|---|
| All matrices | 23.3 ms | **22.5 ms** | 22.7 ms | 24.4 ms |
| 17,408 × 5,120 (160 threads per block) | 10.4 ms | **9.1 ms** | 9.4 ms | 9.3 ms |
| 5,120 × 17,408 (544 threads per block) | **4.6 ms** | 5.7 ms | 5.3 ms | 6.3 ms |

So the kernel uses 3 blocks per cluster, and 2 if a block has more than 256 threads. To repeat this, change `wanted` in `launch_split` and run the profile from below with `--variant int4-wide`.

It also matters how the rows are divided. If 5,120 rows are cut into blocks of 15, there are 342 blocks: 4 for each cluster and 14 left over. Those 14 run alone at the end. With 16 rows, there are 320 blocks, and nothing is left over. With 4 blocks per cluster, this change alone reduced all matrices from 23.4 to 22.7 ms.

## Code walkthrough

The new code is in [`int4_matvec.cu`](../../cpp/kernels/linear/int4_matvec.cu), except `warp_sum`, which is in [`linear.h`](../../cpp/kernels/linear/linear.h).

**1. `int4_matvec_split_kernel`** is one kernel with two versions, so that we can measure the work split alone. `split` shares the rows, but still reads single bytes and reads its inputs again for every row. `wide` also reads 16 bytes at once and keeps the inputs in registers.

**2. `group_sum`** multiplies the 32 weights of a group. The scale is the same for all of them, so it is multiplied only once, at the end.

**3. `warp_sum`** adds up the numbers of a warp. `__shfl_xor_sync` returns the number of another thread, first at a distance of 16, then 8, 4, 2 and 1.

**4. The last loop** adds the sums of the warps, always in the same order. Atomic additions would be shorter, but their order is random. FP32 results depend on the order, so the same prompt could give slightly different scores each time.

**5. `launch_split`** chooses the number of blocks. It asks the GPU how many clusters it has.

**6. [`cuda.py`](../../python/llm_inference/cuda.py), `KERNEL_VARIANTS`.** Every version of the engine has a name, and the newest is the default. `simple` is step 12, `int4-split` and `int4-wide` are the two versions of the matrices, and `rms-norm` is `int4-wide` with the change from part 2.

### Why the weights are not rearranged

We had planned to reorder the weights when they are copied to the GPU. The largest matrix now reaches 804 GB/s with the same layout as in the file. That is 92% of the measured maximum, so the layout is not what limits us.

## Part 2: `rms_norm`

After the matrices, one small kernel took 53% of the time. `rms_norm` divides a vector by its average size, and the simple version uses a single thread for a whole vector. It runs 161 times per token and takes 0.22 ms on average. 129 of these vectors have 5,120 numbers. The other 32 calls are for the queries and keys of attention, with several short vectors each.

The new version in [`rms_norm.cu`](../../cpp/kernels/linear/rms_norm.cu) uses the same method as the matrices. One block handles one vector. For 5,120 numbers it has 1,024 threads, and each takes 5 of them. They add up their squares with `warp_sum` and through shared memory. Then they wait for each other at a **barrier** (`__syncthreads`), because every thread needs the total before it can divide its own numbers.

We measured three block sizes in the whole model:

| Threads per block | 256 | 512 | 1,024 |
|---|---|---|---|
| All `rms_norm` of a token | 1.87 ms | 1.13 ms | **0.72 ms** |

More than 1,024 threads are not possible in one block.

### A surprise: the GPU slows down

`rms_norm` now takes 0.7 instead of 35.3 ms, but the matrices became slower: 24.7 instead of 21.6 ms, with exactly the same code. The benchmark also records the GPU's clock and power:

| Mean during the benchmark | GPU clock | Memory clock | Power |
|---|---|---|---|
| Slow `rms_norm` | 2,689 MHz | 14,101 MHz | 118 W |
| Fast `rms_norm` | 1,734 MHz | 14,101 MHz | 116 W |

While the fast version runs, the driver reports `SW Power Cap` as the reason for the lower clock. You can see it with `nvidia-smi -q -d PERFORMANCE`. With the slow version, it reported no reason.

A likely explanation: the slow `rms_norm` kept only one thread busy, so the GPU could rest 161 times per token. Now the matrices follow each other almost without a break. But we have not proven this. We also do not know why the driver acts at 116 W already: the limit is 175 W, and the bandwidth test of step 02 used 172 W on average.

### An attempt that did not help

If the calculation is slower at a lower clock, a kernel with fewer instructions should be faster. We tested that. The compiler needs five instructions per weight: shift, mask, subtract 8, convert to FP32, multiply and add. With a trick, three are enough. An FP32 number from 1 to 2 keeps its fraction in its lower bits. Put the code there, and the number is `1 + code / 16`, without any conversion. The rest is corrected once per group:

```
sum((code - 8) * x) = 16 * sum((1 + code / 16) * x) - 24 * sum(x)
```

The results were right, but all matrices together took 25.2 instead of 25.5 ms, measured directly after each other. That is no more than the normal variation, so we did not keep this version. The number of instructions is not what limits the matrices now. What does is still open.

## Run it yourself

You need the converted 27B from [step 06](06-int4-weights.md#run-it-yourself) and the saved outputs from [step 07](07-start-speed.md#run-it-yourself). Close other programs that use the GPU.

### 1. Build and test

```powershell
uv run python tools/build.py
```

```powershell
uv run python tools/gpu_lock.py acquire --task 14
```

```powershell
uv run pytest tests/kernels/test_linear.py tests/runtime/test_engine.py -s
```

Expected: `170 passed` (more after later steps) in less than a minute, and the errors of the scores.

### 2. See where the time goes

```powershell
uv run python tests/runtime/measure_timeline.py --variant rms-norm
```

Expected: the times of all kernels after about half a minute. `rms-norm` is the version of this step. The older ones are `int4-wide`, `int4-split` and `simple`.

### 3. Measure the speed

Connect the power supply and set the power mode to Turbo.

```powershell
uv run python -m llm_inference.bench engine --task 14 --power-mode "Turbo" --backend cuda --variant rms-norm --model Qwen3.8-27B-INT4
```

Expected: after about 2 minutes, the speeds and `Result written: ...`.

```powershell
uv run python tools/gpu_lock.py release --task 14
```

| If you see | Do this |
|---|---|
| `no kernel rms_norm/parallel`, `no kernel int4_matvec/wide` or `incompatible function arguments` | The build is older than this step: do part 1 |
| `skipped` | The converted 27B or the saved outputs are missing |
| `GPU is locked` | Another job uses the GPU. Wait until it is finished |
| Much lower speeds | Another program uses the GPU, or the laptop runs on battery |

## Results

### The matrices, per token

Measured with the slow `rms_norm` (`--variant int4-wide`), so without the lower clock:

| Matrix | Number | `simple` | `split` | `wide` | `wide`, read at |
|---|---|---|---|---|---|
| 17,408 × 5,120 | 128 | 36.5 ms | 55.7 ms | 9.2 ms | 700 GB/s |
| 5,120 × 17,408 | 64 | 58.2 ms | 27.1 ms | 4.7 ms | 688 GB/s |
| 10,240 × 5,120 | 48 | 13.3 ms | 12.5 ms | 2.1 ms | 676 GB/s |
| 5,120 × 6,144 | 64 | 21.0 ms | 9.7 ms | 2.0 ms | 576 GB/s |
| 6,144 × 5,120 | 48 | 13.2 ms | 7.5 ms | 1.4 ms | 625 GB/s |
| 248,320 × 5,120 | 1 | 3.5 ms | 6.1 ms | 0.9 ms | 804 GB/s |
| 12,288 × 5,120 | 16 | 4.5 ms | 4.9 ms | 0.8 ms | 700 GB/s |
| 1,024 × 5,120 | 32 | 8.7 ms | 1.0 ms | 0.3 ms | 280 GB/s |
| 48 × 5,120 | 96 | 10.0 ms | 0.3 ms | 0.3 ms | 48 GB/s |
| **All** | **497** | **168.9 ms** | **124.8 ms** | **21.6 ms** | **668 GB/s** |

668 GB/s are 77% of the measured maximum.

### The whole engine

128 prompt tokens and 256 generated ones, median of five runs:

| Measurement | Step 12 | Matrices | Matrices and `rms_norm` |
|---|---|---|---|
| **Generated tokens per second** | 4.704 | 15.076 | **27.984** |
| Lowest to highest | 4.701 to 4.705 | 14.840 to 15.092 | 27.978 to 28.011 |
| Prompt tokens per second | 4.805 | 15.533 | 29.584 |
| Time to the first token | 26.85 s | 8.31 s | 4.36 s |
| Joules per generated token, with the prompt | 42.3 | 11.8 | 6.1 |
| Use of the measured bandwidth | 8.0% | 25.5% | 47.4% |
| Average GPU clock | 2,827 MHz | 2,689 MHz | 1,734 MHz |
| Error of the final scores (limit 0.005) | 0.0000190 | 0.0000214 | 0.0000165 |
| File in `results/` | [step 12](12-cuda-decode-loop.md#results) | [`...113840.json`](../../results/14-cuda-Qwen3.8-27B-INT4-int4-128-20261226-113840.json) | [`...115216.json`](../../results/14-cuda-Qwen3.8-27B-INT4-int4-128-20261226-115216.json) |

All 32 generated tokens are the same as the saved ones in the three versions of this table. `split` was checked with the small model and in the kernel tests, but not with the whole 27B.

### Prediction and result

| | Predicted | Measured |
|---|---|---|
| All matrices | 20 to 30 ms | 21.6 ms |
| One token | 63 to 73 ms | 66.6 ms |
| Large matrices, share of the measured maximum | 60 to 85% | 66 to 92% |
| Splitting rows helps matrices with few rows most | yes | yes: 48 rows 34 times as fast, 1,024 rows 9 times |
| `rms_norm` | 0.3 to 1 ms | 0.7 ms |
| One token after part 2 | 31 to 33 ms | **35.5 ms**, slower than predicted |

We did not expect the lower clock when we made the last prediction.

## What we learned

- **Splitting the work is not enough.** The three matrices with the most rows had enough threads already, and `split` even made them slower. Only `wide` made every matrix faster than `simple`. It changes two things at once, the 16-byte loads and the inputs in registers. We did not measure how much each of them contributes.
- **Small matrices stay slow.** A matrix with 48 rows has 0.14 MB, which the memory delivers in 0.2 µs. The kernel needs 2.9 µs, most of it to start and to finish. Faster loads do not help there. Fewer and larger kernels would.
- **A faster kernel can slow down the others.** The matrices became 14% slower without any change to them. So the times of single kernels cannot simply be subtracted from each other.
- **Test an explanation before you build on it.** Fewer instructions sounded like the obvious next step. A small experiment showed that they do not help.
- **The gaps start to matter.** They take 4.9 ms per token, as in step 12, but that is now 14% of the time instead of 2%.
- **Measure a kernel in the real model.** The GPU has a cache of 64 MB. Every matrix except the output layer fits into it. In a loop that repeats one matrix, its weights could come from this cache, and the result would be far too good. In the model, 14 GB of other weights are read in between.

## Check your understanding

1. Why does a thread take exactly 32 weights?
   <details><summary>Answer</summary>

   They share one scale, and their codes have exactly 16 bytes, which fit into one load instruction.
   </details>

2. Why does each block handle several rows, instead of one block per row?
   <details><summary>Answer</summary>

   Every block first loads its part of x, and has a cost for starting and finishing. With several rows, these costs are shared. The inputs stay in the registers.
   </details>

3. The memory delivers 870 GB/s. Why can no change to this kernel make the matrices faster than 16.6 ms per token?
   <details><summary>Answer</summary>

   The weights have 14.4 GB, and every one of them is needed for every token. 14.4 GB at 870 GB/s take 16.6 ms.
   </details>

4. Why are the sums of the warps not added with atomic operations?
   <details><summary>Answer</summary>

   Their order would change from run to run. FP32 additions are rounded, so another order can give another result. We want the same output for the same input.
   </details>

5. In part 1, the matrix products became almost 8 times as fast, but the engine only about 3 times. Why?
   <details><summary>Answer</summary>

   The other 43 to 45 ms of a token stayed about the same. Before, they were 20% of the time, and now they are two thirds. This is Amdahl's law: the part that you do not improve limits the total gain.
   </details>

6. Why does `rms_norm` need a barrier, but `residual_add` does not?
   <details><summary>Answer</summary>

   In `residual_add`, every thread needs only its own numbers. In `rms_norm`, every thread needs the sum over all numbers. The barrier makes sure that all parts of the sum are there.
   </details>

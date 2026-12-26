# Step 15: Fewer and larger kernels

**Task:** 15 · **PR:** [#22](https://github.com/skycrane98/llm-inference/pull/22) · **Previous step:** [03, How fast is llama.cpp?](03-llamacpp-baseline.md)

## In short

Matrices that are multiplied with the same input now share one kernel. A token needs 1,330 kernels instead of 1,570, and the engine writes 30.9 tokens per second instead of 28.0. That is 61% of llama.cpp's speed.

## The problem

After [step 14](14-opt-int4-gemv.md), all matrices of a token take 24.7 ms. Reading their weights at the measured memory speed would take only 16.6 ms. The difference is 8 ms for 497 kernels, or 16 µs for each on average. A kernel needs some time until all its threads work, and at the end the GPU waits for the last ones. Between two kernels, there is another gap of 3 µs.

So fewer and larger kernels should be better.

llama.cpp does exactly that. We recorded one of its tokens with the same profiler as ours: it needs only 805 kernels. Its largest kernels handle several matrices at once.

## The idea

In every layer, some matrices are multiplied with the same vector:

| | Matrices | Rows together |
|---|---|---|
| DeltaNet layer | `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b` | 10,240 + 6,144 + 48 + 48 = 16,480 |
| Attention layer | `q_proj`, `k_proj`, `v_proj` | 12,288 + 1,024 + 1,024 = 14,336 |
| MLP, in every layer | `gate_proj`, `up_proj` | 17,408 + 17,408 = 34,816 |

A matrix-vector product calculates every row on its own. So it makes no difference whether the rows belong to one matrix or to several. If we put matrices below each other, one kernel can handle all of them:

```
| A |         | A · x |
| B |  · x =  | B · x |
```

The kernel itself does not change. It only needs all rows to lie behind each other in memory, and its results land behind each other too.

## Code walkthrough

**1. [`memory_plan.cpp`](../../cpp/runtime/memory_plan.cpp), `plan_memory`.** INT4 matrices that follow each other and have the same number of columns are now placed directly behind each other: first the codes of all of them, then the scales of all of them. Before, each matrix had its codes and its scales together. Every matrix still has its own name and address. So nothing else had to change: loading, tests and all older versions of the engine work as before.

**2. [`engine.cpp`](../../cpp/runtime/engine.cpp), `joined`.** It makes one matrix out of several neighbours, by adding up their rows. It reports an error if they are not neighbours. Nothing is copied.

**3. The results.** `qkv`, `all` and `gate_up` are arrays in the scratch memory. The single results are parts of them, in the same order as the matrices. The kernels after the product use these parts and do not notice the change.

**4. [`cuda.py`](../../python/llm_inference/cuda.py).** The new version is called `merged-matrices`.

## Run it yourself

You need the converted 27B from [step 06](06-int4-weights.md#run-it-yourself) and the saved outputs from [step 07](07-start-speed.md#run-it-yourself).

### 1. Build and test

```powershell
uv run python tools/build.py
```

```powershell
uv run python tools/gpu_lock.py acquire --task 15
```

```powershell
uv run pytest tests/runtime -s
```

Expected: all tests pass in about a minute, and the errors of the scores are printed.

### 2. Measure

```powershell
uv run python tests/runtime/measure_timeline.py --variant merged-matrices
```

```powershell
uv run python -m llm_inference.bench engine --task 15 --power-mode "Turbo" --backend cuda --variant merged-matrices --model Qwen3.8-27B-INT4
```

Expected: the times of all kernels after half a minute, and the speeds after about a minute and a half.

```powershell
uv run python tools/gpu_lock.py release --task 15
```

| If you see | Do this |
|---|---|
| `incompatible function arguments` | The build is older than this step: do part 1 |
| `no variant merged-matrices` | You are on an older version of the code |

## Results

| Per token | Step 14 | Merged matrices |
|---|---|---|
| Kernels | 1,570 | 1,330 |
| Of these, matrix products | 497 | 257 |
| Time of all matrices | 24.7 ms | 22.8 ms |
| Weights read at | 584 GB/s | 633 GB/s |
| Gaps | 4.9 ms | 4.4 ms |
| Total in the profile | 35.5 ms | 33.0 ms |

128 prompt tokens and 256 generated ones, median of five runs. The file is [`results/15-cuda-Qwen3.8-27B-INT4-int4-128-20261226-122955.json`](../../results/15-cuda-Qwen3.8-27B-INT4-int4-128-20261226-122955.json):

| Measurement | Step 14 | Merged matrices | llama.cpp |
|---|---|---|---|
| **Generated tokens per second** | 27.98 | **30.94** (30.60 to 31.09) | 50.51 |
| Prompt tokens per second | 29.6 | 32.6 | 1,459 |
| Joules per generated token, with the prompt | 6.1 | 6.0 | 3.5 |
| Use of the measured bandwidth | 47% | 52% | 86% |
| Average GPU clock | 1,734 MHz | 1,806 MHz | 1,922 MHz |

The error of the final scores is 0.0000165, the same as before, and all 32 generated tokens are the same as the saved ones.

**Prediction:** 32 tokens per second. We expected to save 20 µs for each of the 240 kernels, the average cost of a kernel. In the profile, it was only 10 µs. The likely reason: small matrices cost less than the average. From the table in [step 14](14-opt-int4-gemv.md), we can calculate the time beyond reading the weights. It is about 3 µs for a matrix with 48 rows, 7 µs for 1,024 rows, and 14 µs for 17,408 rows. More than half of the kernels that we saved were of the two small sizes.

The benchmark improved more than the profile, by 3.4 instead of 2.5 ms per token. The GPU's clock was also 4% higher there. We did not measure how much of the gain comes from that.

## What we learned

- **A better memory layout can make code simpler.** We first planned a new kernel that handles several matrices. With the right order in memory, the old one was enough.
- **An average can mislead.** The cost of a kernel grows with the size of its matrix. We should have added up the costs of exactly those kernels that disappear.
- **The order of the kernels can change the GPU's clock.** In a first version of this step, the older version `rms-norm` also started its matrix products in a new order, several directly after each other. It did the same work, but reached only 20 tokens per second, at 1,134 MHz. With the old order, it is as fast as in step 14: [28.02 tokens per second](../../results/15-cuda-Qwen3.8-27B-INT4-int4-128-20261226-123622.json). We do not know why the order has this effect. We did not keep the result files of the slow version.
- **It is not the waiting CPU.** Our CPU thread checks all the time whether the GPU is finished. We suspected that this takes power away from the GPU, and tested a version in which it sleeps. In three short runs each, both reached 28 to 29 tokens per second at the same clock. We did not keep these files either.

## Check your understanding

1. Why can one kernel multiply several matrices, without knowing where one ends?
   <details><summary>Answer</summary>

   Each result depends on only one row and the input. The input is the same for all rows, so the borders between the matrices do not matter.
   </details>

2. Why can `down_proj` not be merged with `gate_proj` and `up_proj`?
   <details><summary>Answer</summary>

   Its input is calculated from the results of the other two. It has to wait for them. It also has another number of columns.
   </details>

3. Why do the codes of all matrices come first, and then all scales?
   <details><summary>Answer</summary>

   The kernel finds the codes of a row with `row * bytes per row`, counted from one starting address, and the scales in the same way. If the scales of the first matrix lay between the codes, this would no longer work for the second one.
   </details>

4. The same weights are read as before. Why is it faster?
   <details><summary>Answer</summary>

   Every kernel has a start, in which not all threads work yet, and an end, in which the GPU waits for the last ones. With fewer kernels, this happens less often. There are also fewer gaps.
   </details>

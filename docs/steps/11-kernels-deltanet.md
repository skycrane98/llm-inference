# Step 11: Simple Gated DeltaNet kernels

**Task:** 11 · **PR:** [#16](https://github.com/skycrane98/llm-inference/pull/16) · **Previous step:** [10, attention and KV cache kernels](10-kernels-attention.md)

## In short

Nine new kernels calculate Gated DeltaNet, the layer type of 48 of the 27B's 64 layers, for one token at a time. Three real layers agree with the PyTorch model, one of them over 1,074 tokens. All parts of a layer now exist as CUDA kernels. We also found that rounding makes the layer's memory drift slowly in long texts. PyTorch drifts in the same way, and up to 32,768 tokens the error stays below our limit.

## The problem

DeltaNet keeps one memory of fixed size and changes **all** of it with every token. That has two consequences:

- A mistake stays. What is wrong at token 10 still has an effect at token 1,000, and the model keeps writing fluent text.
- Rounding could add up. Attention stores each key once and never touches it again. Here, the same number is rounded thousands of times.

So this step has to show two things: that the kernels are right, and that they stay right.

## The idea

[Step 05](05-reference-deltanet.md#the-idea) explains the layer. In short, each of the 48 value heads has a table of 128 × 128 numbers. For each token, four kernels go over it:

```
state_decay     table = table * decay                      forget a little
state_read      remembered = table read with the key       what is already there?
state_update    table += key × (value - remembered) * beta write only the difference
state_read      found = table read with the query          the result
```

The first and the second read are the same calculation with another vector, so they are one kernel that runs twice.

### An example to follow on paper

One head with a table of 2 rows and 2 columns, empty at the start. **Reading** multiplies each row by one number of the vector and adds the rows up. **Writing** adds the correction to each row, multiplied by one number of the key.

**Token 1:** key (1, 0), query (1, 0), value (8, 4), beta 1, decay 1.

| Step | Calculation | Table: row 1, row 2 |
|---|---|---|
| Forget | everything × 1 | (0, 0), (0, 0) |
| Read with the key | 1 × (0, 0) + 0 × (0, 0) = (0, 0) | |
| Write | correction = ((8, 4) - (0, 0)) × 1 = (8, 4). Row 1 gets 1 × (8, 4), row 2 gets 0 × (8, 4) | (8, 4), (0, 0) |
| Read with the query | 1 × (8, 4) + 0 × (0, 0) = **(8, 4)** | |

**Token 2:** key (0, 1), query (1, 1), value (2, 6), beta 0.5, decay 0.5.

| Step | Calculation | Table: row 1, row 2 |
|---|---|---|
| Forget | everything × 0.5 | (4, 2), (0, 0) |
| Read with the key | 0 × (4, 2) + 1 × (0, 0) = (0, 0) | |
| Write | correction = ((2, 6) - (0, 0)) × 0.5 = (1, 3), into row 2 | (4, 2), (1, 3) |
| Read with the query | 1 × (4, 2) + 1 × (1, 3) = **(5, 5)** | |

The query (1, 1) fits both keys, so it gets both values added up.

**Token 3:** key and query (1, 0), value (8, 4), beta 0.5, decay 1. Try it before you read on.

The table already gives (4, 2) for this key. The difference is (4, 2), and half of it is (2, 1). Row 1 becomes (6, 3), and so does the result. The test `test_writing_and_reading_one_fact` gives these three tokens to the real kernels.

### What happens around the table

```
q, k, v = split(silu(conv(in_proj_qkv · x)))      10,240 numbers: 2,048 + 2,048 + 6,144
q, k    = q / length(q) / sqrt(128), k / length(k)
beta    = sigmoid(in_proj_b · x)                  one number per value head
decay   = exp(-exp(A_log) * softplus(in_proj_a · x + dt_bias))
...the four kernels above...
change  = out_proj · (norm(found) * silu(in_proj_z · x))
```

`softplus(y) = log(1 + exp(y))` is a smooth version of "y, but never below 0". The exponent is therefore never above 0, and `decay` is between 0 and 1.

## Code walkthrough

**1. [`conv.cu`](../../cpp/kernels/deltanet/conv.cu): the convolution.** Each of the 10,240 channels has its own 4 weights: for the current token and the 3 before it. One thread handles one channel. No other thread touches the history of this channel, so the thread can also move it up by one token. The three parts q, k and v lie one after the other in the result. Splitting them needs no kernel, only three addresses.

**2. [`heads.cu`](../../cpp/kernels/deltanet/heads.cu): the numbers of each head.** Two kernels need a closer look:

- `head_norm` looks like `rms_norm` from [step 09](09-kernels-mlp.md), but multiplies by `weight` and not by `1 + weight`. The two norms of this model really are different.
- `decay_factor` does not calculate `log(1 + exp(y))` as it is written. For y = 100, `exp(y)` does not fit into FP32, and the head would forget everything. The kernel uses `max(y, 0) + log1p(exp(-|y|))`, which is the same value. `log1p(z)` is `log(1 + z)` without losing the digits of a small z.

**3. [`state.cu`](../../cpp/kernels/deltanet/state.cu): the table.** `state_decay` and `state_update` use one thread for each of the 786,432 numbers. `state_read` uses one thread per result, which walks down one column. `head / sharing` finds the query/key head: the value heads 0 to 2 use head 0, the heads 3 to 5 use head 1, and so on.

**4. [`register.cu`](../../cpp/kernels/deltanet/register.cu)** lists the arrays. The matrix products and the last gate, `silu_gate`, come from step 09.

**5. [`memory_plan.cpp`](../../cpp/runtime/memory_plan.cpp) and [`model_memory.cpp`](../../cpp/runtime/model_memory.cpp): a correction.** The runtime reserved 2 bytes for each number in the history of the convolution. Since [step 06](06-int4-weights.md#which-precision-between-the-steps) it is FP32, which needs 4. That is 2.8 MiB more for the whole model.

**6. [`deltanet_layer.py`](../../tests/kernels/deltanet_layer.py) and [`test_deltanet_kernels.py`](../../tests/kernels/test_deltanet_kernels.py): the tests.** First each kernel alone, with random numbers. Some of the tables are not square, so that exchanging rows and columns shows. Then `DeltaNetOnTheGpu` puts all kernels in order and processes a real text. The two versions never see each other's memory, so an early error can grow.

## Are the results right?

The reference is our PyTorch code on the CPU. The error is `length(ours - reference) / length(reference)`. The limit is the one from [step 06](06-int4-weights.md#how-the-limits-were-chosen).

| Real layer | Tokens | Memory | Convolution inputs | Output, worst token |
|---|---|---|---|---|
| 0 | 1,074 | 0.0000030 | 0.0000009 | 0.0000040 |
| 30 | 64 | 0.0000013 | 0.0000011 | 0.0000028 |
| 62 | 64 | 0.0000015 | 0.0000010 | 0.0000024 |
| **Limit** | | 0.00005 | 0.00005 | 0.00005 |

Memory and convolution inputs are compared every 64 tokens, and the table shows the largest error. The input of layer 0 is a real text. The other two get the outputs saved in [step 07](07-start-speed.md).

### Do the tests find mistakes?

We put 24 mistakes into the kernels on purpose. The tests with random numbers found all of them:

| Kernel | Mistakes |
|---|---|
| `conv_step` | weights in reverse order; history not moved; oldest input missing; new input not stored |
| `silu`, `sigmoid` | sigmoid instead of SiLU; wrong sign, in both |
| `l2_norm` | eps missing; mean instead of sum; scale missing |
| `decay_factor` | `log(1 + exp(y))` as written; `log(1 + z)` instead of `log1p`; bias missing; `exp` of `A_log` missing |
| `state_decay` | every head uses the first decay |
| `state_read` | rows and columns exchanged; wrong shared head; last row missing |
| `state_update` | whole value instead of the difference; beta missing; wrong shared head |
| `head_norm` | `1 + weight`; eps missing; sum instead of mean |

## Does the error grow with the text?

Yes, in the memory, and slowly.

![Rounding errors in DeltaNet, by length of the text](11-drift.svg)

For the kernels against PyTorch, the memory's error rises from 0.0000009 after 64 tokens to 0.0000030 after 1,074. The output's error stays about the same. That raised two questions.

**Which of the two is wrong?** Both. We calculated the same formula in FP64, which has 9 more digits and counts as exact here. PyTorch in FP32 moves away from it too:

| Tokens | PyTorch, FP32 | With another way to forget |
|---|---|---|
| 1,024 | 0.0000023 | 0.0000009 |
| 4,096 | 0.0000058 | 0.0000014 |
| 16,384 | 0.0000132 | 0.0000024 |
| 32,768 | 0.0000204 | 0.0000042 |

**Where does it come from?** From `decay`. Some heads keep about 99.999% of their table per token. Just below 1, neighbouring FP32 numbers are 0.00000006 apart. A decay of 0.99999 means "remove 0.00001", and this small part is rounded to steps of 0.00000006, so it can be wrong by 0.3%. Slow heads multiply thousands of such factors.

Three measurements support this:

- After 8,192 tokens, 15 of the 48 heads keep more than 99.9% of their table per token. They cause 98% of the error.
- The last column of the table stores the part to remove instead of the part to keep. A small number has all its digits in FP32. The error becomes about 5 times smaller at 32,768 tokens.
- The kernels and PyTorch use different `exp` functions, whose last digit differs for 38% of the decays. When we gave the kernels PyTorch's decays, their difference stayed at 0.0000012 instead of rising to 0.0000030.

**The decision:** we keep the official calculation. This project follows the way in which the official code does inference, and at 32,768 tokens the error is still less than half of the limit. The FP16 KV cache causes an error of 0.00038 in the attention layers, almost 20 times as much. Texts above 32,768 tokens are **not measured**. If the error keeps growing like this, it would pass 0.00005 in much longer texts.

## How fast are they?

These are trial numbers from the tests. An official speed measurement comes with the complete engine.

**One layer** (layer 0, median of 1,074 tokens):

| Kernel | Time |
|---|---|
| `int4_matvec`: `in_proj_qkv`, `in_proj_z`, `out_proj` | 283, 300 and 353 µs |
| `int4_matvec`: `in_proj_a`, `in_proj_b` | 95 µs each |
| `state_decay`, `state_update` | 35 and 18 µs |
| `state_read`, twice | 15 µs each |
| `conv_step`, `head_norm` | 32 and 22 µs |
| `l2_norm`, twice | 18 µs each |
| `silu`, `sigmoid`, `decay_factor`, `silu_gate` | 11 to 12 µs each |

Together this is about 1.34 ms, and the five matrix products take 84% of it. All 48 layers would need about 64 ms per token (calculated, not measured). Unlike attention, this does not depend on the length of the text.

- **`in_proj_a` and `in_proj_b` are tiny and slow.** Each has 48 rows, so 48 threads do all the work. They read 213 times fewer weights than `in_proj_qkv`, but need a third of its time.
- **The table is read four times and written twice.** For all 48 layers that moves 0.91 GB per token. One combined pass would need 0.30 GB (both calculated). A later step does this.
- **`state_decay` is slower than `state_update`, although it does less.** Its fastest run took 13 µs, but half of the runs took 35 µs or more. We do not know why yet. The profile of the complete engine should show it.

## Run it yourself

You need the converted 27B from [step 06](06-int4-weights.md#run-it-yourself) and the saved outputs from [step 07](07-start-speed.md#run-it-yourself). Part 4 also needs the WikiText-2 text from step 07.

### 1. Build

```powershell
uv run python tools/build.py
```

Expected: `Build finished`, in less than a minute.

### 2. Test the DeltaNet kernels

Close other programs that use the GPU.

```powershell
uv run python tools/gpu_lock.py acquire --task 11
```

```powershell
uv run pytest tests/kernels/test_deltanet_kernels.py -s
```

Expected: `93 passed`, in about 35 seconds. It prints the times and errors of three real layers.

### 3. Run all tests

```powershell
uv run pytest
```

Expected: `464 passed`, in about 3 minutes.

### 4. Measure the drift

```powershell
uv run python tests/kernels/measure_drift.py
```

Expected: two tables like those above and `Chart: 11-drift.svg`, in about 50 seconds. It draws the chart of this guide again. Your last digits may differ.

```powershell
uv run python tools/gpu_lock.py release --task 11
```

| If you see | Do this |
|---|---|
| `no kernel state_read/simple` | The build is older than this step: do part 1 |
| `skipped` | The converted 27B or the saved outputs are missing. The message names the file |
| `wiki.test.raw` not found | The text from step 07 is missing. Only part 4 needs it |

## Record your results

| Measurement | Agent's trial | Official |
|---|---|---|
| DeltaNet tests | 93 passed | 93 passed |
| All tests | 464 passed | 464 passed |
| Layer 0, 1,074 tokens: memory, largest error | 0.0000030 | 0.0000030 |
| Layer 0, 1,074 tokens: output, worst token | 0.0000040 | 0.0000040 |
| PyTorch against FP64, 32,768 tokens | 0.0000204 | 0.0000204 |

The first four numbers come from parts 2 and 3, the last one from part 4. Official results recorded on 2026-12-25, on an RTX 5090 Laptop GPU. This step has no file for `results/`.

## What we learned

- **A small test can hide a trend.** With 64 tokens, nothing was visible. The simulation before this step used one implementation of `exp` for both sides, and did not show the growth either.
- **The reference is not the truth.** Two versions that agree can both be wrong in the same way. Only the FP64 calculation showed how far.
- **Numbers just below 1 are a weak spot of floating point.** Storing 1 - x instead of x keeps the digits that matter.
- **Following the official code has a price here,** but a small one compared with the KV cache in FP16.

## Check your understanding

1. Why must the table be decayed before the first read, and not after it?
   <details><summary>Answer</summary>

   The correction is the difference between the new value and what the table gives. If the table shrinks after that read, the difference was calculated for a table that no longer exists, and the result misses the value.
   </details>

2. Two reads and an update could be combined into one pass over the table. Why is the first read a problem?
   <details><summary>Answer</summary>

   The update of any row needs the finished sum over all rows. So the first read must be complete before the first write can start. A later step has to solve this.
   </details>

3. What would happen if `head_norm` used `1 + weight`, as `rms_norm` does?
   <details><summary>Answer</summary>

   A stored weight of 1 would count as 2. The shapes are right and there is no error message, but every output of the layer is scaled wrongly.
   </details>

4. The memory's error grows with the text, but the output's error hardly does. How can that be?
   <details><summary>Answer</summary>

   The drift is in the heads that forget very slowly. The output combines all 48 heads, and most of them forget quickly. The matrix products around the table add their own rounding errors, which start again with every token. At 1,074 tokens the drift is still too small to stand out.
   </details>

5. Why does the memory's error grow in DeltaNet, but not in the KV cache?
   <details><summary>Answer</summary>

   A key is rounded once when it is stored, and then only read. DeltaNet's table is multiplied by a rounded decay for every token, so the errors of all tokens combine.
   </details>

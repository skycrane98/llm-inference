# Step 09: Simple norm, matrix-vector and MLP kernels

**Task:** 09 · **PR:** [#14](https://github.com/skycrane98/llm-inference/pull/14) · **Previous step:** [07, reference outputs](07-start-speed.md)

## In short

The first real kernels exist. Four of them together calculate the second half of a layer, the MLP block, on the INT4 weights of the 27B. The results agree with the PyTorch model to about 5 digits. The kernels are simple and slow on purpose: they are the starting point that later steps improve. The 27B's weights can now also be loaded onto the GPU in INT4.

## The problem

So far, only PyTorch can calculate with the 27B. The runtime from [step 08](08-cuda-runtime.md) can store the model and start kernels, but it had none to start.

Every layer of the model has two halves. The first one is attention or DeltaNet, and comes in the next steps. The second one is the same in all 64 layers:

```
normed = rms_norm(x)
change = down · (silu(gate · normed) * (up · normed))      "·" is a matrix product
x      = x + change
```

`gate`, `up` and `down` are the three matrices of the **MLP**. In the 27B each has 89 million weights, which take 50 MB in INT4. Together that is 9.6 GB of the 14.4 GB that every token reads, so most of the engine's time will go into this kind of product.

## The idea

### How a GPU works

A **kernel** is a function that thousands of **threads** run at the same time. Every thread has its own number, and uses it to decide which part of the work it does.

- Threads start in **blocks**. Ours have 256 threads. If the work does not divide evenly, the last block has threads without work, which must stop at once.
- Inside a block, 32 threads form a **warp**. A warp executes one instruction for all of its threads together. If some of them wait, the whole warp waits.
- The numbers are in the **GPU memory**, which is large and far away. Calculating is cheap. Fetching the numbers takes most of the time.

Memory arrives in pieces of at least 32 bytes. A warp is efficient if its 32 threads need numbers that lie next to each other. If each thread needs a number from another place, one instruction needs 32 pieces.

### Four kernels, one operation each

**`rms_norm`** gives a vector a typical size of 1. Example with (3, 4): the mean of the squares is (9 + 16) / 2 = 12.5, its root is 3.54, and the result is (0.85, 1.13). Then each number is multiplied by `1 + weight`.

**`int4_matvec`** multiplies a matrix by a vector. Each output belongs to one row: multiply the row by the input, number by number, and add everything up. The weights must be unpacked first. An example with 2 instead of 32 weights per scale:

| | Weight 1 | Weight 2 |
|---|---|---|
| Code | 10 | 5 |
| (code - 8) × scale, with scale 0.5 | 1.0 | -1.5 |
| Input | 2 | 4 |
| Product | 2 | -6 |

The output is 2 - 6 = **-4**.

**`silu_gate`** calculates `silu(gate) * up`, with `silu(g) = g / (1 + exp(-g))`. A gate of 2 gives 1.76, so `up` passes. A gate of -5 gives -0.03, which switches it off.

**`residual_add`** adds the change to the vector that came in.

### Who does what

| Kernel | One thread handles | Threads with work, for the 27B |
|---|---|---|
| `rms_norm` | one vector | 1 |
| `int4_matvec` | one row of the matrix | 17,408 for `gate` and `up`, 5,120 for `down` |
| `silu_gate` | one number | 17,408 |
| `residual_add` | one number | 5,120 |

This is the most direct way to write them. It is not a fast one, as the measurement below shows.

### Which precision

Everything between the steps is FP32, as decided in [step 06](06-int4-weights.md#which-precision-between-the-steps). The norm weights are stored in BF16. The original model has them in BF16 too, so nothing is lost.

## Code walkthrough

**1. [`elementwise.cu`](../../cpp/kernels/linear/elementwise.cu): the easy ones.** `blockIdx.x * blockDim.x + threadIdx.x` is the thread's number in the whole launch. `if (i < n)` stops the threads without work.

**2. [`rms_norm.cu`](../../cpp/kernels/linear/rms_norm.cu).** `x` has the shape [vectors, size], although there is only one vector here. The next steps need the same norm for many attention heads at once. `from_bf16` shows what BF16 is: the upper 16 bits of an FP32 number.

**3. [`int4_matvec.cu`](../../cpp/kernels/linear/int4_matvec.cu): the important one.** The outer loop goes over the groups of a row and reads one scale for each. The inner loop reads one byte with two weights, unpacks both, and adds two products to the sum. `pair & 15` is the low half of the byte, `pair >> 4` the high half.

**4. [`linear.h`](../../cpp/kernels/linear/linear.h) and [`register.cu`](../../cpp/kernels/linear/register.cu).** Every launch first checks the shapes. A kernel with an array of the wrong size would read foreign memory and return wrong numbers without an error. The variant of all four kernels is called `simple`. Faster ones will get other names, so that both stay available for comparisons.

**5. [`runtime.py`](../../python/llm_inference/runtime.py): loading.** `load_int4` replaces `load_bf16`, which nothing used any more. The embedding table now stays in INT4, as in the files. It takes 682 instead of 2,425 MiB of CPU memory.

**6. [`test_linear.py`](../../tests/kernels/test_linear.py): the tests.** First each kernel alone, with random numbers and sizes around 256, where counting mistakes show. `test_int4_matvec_reads_every_weight` uses inputs with a single 1, so the output is one column of the matrix, and every weight is checked for exact equality. Then the whole block with real weights, for five layers.

## Are the results right?

The reference is our PyTorch code on the CPU. The error is `length(ours - reference) / length(reference)`, as in the earlier steps. The limit is the one from [step 06](06-int4-weights.md#how-the-limits-were-chosen), 0.00005.

| Worst of the layers 1, 4, 21, 42 and 63 | Error |
|---|---|
| Norm | 0.0000010 |
| MLP, after four more kernels | 0.0000037 |
| Whole block | 0.0000014 |
| Final scores, from the saved output of the last layer | 0.0000019 |

The errors are not 0, because the kernel adds up a row from left to right, and PyTorch in another order. FP32 rounds after every addition, so the last digits differ.

### Do the tests find mistakes?

We put 14 mistakes into the kernels on purpose, and the tests with random numbers found all of them:

| Kernel | Mistakes |
|---|---|
| `rms_norm` | without "1 +"; without epsilon; every vector uses the first one; last number missing in the sum |
| `int4_matvec` | the two weights of a byte exchanged; last group of a row left out; codes centred on 7; scales rounded to BF16 |
| `silu_gate` | sigmoid instead of SiLU; gate and up exchanged; no SiLU; one element too many |
| `residual_add` | last element left out; subtracting |

## How fast are they?

These are trial numbers from the test of the 27B. An official speed measurement comes with the complete engine.

| Kernel | Time | Weights read | Speed | Share of the measured bandwidth (869.8 GB/s) |
|---|---|---|---|---|
| `rms_norm` | 210 to 233 µs | | | |
| `int4_matvec`, `gate` or `up` | 279 µs | 50.1 MB | 180 GB/s | 21% |
| `int4_matvec`, `down` | 920 µs | 50.1 MB | 54 GB/s | 6% |
| `int4_matvec`, output layer | 3,415 µs | 715 MB | 209 GB/s | 24% |
| `silu_gate` | 4 to 6 µs | | | |
| `residual_add` | 11 to 37 µs | | | |

Two things stand out:

- **`down` is 3.3 times slower than `up`, although both have the same number of weights.** `up` has 17,408 rows of 5,120 numbers, and `down` has 5,120 rows of 17,408. With one thread per row, `down` has 3.4 times fewer threads, and each has to walk 3.4 times as far.
- **The norm takes almost as long as a product with 89 million weights.** It has only 5,120 numbers, but a single thread handles them one after the other.

One block takes about 1.7 ms, so the 64 blocks of a token would take about 110 ms. This is calculated, not measured. The other half of each layer comes on top.

## Run it yourself

You need the converted 27B from [step 06](06-int4-weights.md#run-it-yourself) and the saved outputs from [step 07](07-start-speed.md#run-it-yourself).

### 1. Build

```powershell
uv run python tools/build.py
```

Expected: `Build finished`, in less than a minute.

### 2. Test the kernels

Close other programs that use the GPU.

```powershell
uv run python tools/gpu_lock.py acquire --task 09
```

```powershell
uv run pytest tests/kernels -s
```

Expected: `57 passed`, in about 5 seconds. For five layers of the 27B it prints the time of every kernel and three errors, such as `MLP    error 0.0000030, limit 5e-05`.

### 3. Load the 27B

This loads all weights onto the GPU, copies them back and compares every bit. It takes about 30 seconds:

```powershell
uv run pytest tests/runtime
```

Expected: `28 passed`.

### 4. Run all tests

```powershell
uv run pytest
```

Expected: `267 passed`, in about 2 to 3 minutes.

```powershell
uv run python tools/gpu_lock.py release --task 09
```

| If you see | Do this |
|---|---|
| `no kernel rms_norm/simple` | The build is older than this step: do part 1 |
| `skipped` | The converted 27B or the saved outputs are missing. The message names the file |
| `do not fit into the GPU memory` | Close other programs that use the GPU |

## Record your results

| Measurement | Agent's trial | Official |
|---|---|---|
| Kernel tests | 57 passed | 57 passed |
| All tests | 267 passed | 267 passed |
| MLP, largest error of the five layers | 0.0000037 | 0.0000037 |
| Scores, error | 0.0000019 | 0.0000019 |
| `int4_matvec`, `up` of layer 1 | 279 µs | 279 µs |
| `int4_matvec`, `down` of layer 1 | 918 µs | 918 µs |

The numbers come from parts 2 and 4. In the output of each layer, the three lines `int4_matvec` are `gate`, `up` and `down`. Official results recorded on 2026-12-25, on an RTX 5090 Laptop GPU. This step has no file for `results/`.

## What we learned

- **The simplest kernel is exact enough.** Adding 17,408 products one after the other in FP32 could have been a problem. The error stays 13 times below the limit.
- **The shape of a matrix matters, and not only its size.** One thread per row wastes most of the GPU when there are few rows.
- **Small operations can be slow too.** The norm is almost no work, but one thread cannot use a GPU.
- **A relative comparison fails near 0.** `A_log`, a DeltaNet weight, went through a logarithm in the converter. Its values differ from BF16 by at most 0.00000006, but for a value near 0 that is a large share. The model uses `exp(A_log)`, where only the absolute difference counts, so the test compares that.

## Check your understanding

1. The input has 1,000 numbers and a block has 256 threads. How many threads start, and what do the others do?
   <details><summary>Answer</summary>

   4 blocks, so 1,024 threads. The last 24 have a number of 1,000 or more and stop at `if (i < n)`. Without that line they would write past the end of the array.
   </details>

2. Why is `down` slower than `up`, although both have 89 million weights?
   <details><summary>Answer</summary>

   Each row has one thread. `down` has 5,120 long rows, `up` has 17,408 short ones. Fewer threads work at the same time, and each has more to do.
   </details>

3. How does the kernel get a weight from a byte?
   <details><summary>Answer</summary>

   A byte holds two codes from 0 to 15. `pair & 15` is the first and `pair >> 4` the second. Subtracting 8 gives a number from -8 to 7, and the scale of the group turns it into the weight.
   </details>

4. In `int4_matvec`, the 32 threads of a warp read codes at the same moment. Where do these bytes lie, and why is that bad?
   <details><summary>Answer</summary>

   Each thread reads from its own row, and the rows of `up` are 2,560 bytes apart. The GPU has to fetch 32 separate pieces of memory for 32 bytes. Neighbouring bytes would need only one.
   </details>

5. Why do the kernels not give exactly the same bits as PyTorch?
   <details><summary>Answer</summary>

   FP32 rounds after every addition, so the order of the additions changes the last digits. Our kernel adds from left to right, PyTorch does not. `residual_add` has only one addition per output, and there the bits are the same.
   </details>

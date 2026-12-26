# Step 08: CUDA runtime

**Task:** 08 · **PR:** [#7](https://github.com/skycrane98/llm-inference/pull/7) · **Previous step:** [02, benchmark harness](02-bench-harness.md)

## In short

This step builds the C++ foundation of the CUDA engine. It plans the GPU memory before using it, copies the weights to the GPU, and gives all kernels one common way to be called, timed and tested. It contains no real kernels yet: the next steps add them.

## The problem

The PyTorch model from [step 05](05-reference-deltanet.md) is correct, but PyTorch decides where the data lives and when each calculation starts. To make the engine fast, we need to control both ourselves. Three things can go wrong on the way, and all three are silent:

- **The GPU memory runs out.** On Windows this gives no error. The engine only becomes very slow, as measured [below](#what-happens-when-the-gpu-is-full).
- **A kernel writes outside of its array.** The GPU allows this. It destroys other data, and the wrong result shows up somewhere else.
- **A weight is missing or in the wrong place.** The model still writes text, but bad text.

## The idea

### Plan first, then allocate

A program normally asks for memory when it needs it. Our engine knows everything in advance, because all sizes follow from the model's `config.json` and the longest text we want to allow, the **context**. So it first makes a list, and compares the total with the free memory. For Qwen3.8-27B with INT4 matrices and 32,768 tokens:

| Part | Calculation | Size |
|---|---|---|
| Weights | all tensors except the embedding table | 13,749.7 MiB |
| KV cache | 16 layers × 2 (keys and values) × 4 heads × 256 numbers × 2 bytes = 64 KiB per token | 2,048 MiB |
| DeltaNet memory | 48 layers × 48 heads × 128 × 128 numbers × 4 bytes | 144 MiB |
| Convolution inputs | 48 layers × 3 tokens × 10,240 numbers × 4 bytes | 5.6 MiB |
| Scratch | results that live only while one token is calculated | 64 MiB |
| **Total** | | **16,011.4 MiB** |

Only the KV cache grows with the context. That gives the longest possible context: take the free memory, subtract everything else, and divide by 64 KiB.

The **embedding table** (682 MiB) stays in CPU memory. It turns a token number into a vector, so each token needs one row of it, which is 3 KB.

Later steps still have to decide whether some matrices need more than INT4. The weights would then be larger.

### One call for all kernels

Kernels need very different inputs. A norm takes a vector and its weights, attention takes the whole KV cache. We still start all of them in the same way, with three things: a list of arrays, a list of numbers, and the **stream**. A stream is a queue of GPU work. The CPU puts kernels into it and continues at once, and the GPU runs them in order.

Each kernel also declares what it expects: the name, type and direction (read, write, or both) of every array. This entry goes into the **registry**, a list of all kernels. It has two uses:

- One test function works for every kernel, and new kernels need no new Python code.
- A kernel can have several **variants**, such as `simple` and later a faster one. Old variants stay, so every step can be measured again.

### Guard zones

How can a test notice that a kernel writes too far? It puts 256 bytes with a known value before and after each array:

```
| A5 A5 A5 ... | the array | A5 A5 A5 ... |
```

If any of these bytes has changed after the run, the kernel wrote outside of its array.

## Code walkthrough

**1. [`gpu.h`](../../cpp/runtime/gpu.h): the basics.** `check` turns CUDA's error codes into exceptions. `GpuBuffer` owns one piece of GPU memory and frees it when it is destroyed, also when an error interrupts the program.

**2. [`kernel.h`](../../cpp/runtime/kernel.h): what a kernel is.** `Tensor` is an address with a type and a shape. `Kernel` is a registry entry. `KernelRegistry::add` refuses a second kernel with the same name and variant, and a variant whose parameters differ from the others.

[`kernel.cpp`](../../cpp/runtime/kernel.cpp) builds the registry by calling one function per area, such as `register_linear`. Each area has its own `register.cu`, for example [this one](../../cpp/kernels/linear/register.cu), so work on different areas never changes the same file. Kernels could also register themselves with a macro. That needs no central list, but the linker may silently drop such files.

**3. [`test_kernels.cu`](../../cpp/runtime/test_kernels.cu): an example.** It shows the three parts of every kernel: the GPU code, the function that starts it, and the registry entry. Two of its variants are wrong on purpose. The tests check that their mistakes are found.

**4. [`launch.cpp`](../../cpp/runtime/launch.cpp): starting and timing.** All kernels start in `launch`, so an error always names the kernel. `KernelTimer` uses **events**, which are markers in the stream. The GPU notes the time when it reaches one. A clock on the CPU would only measure how long it takes to put the kernel into the queue.

**5. [`run_kernel.cpp`](../../cpp/runtime/run_kernel.cpp): one kernel, for tests.** It copies the arrays to the GPU with guard zones, runs the kernel, checks the guard zones and copies the results back.

**6. [`memory_plan.cpp`](../../cpp/runtime/memory_plan.cpp): the plan.** This is only arithmetic and never touches the GPU. Every array starts at a multiple of 256 bytes. `require_fit` fails with the whole table and the longest context that would work.

**7. [`model_memory.cpp`](../../cpp/runtime/model_memory.cpp): the real memory.** The constructor checks the plan and then allocates five large pieces: weights, KV cache, DeltaNet memory, convolution inputs and scratch. Nothing is allocated later. `missing_weights` lists weights that were never uploaded. `reset_state` clears the DeltaNet part, but not the KV cache: old entries there are never read.

**8. [`runtime.py`](../../python/llm_inference/runtime.py): the connection to the model files.** `weight_specs` decides the format and place of each weight. `load_int4`, added in [step 09](09-kernels-mlp.md), loads a complete model. NumPy does not know BF16, so the bits travel as `uint16`.

**9. [`kernel_testing.py`](../../tests/kernel_testing.py): the test helper.** `check_kernel` runs a kernel and a reference function on the same data, and compares them with the relative error from [step 04](04-reference-attention.md#how-the-error-is-calculated). Arrays that the kernel should write are first filled with NaN ("not a number"), so a forgotten element cannot be right by accident. The reference runs on the CPU, because [step 05](05-reference-deltanet.md#why-the-gpu-differs-more) showed that PyTorch on the GPU is sometimes less exact.

## How the choices were made

### What happens when the GPU is full

[`measure_full_gpu.py`](../../tests/runtime/measure_full_gpu.py) allocates 128 MiB at a time, until more is in use than the GPU has. It measures how fast the GPU reads each new piece. The program could use 23,095 MiB at the start:

| Allocated | Free memory reported by CUDA | Speed of the new piece |
|---|---|---|
| 22,784 MiB | 309 MiB | 759 GB/s |
| 23,040 MiB | 53 MiB | 761 GB/s |
| 23,168 MiB | 0 | 744 GB/s |
| 23,680 MiB | 0 | 743 GB/s |
| 23,808 MiB | 0 | **53 GB/s** |
| 23,936 MiB | 0 | **27 GB/s** |

No allocation failed. Windows moved the last pieces to CPU memory, which the GPU reads about 30 times slower. An engine without its own check would load, and then be slow for no visible reason.

The table also answers a second question: should the plan keep some memory free as a safety margin? Our first version kept 512 MiB. The measurement shows that the driver already has a margin. Memory was still fast 585 MiB after the reported free memory ran out, in all three runs. So we removed ours.

### The other choices

| Choice | Reason |
|---|---|
| Scratch of 64 MiB | One token needs little: the scores take 1 MB, and all other vectors at most 35 KB each. The rest is for handling several prompt tokens at once, and is only 0.3% of the GPU memory. A later step can change it. |
| Embedding table in CPU memory | It saves 682 MiB on the GPU, enough for 10,900 more tokens of context. If the model also uses this table as its output layer, it goes to the GPU. |
| Weights read back only after all uploads | A test that reads each weight directly after its upload would not notice that the next one overwrites it. |

### Do the tests find mistakes?

We put mistakes into the C++ code on purpose and ran the tests:

| Mistake | Found by |
|---|---|
| GPU weights overlap by 256 bytes | the read-back tests |
| INT4 scales stored on top of the codes | the INT4 read-back test |
| GPU memory is never freed | the leak test |
| All layers share one state | the state test |
| Convolution inputs are not cleared | the state test |
| Memory check allows one token too many | the context test |
| Kernel variant registered twice | the registry |
| Variant with different parameters | the registry |

## Run it yourself

You need the finished setup from [step 01](01-scaffold.md), and the settings of the 27B from [step 04](04-reference-attention.md#run-it-yourself). Its weights are not needed.

### 1. Build and test

```powershell
uv run python tools/build.py
```

```powershell
uv run python tools/gpu_lock.py acquire --task 08
```

```powershell
uv run pytest tests/runtime
```

Expected: all pass, in about 30 seconds.

### 2. Read the memory budget

```powershell
uv run python -m llm_inference.runtime Qwen3.8-27B --format int4 --context 32768
```

Expected, with your own free memory:

```
GPU memory for 32768 tokens of context
  Weights                13749.7 MiB
  KV cache                2048.0 MiB
  DeltaNet memory          144.0 MiB
  Convolution inputs         5.6 MiB
  Scratch                   64.0 MiB
  Total                  16011.4 MiB
  Free now               23151.0 MiB
Longest context that the memory allows: 147002 tokens
CPU memory
  Embedding table          682.0 MiB
This fits.
```

The convolution inputs take 4 bytes per number since [step 11](11-kernels-deltanet.md). The results recorded below are from before that, with 2 bytes and a longest context of 147,047 tokens.

Try `--context 200000`, and then `--format bf16`. Neither fits.

### 3. Fill the GPU (optional)

For a few seconds this uses all GPU memory. Close programs with unsaved work first.

```powershell
uv run python tests/runtime/measure_full_gpu.py
```

Expected: a table like the one above. The speed drops sharply near the end.

### 4. Release the GPU

```powershell
uv run python tools/gpu_lock.py release --task 08
```

| If you see | Do this |
|---|---|
| `has no attribute 'WeightFormat'` | The build is older than this step: run `tools/build.py` again |
| `test_loading_and_unloading_does_not_leak` fails | It compares the free memory of the whole GPU. Close other GPU programs and run it again |
| `do not fit into the GPU memory` | Choose a shorter context, or close other GPU programs |

## Record your results

| Measurement | Agent's trial | Official |
|---|---|---|
| Runtime tests | 28 passed | all passed |
| All tests | 212 passed | all passed |
| Free GPU memory | 23,151 MiB | 23,151 MiB |
| Longest context, 27B at INT4 | 147,047 tokens | 147,047 tokens |

The numbers come from parts 1 and 2. Tests were added and removed later, so part 1 can show another number. Official results recorded on 2026-12-25, on an RTX 5090 Laptop GPU. This step has no speed result, so there is no file for `results/`.

## What we learned

- **A full GPU does not fail on Windows, it gets slow.** The only protection is to calculate first.
- **Measure before adding a safety margin.** Ours would have cost 8,192 tokens of context for nothing.
- **The memory allows a long context, but speed is another question.** Every token reads the whole used part of the KV cache, so a full cache of about 147,000 tokens means about 9.6 GB more to read per token, on top of 14.4 GB of weights.
- **Tests that pass separately can fail together.** The first version of one test assumed that the GPU was almost empty. In a run of all tests, PyTorch still kept 13,556 MiB reserved from earlier tests, although it no longer used them, and the test failed. The memory check itself was right: the 27B did not fit at that moment. The test now uses a fixed memory size.
- **INT4 is still tested with random data.** The upload and the layout work, but real INT4 weights come with a later step.

## Check your understanding

1. Why does the engine calculate all sizes before it allocates anything?
   <details><summary>Answer</summary>

   On Windows, allocating too much GPU memory does not fail. The data goes to CPU memory, which the GPU reads about 30 times slower. Calculating first gives a clear error with the sizes, before any time is spent on loading.
   </details>

2. Which part of the memory grows with the context, and by how much per token in the 27B?
   <details><summary>Answer</summary>

   Only the KV cache: 16 attention layers × 2 arrays × 4 heads × 256 numbers × 2 bytes = 64 KiB. The DeltaNet layers keep a memory of fixed size.
   </details>

3. A kernel writes one element past its array, and all its results are correct. How does the test notice?
   <details><summary>Answer</summary>

   There are 256 bytes with a known value before and after each array. The test checks that they are unchanged. The GPU itself reports nothing, because the address belongs to the same program.
   </details>

4. Why are output arrays filled with NaN before a test, and not with zeros?
   <details><summary>Answer</summary>

   A forgotten element keeps its old value. A zero can be the right result, or so close to it that the error stays below the limit. NaN is never right, and the test rejects it.
   </details>

5. Why is a kernel's time measured with events and not with a clock on the CPU?
   <details><summary>Answer</summary>

   Starting a kernel only puts it into a queue, and the CPU continues at once. Waiting after every kernel would give correct times, but it would change how the engine runs. Events are recorded by the GPU itself, so nothing has to wait.
   </details>

6. What is lost by calling all kernels in the same way, and what makes up for it?
   <details><summary>Answer</summary>

   The C++ compiler can no longer check that a kernel gets the right arrays. Instead, each kernel declares names, types and directions, and the test function compares them with what it passes. The engine itself only checks the number of arguments.
   </details>

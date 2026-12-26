# Step 17: Start all kernels with one call

**Task:** 17 · **PR:** [#25](https://github.com/skycrane98/llm-inference/pull/25) · **Previous step:** [15, part 2: the small kernels of attention](15-opt-fusion.md#part-2-the-small-kernels-of-attention)

## In short

The engine now records the kernels of all layers once, and starts them with a single call for every token. The gaps between the kernels shrink from 3 µs to 0.2 µs. The engine writes 41.4 tokens per second instead of 39.3, which is 82% of llama.cpp's speed.

## The problem

A token still needs 722 kernels. After each one, the GPU does nothing for about 3 µs, until the next one starts. That adds up to 2.0 ms of the 25.8 ms per token.

The CPU is not too slow: it needs less than 4 µs to start a kernel, and is far ahead of the GPU most of the time. The gap is there although the next kernel is already waiting in the queue.

## The idea

A CUDA Graph is a recording of many kernel launches, with all sizes and arguments. The driver can prepare all of it in advance. Then one call starts everything, and the GPU knows early what comes next.

The difficulty: a recording is fixed, but our tokens are not all the same. What changes from token to token?

| | Changes? |
|---|---|
| Weights, state, results between the kernels | No, always the same addresses |
| The embedding of the token | Only its numbers, not its address. It is copied before the graph starts |
| `attention_prepare` | Yes, the position of the token |
| `attention_chunks`, `attention_finish` | Yes, the number of tokens and chunks |

So only 3 kernels in each of the 16 attention layers change. CUDA can replace the arguments of single kernels in a prepared graph.

Its documentation says that such a change does not affect a launch that is already running. This gives us the best moment for it: while the GPU works on one token, the CPU prepares the graph for the next one.

## Code walkthrough

**1. [`kernel_graph.h`](../../cpp/runtime/kernel_graph.h), `KernelGraph`.** `record` switches the stream to recording, calls a function that launches kernels as usual, and switches back. None of these kernels runs. `mark_last` remembers the kernel that was recorded last, because its arguments will change.

**2. `update`** takes new arguments from a second recording. It contains only the kernels that change, in the same order. This way, no kernel needs to know anything about graphs. We only launch it again while recording.

**3. [`engine.cpp`](../../cpp/runtime/engine.cpp), `prepare_graph`.** When the model is loaded, it records all layers. For every token, it records the attention kernels with the new position, and updates the graph. `graph_position_` says which token the graph is ready for. After `reset` or `restore`, the position does not fit, and the graph is updated again before it starts.

**4. `add`** copies the embedding and starts the graph. The norm at the end and the output layer are started separately, because prompt tokens do not need them. Then it prepares the graph for the next token, and only after that it starts copying the scores.

## Run it yourself

You need the converted 27B from [step 06](06-int4-weights.md#run-it-yourself) and the saved outputs from [step 07](07-start-speed.md#run-it-yourself).

### 1. Build and test

```powershell
uv run python tools/build.py
```

```powershell
uv run python tools/gpu_lock.py acquire --task 17
```

```powershell
uv run pytest tests/runtime/test_engine.py -s
```

Expected: `38 passed` (more after later steps) in less than half a minute. One of the tests writes about 2,000 tokens with and without the graph, and compares them.

### 2. Measure

```powershell
uv run python tests/runtime/measure_timeline.py --variant graph
```

```powershell
uv run python -m llm_inference.bench engine --task 17 --power-mode "Turbo" --backend cuda --variant graph --model Qwen3.8-27B-INT4
```

Expected: the times of all kernels after half a minute, and the speeds after about a minute. Use `--variant fused-attention` for the version without the graph.

```powershell
uv run python tools/gpu_lock.py release --task 17
```

| If you see | Do this |
|---|---|
| `incompatible function arguments` | The build is older than this step: do part 1 |
| `use_graph needs fuse_attention` | You made your own version in `cuda.py`. The graph only works with the fused attention kernels |

## Results

### Per token, in the profile

| | Without the graph | With the graph |
|---|---|---|
| Kernels | 722 | 722 |
| Gap between two kernels, median | 3.01 µs | 0.22 µs |
| All gaps between kernels | 2.0 ms | 0.3 ms |
| Gap between two tokens | 0.35 ms | 0.40 ms |
| Total | 25.8 ms | 24.5 ms |

### The whole engine

128 prompt tokens and 256 generated ones, median of five runs. The file is [`results/17-cuda-Qwen3.8-27B-INT4-int4-128-20261226-131743.json`](../../results/17-cuda-Qwen3.8-27B-INT4-int4-128-20261226-131743.json):

| Measurement | Without the graph | With the graph | llama.cpp |
|---|---|---|---|
| **Generated tokens per second** | 39.32 | **41.38** (41.35 to 41.52) | 50.51 |
| Prompt tokens per second | 41.4 | 43.7 | 1,459 |
| Joules per generated token, with the prompt | 6.4 | 6.1 | 3.5 |
| Use of the measured bandwidth | 67% | 70% | 86% |
| Average GPU clock | 2,202 MHz | 2,107 MHz | 1,922 MHz |

### Correctness

| Check | Result |
|---|---|
| Final scores of the 27B, error | 0.0000163, limit 0.005 |
| Generated tokens of the 27B | All 32 are the same as the saved ones |
| About 2,000 tokens of the small model, with and without the graph | The same tokens, and the last scores are the same bit for bit |
| Memory during the same long reply | No growth over 1 MB in the process, or 4 MB on the GPU |
| Memory while the 27B generates 1,200 tokens | No growth on the GPU or in the process. This was checked once, without a file |

We did not measure 4,096 and 32,768 prompt tokens yet. At 44 prompt tokens per second, a single prompt of 32,768 tokens would take over 12 minutes. This comes after our engine can process many prompt tokens at once.

## What we learned

- **A gap is not always the CPU's fault.** The CPU was fast enough all the time. Only knowing the next kernels in advance made the gaps short.
- **Do slow work while someone else is busy.** Recording and updating 48 kernels takes time on the CPU. But the GPU works on the current token then, so nobody waits for it. In our first version, this did not work: the CPU copied the scores first, and it waits there until the GPU has finished. The gap between two tokens was 0.85 ms then, and the speed 41.22 tokens per second ([file](../../results/17-cuda-Qwen3.8-27B-INT4-int4-128-20261226-131056.json)). Only the order of two calls had to change.
- **What is left?** The matrices take 21.5 of the 24.5 ms. In our profile of llama.cpp, of which we kept no file, they took about 18.3 ms. Our other kernels need 2.3 ms.

## Check your understanding

1. Why do we not record a new graph for every token?
   <details><summary>Answer</summary>

   Then the CPU would launch all 722 kernels again, and the driver would prepare all of them again. At almost 4 µs for each launch, that alone is almost 3 ms. Only 48 kernels really change.
   </details>

2. Why does the address of the KV cache not have to change, although it grows with every token?
   <details><summary>Answer</summary>

   Its memory is reserved for the longest context from the start. The kernels get the position and the number of tokens, and calculate the place from them.
   </details>

3. What would go wrong without `graph_position_`?
   <details><summary>Answer</summary>

   After `reset`, the graph would still be ready for the token after the last one. The new first token would be written to the wrong place in the cache, with the wrong rotation, and the attention would read old tokens.
   </details>

4. The clock was lower than before, but the engine is faster. Why is that possible?
   <details><summary>Answer</summary>

   The gaps are shorter. In a gap, the GPU does nothing, at any clock. The speed of reading the weights also depends on the memory's clock, and that did not change.
   </details>

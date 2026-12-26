# Step 13: Choose the next token on the GPU

**Task:** 13 · **PR:** [#26](https://github.com/skycrane98/llm-inference/pull/26) · **Previous step:** [17, Start all kernels with one call](17-opt-cuda-graphs.md)

This step was done after step 17, although its number is lower.

## In short

The engine used to copy 248,320 scores to the CPU for every token, and the CPU chose the next token. Now the GPU chooses it, and only its number is copied. When always taking the most likely token, that is hardly faster: 41.5 instead of 41.4 tokens per second. But with the rules that chats use, it saves up to 30 ms per token: a token now takes 24 ms with every rule that we measured, instead of up to 54 ms.

## The problem

All our benchmarks take the token with the highest score. This is easy to compare, but in a chat it gives dull and repetitive text. Usually, the next token is drawn at random, with three settings:

| Setting | Meaning |
|---|---|
| `temperature` | How strongly the likely tokens are preferred. 0 means: always the most likely one |
| `top_k` | Only the k best tokens can be drawn |
| `top_p` | Only the most likely tokens can be drawn, as many as needed to reach the share p together |

We measured the time per token with these settings for the first time, and found that our "fast" engine was not fast at all:

| Rule | Time per token |
|---|---|
| The most likely token | 23.9 ms |
| `temperature` 0.7 | 37.3 ms |
| `temperature` 0.7, `top_k` 20, `top_p` 0.95 | 38.0 ms |
| `temperature` 0.7, `top_p` 0.95 | 54.4 ms |

For `top_p`, the CPU sorts all 248,320 tokens, and the GPU waits.

## The idea

### Finding the last token that is kept, without sorting

We do not need the order of all tokens. We only need the score of the last token that is kept. Then every thread can decide on its own whether its token is better.

A score is an FP32 number. Its bits can be changed a little so that a larger score is also a larger whole number of 32 bits. We look for this number one byte at a time, starting with the highest byte:

1. Count how many tokens there are for each of the 256 values of the byte.
2. Walk down from the largest value, until there are k tokens. This is the first byte.
3. Do the same with the second byte, but only for tokens with the right first byte, and so on.

After four rounds, the whole number is known. For `top_p`, the same kernels add up the shares of the tokens instead of counting them.

### Why the shares are whole numbers

Thousands of threads add up shares at the same time, in an order that changes from run to run. With FP32, `(a + b) + c` and `a + (b + c)` can differ in the last digit. Then the same seed could sometimes give another text.

So a share is a whole number here, and 2⁴⁵ stands for the share of the best token. The sum of whole numbers is always the same, in any order.

### Drawing the token

All shares that are left are laid side by side on a line. The random number from 0 to 1 is a point on that line. To find the token there, we first find the right block of 512 tokens from the sums of all blocks, and then the token inside it.

## Code walkthrough

**1. [`sampling.cu`](../../cpp/kernels/sampling/sampling.cu)** contains the kernels. `find_best` finds the highest score. This is enough at temperature 0. `count_byte` and `choose_byte` are the two halves of a round. `shares` turns scores into shares. `sum_blocks` and `choose_token` draw the token.

**2. [`engine.cpp`](../../cpp/runtime/engine.cpp), `decode`.** The kernels that choose the next token now start directly after the output layer. So one wait per token is still enough. We cannot avoid this one: the CPU needs the token to look up its row in the embedding table, which is in CPU memory.

**3. `scores()`** copies the scores only if somebody asks for them.

## Run it yourself

You need the converted 27B from [step 06](06-int4-weights.md#run-it-yourself) and the saved outputs from [step 07](07-start-speed.md#run-it-yourself).

### 1. Build and test

```powershell
uv run python tools/build.py
```

```powershell
uv run python tools/gpu_lock.py acquire --task 13
```

```powershell
uv run pytest tests/runtime/test_engine.py -s
```

Expected: `78 passed` (more after later steps) in less than half a minute.

### 2. Measure

```powershell
uv run python tests/runtime/measure_sampling.py --variant graph
```

```powershell
uv run python tests/runtime/measure_sampling.py --variant gpu-sampling
```

Expected: the times of both versions for four rules, after about a minute each. `graph` chooses on the CPU.

```powershell
uv run python tests/runtime/measure_timeline.py --variant gpu-sampling
```

Expected: the times of all kernels after half a minute.

```powershell
uv run python -m llm_inference.bench engine --task 13 --power-mode "Turbo" --backend cuda --variant gpu-sampling --model Qwen3.8-27B-INT4
```

```powershell
uv run python tools/gpu_lock.py release --task 13
```

| If you see | Do this |
|---|---|
| `incompatible function arguments` | The build is older than this step: do part 1 |

## Results

### Time per token with different rules

Median of five runs with 60 tokens each, after a prompt of 128 tokens and one run to warm up. These numbers come from `measure_sampling.py`, which prints them but does not write a file:

| Rule | On the CPU | On the GPU |
|---|---|---|
| The most likely token | 23.9 ms (23.9 to 23.9) | 23.9 ms (23.9 to 23.9) |
| `temperature` 0.7 | 37.3 ms (30.8 to 37.3) | 23.9 ms (23.9 to 24.0) |
| `temperature` 0.7, `top_k` 20, `top_p` 0.95 | 38.0 ms (38.0 to 38.1) | 24.1 ms (24.1 to 24.1) |
| `temperature` 0.7, `top_p` 0.95 | **54.4 ms** (54.3 to 54.4) | **24.0 ms** (24.0 to 24.1) |

### The benchmark

It always takes the most likely token. 128 prompt tokens and 256 generated ones, median of five runs. The file is [`results/13-cuda-Qwen3.8-27B-INT4-int4-128-20261226-132531.json`](../../results/13-cuda-Qwen3.8-27B-INT4-int4-128-20261226-132531.json):

| Measurement | On the CPU | On the GPU | llama.cpp |
|---|---|---|---|
| Generated tokens per second | 41.38 | 41.54 (41.48 to 41.59) | 50.51 |
| Gap between two tokens, in the profile | 0.38 ms | 0.17 ms | |

With this simple rule, the CPU only has to copy and compare the scores. So there is little to gain: 0.2 ms of the gap, and 0.1 ms per token in the benchmark. We kept no file of the profile.

### Correctness

| Check | Result |
|---|---|
| Seven rules, 1,000 scores, 500 random numbers each | The same tokens as PyTorch |
| Six rules, up to 248,320 scores, also with many equal ones | The same tokens as our CPU version |
| Final scores of the 27B, error | 0.0000163, limit 0.005 |
| Generated tokens of the 27B | All 32 are the same as the saved ones |

The versions do not only choose equally often, they choose the same token for the same random number, in all cases that we tested. This is a stronger check than statistics. Very rarely, the choice could still differ: the shares are rounded to whole numbers, so the borders between the tokens on the line move a tiny bit.

## What we learned

- **Measure what people will use.** Our benchmark with the simplest rule did not show that a chat could run at less than half the speed.
- **Sorting is often more than we need.** The question was "what is the score of the k-th token?". To answer it, four rounds of counting are enough.
- **Whole numbers make parallel sums repeatable.** The result does not depend on which thread comes first.
- **The order of measuring can change the result.** At first, we measured the four rules in turns. On the CPU, the simplest rule then took 28.7 instead of 23.9 ms, because it always came after the slowest one. We do not know why the engine stays slow for a while. Now each rule is measured on its own, after a run to warm up.

## Check your understanding

1. Why does the search start with the highest byte, not with the lowest?
   <details><summary>Answer</summary>

   The highest byte decides first which of two numbers is larger, like the first digit of numbers with the same length. With the lowest byte, a count would say nothing about the order.
   </details>

2. Why are 2⁴⁵ and 248,320 tokens safe in a whole number of 64 bits?
   <details><summary>Answer</summary>

   No share is larger than 2⁴⁵, and 248,320 is less than 2¹⁸. So the sum is below 2⁶³, and 64 bits can hold numbers up to 2⁶⁴ - 1.
   </details>

3. Why does the GPU still wait for the CPU once per token?
   <details><summary>Answer</summary>

   The input of the next token is a row of the embedding table. It is in CPU memory, to save space on the GPU. The CPU must know the token before it can copy the row.
   </details>

4. A user sets `top_k` to 1 and `temperature` to 1. What happens?
   <details><summary>Answer</summary>

   Only the best token is kept, so it is always chosen. If two tokens share the highest score exactly, both are kept, and one of them is drawn.
   </details>

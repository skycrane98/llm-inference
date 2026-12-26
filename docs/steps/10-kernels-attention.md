# Step 10: Simple attention and KV cache kernels

**Task:** 10 · **PR:** [#15](https://github.com/skycrane98/llm-inference/pull/15) · **Previous step:** [09, norm, matrix-vector and MLP kernels](09-kernels-mlp.md)

## In short

Seven new kernels calculate attention for one token at a time, together with the matrix products and norms from [step 09](09-kernels-mlp.md). We gave a real layer of the 27B 300 tokens, one after the other. Its memory and its outputs agree with the PyTorch model. The kernels are simple and slow on purpose, and the measurements show which of them get slower as the text gets longer.

## The problem

The first half of every layer collects information from earlier tokens. In 16 of the 27B's 64 layers this is ordinary **attention**, and in the other 48 it is DeltaNet, which comes in the next step. Until now, only PyTorch could calculate either of them.

Attention is different from the MLP in one way: it needs a memory of the whole text so far, and this memory grows.

## The idea

[Step 04](04-reference-attention.md#the-idea) explains what attention does. Here is what happens to one new token in the 27B:

```
query, gate = split(q_proj · x)          24 heads with 256 numbers each
key         = k_proj · x                  4 heads with 256 numbers each
value       = v_proj · x                  4 heads with 256 numbers each

query, key  = rope(norm(query)), rope(norm(key))
cache[position] = key, value              remember this token

scores    = query · every key in the cache / 16
attention = softmax(scores)
mixed     = sum of attention * every value in the cache
change    = o_proj · (mixed * sigmoid(gate))
```

### An example with small numbers

One head with 4 numbers, and two tokens in the cache.

**Scores.** Multiply the query by each key, add up, and divide by the root of the head size, here 2:

| | Numbers | Sum of the products | Score |
|---|---|---|---|
| Query | (1, 2, 0, 1) | | |
| Key of token A | (2, 1, 0, 0) | 2 + 2 = 4 | 2 |
| Key of token B | (0, 0, 3, 2) | 2 | 1 |

**Softmax** turns the scores into shares that add up to 1. Subtract the largest score, take `exp`, and divide by the sum: `exp(0) = 1` and `exp(-1) = 0.37`, so the shares are 0.73 and 0.27.

**Mix.** If the first number of the values is 10 for A and 20 for B, the result is 0.73 × 10 + 0.27 × 20 = 12.7.

**Gate.** With a gate of 0, `sigmoid` gives 0.5, so half of it passes: 6.3.

### RoPE: where is a token?

The scores do not know in which order the tokens came. RoPE adds this by rotating pairs of numbers by `position × frequency`. Take the pair (1, 0) and a frequency of 1:

- at position 1 it becomes (0.54, 0.84)
- at position 2 it becomes (-0.42, 0.91)

The product of these two is 0.54 × -0.42 + 0.84 × 0.91 = 0.54. At the positions 101 and 102 it is 0.54 as well. Only the distance counts.

The 27B rotates the first 64 of the 256 numbers of a head, so there are 32 pairs with 32 frequencies. Number `d` is paired with number `d + 32`, and not with its neighbour.

### The KV cache, and why it costs more with every token

Keys and values of earlier tokens never change. So each token calculates its own once and stores them. Without the cache, every new token would have to calculate them again for the whole text.

The memory for the longest allowed text is reserved at the start. The layout is [heads, max context, 256], so a new token fills one row in each head:

```
head 0:  token 0 | token 1 | token 2 | free | free | ...
head 1:  token 0 | token 1 | token 2 | free | free | ...
```

Writing is cheap: 2,048 numbers per layer, however long the text is. Reading is not. A new token compares its query with **every** key, and mixes **every** value. All 16 layers together store 64 KiB per token:

| Tokens in the cache | Read for the next token |
|---|---|
| 300 | 20 MB |
| 4,096 | 0.27 GB |
| 32,768 | 2.1 GB |

The weights are 14.4 GB, no matter how long the text is. So a long text makes every token slower.

## Code walkthrough

**1. [`heads.cu`](../../cpp/kernels/attention/heads.cu): before and after the attention.** `split_query_gate` is needed because `q_proj` returns the query and the gate of each head side by side: q0 g0 q1 g1 and so on. Cutting the list down the middle would mix up the heads. `rope` gets the frequencies as an array and does not calculate them. They come from the same formula in PyTorch as in the reference. In a long text, the smallest difference would grow: at position 262,143, one rounding step in the second frequency turns the angle by 0.016.

**2. [`kv_cache.cu`](../../cpp/kernels/attention/kv_cache.cu): remembering.** `kv_append` rounds to FP16 and stores one row per head. It refuses a token that does not fit, before it writes anything. Without this check, the token would overwrite the first token of the next head, and the model would continue with a wrong memory.

**3. [`attention.cu`](../../cpp/kernels/attention/attention.cu): the attention itself.** There are three kernels, and each divides the work differently:

| Kernel | One thread handles | Threads with work |
|---|---|---|
| `attention_scores` | one head and one earlier token | 24 × tokens |
| `softmax` | one head | 24 |
| `attention_mix` | one number of the result | 6,144 |

`head / sharing` finds the key/value head: the query heads 0 to 5 read head 0, the heads 6 to 11 read head 1, and so on. Nothing is copied. The number of tokens comes from the shape of `scores`. The free part of the cache is never read.

`softmax` subtracts the largest score first. That does not change the result, but `exp` of a score above 88 would not fit into FP32.

**4. [`register.cu`](../../cpp/kernels/attention/register.cu)** lists the arrays of each kernel. `kv_append` is the first one that changes an array instead of filling a new one.

**5. [`model_memory.cpp`](../../cpp/runtime/model_memory.cpp): a correction.** The runtime from step 08 called the KV cache BF16. It is FP16 since [step 06](06-int4-weights.md#which-precision-between-the-steps). Both need 2 bytes per number, so no size changes.

**6. [`test_attention.py`](../../tests/kernels/test_attention.py): the tests.** First each kernel alone, with random numbers. The free part of the cache is filled with NaN ("not a number"), which spoils every result that touches it. Then `AttentionOnTheGpu` puts all kernels in order, and three real layers process their tokens one by one until the cache is full.

## Are the results right?

The reference is our PyTorch code on the CPU, with an FP16 cache too. The error is `length(ours - reference) / length(reference)`. The limits are those from [step 06](06-int4-weights.md#how-the-limits-were-chosen).

| Real layer | Tokens | Keys in the cache | Values in the cache | Output, all tokens | Output, worst token |
|---|---|---|---|---|---|
| 3 | 300 | 0.0000236 | 0.0000238 | 0.0000027 | 0.0000108 |
| 31 | 64 | 0.0000227 | 0.0000207 | 0.0000464 | 0.0000708 |
| 63 | 64 | 0.0000238 | 0.0000213 | 0.0000086 | 0.0000266 |
| **Limit** | | 0.00005 | 0.00005 | 0.0015 | 0.0015 |

The input of layer 3 is a real text that went through the layers 0 to 2 in PyTorch. The other two get the outputs saved in [step 07](07-start-speed.md).

**The cache is the least exact part.** Before it, our numbers differ from PyTorch's in the last digits of FP32. Sometimes such a pair lies on two sides of the border between two FP16 numbers. Then one is rounded up and the other down, and the tiny difference becomes a large one. This happens to 0.5% of the keys.

The three kernels that read the cache are much more exact. With 32,768 random tokens, their largest error is 0.0000031.

### Do the tests find mistakes?

We put 19 mistakes into the kernels on purpose. The tests with random numbers found all of them:

| Kernel | Mistakes |
|---|---|
| `split_query_gate` | heads overlap; query and gate exchanged |
| `rope` | other direction; frequencies in the wrong order; half of the pairs not rotated; position one too high |
| `kv_append` | heads and tokens exchanged; limit one too high; rounded towards zero |
| `attention_scores` | wrong shared head; not divided by the root; last number missing |
| `softmax` | largest score not subtracted; not divided by the sum |
| `attention_mix` | newest token missing; wrong shared head; free part of the cache forgotten |
| `output_gate` | SiLU instead of sigmoid; wrong sign |

## How fast are they?

These are trial numbers from the tests. An official speed measurement comes with the complete engine.

**One layer, 300 tokens** (layer 3, median of all tokens):

| Kernel | Time |
|---|---|
| `int4_matvec`: `q_proj`, `k_proj`, `v_proj`, `o_proj` | 289, 278, 280 and 338 µs |
| `rms_norm`, twice | 28 µs each |
| `attention_scores`, `softmax`, `attention_mix` | 33, 21 and 11 µs |
| `split_query_gate`, `rope` twice, `kv_append` twice, `output_gate` | 5 to 11 µs each |

Together this is about 1.35 ms, and the four matrix products take 88% of it.

`k_proj` has 12 times fewer weights than `q_proj`, but takes almost as long. Each row has one thread, and the rows of both have 5,120 numbers. With only 1,024 rows, most of the GPU has nothing to do.

**A longer text** (random numbers, sizes of one layer of the 27B):

| Kernel | 128 tokens | 4,096 tokens | 32,768 tokens |
|---|---|---|---|
| `attention_scores` | 34 µs | 130 µs | 940 µs |
| `softmax` | 25 µs | 866 µs | 7,023 µs |
| `attention_mix` | 13 µs | 102 µs | 1,678 µs |

At 32,768 tokens the three take 9.6 ms per layer. For all 16 layers that would be about 154 ms per token, more than all 64 MLP blocks together (about 110 ms in step 09). Both sums are calculated, not measured.

**`softmax` is by far the slowest, although it reads the least.** It uses only 24 threads, one per head, and each walks over all tokens three times. That is the same weakness as in `rms_norm` in step 09.

## Run it yourself

You need the converted 27B from [step 06](06-int4-weights.md#run-it-yourself) and the saved outputs from [step 07](07-start-speed.md#run-it-yourself).

### 1. Build

```powershell
uv run python tools/build.py
```

Expected: `Build finished`, in less than a minute.

### 2. Test the attention kernels

Close other programs that use the GPU.

```powershell
uv run python tools/gpu_lock.py acquire --task 10
```

```powershell
uv run pytest tests/kernels/test_attention.py -s
```

Expected: `104 passed` (more after later steps), in about 15 seconds. It prints the times for three lengths of text, and then the times and errors of three real layers.

### 3. Run all tests

```powershell
uv run pytest
```

Expected: `371 passed`, in 2 to 3 minutes.

```powershell
uv run python tools/gpu_lock.py release --task 10
```

| If you see | Do this |
|---|---|
| `no kernel rope/simple` | The build is older than this step: do part 1 |
| `skipped` | The converted 27B or the saved outputs are missing. The message names the file |
| Times that are much longer | Another program uses the GPU, or the laptop runs on battery |

## Record your results

| Measurement | Agent's trial | Official |
|---|---|---|
| Attention tests | 104 passed | 104 passed |
| All tests | 371 passed | 371 passed |
| Layer 3, 300 tokens: output, worst token | 0.0000108 | 0.0000108 |
| Layer 31, 64 tokens: output, worst token | 0.0000708 | 0.0000708 |
| `softmax`, 4,096 tokens | 866 µs | 866 µs |
| `softmax`, 32,768 tokens | 7,023 µs | 7,023 µs |
| `attention_scores`, 32,768 tokens | 940 µs | 940 µs |

The numbers come from parts 2 and 3. Official results recorded on 2026-12-25, on an RTX 5090 Laptop GPU. This step has no file for `results/`.

## What we learned

- **Simple kernels are exact enough again.** Adding up 32,768 products one after the other was no problem.
- **Rounding can enlarge a difference.** Two numbers that agree to 6 digits can become two different FP16 numbers. That is why attention has a higher limit than the other parts.
- **The slowest kernel is not the one with the most work.** `softmax` reads one number per token and head. The mix reads 256, and is still 4 times faster at 32,768 tokens, because it has 256 times more threads.
- **The bottleneck depends on the length of the text.** With 300 tokens, the matrix products take almost all of the time. With 32,768 tokens, the cache and the softmax do.

## Check your understanding

1. Why does a token take longer when the text is long, although the weights stay the same?
   <details><summary>Answer</summary>

   Its query is compared with the key of every earlier token, and the values of all of them are mixed. Each token adds 64 KiB that every later token has to read.
   </details>

2. What would happen if `q_proj`'s output were cut down the middle, with the first half as queries and the second as gates?
   <details><summary>Answer</summary>

   The order is q0 g0 q1 g1 and so on. The first half would contain queries and gates of the heads 0 to 11. The shapes would still be right, so there would be no error message, only wrong text.
   </details>

3. The cache has room for 4 tokens. What would a fifth one overwrite without the check in `kv_append`?
   <details><summary>Answer</summary>

   In each head it would land one row behind the last one. That is token 0 of the next head. For the last head it is memory that does not belong to the cache.
   </details>

4. Why does `softmax` subtract the largest score before `exp`?
   <details><summary>Answer</summary>

   `exp(89)` is too large for FP32 and becomes infinite, and infinite divided by infinite is not a number. After the subtraction the largest value is `exp(0) = 1`. The result is the same, because the factor cancels when dividing by the sum.
   </details>

5. How could `softmax` become faster?
   <details><summary>Answer</summary>

   Use more threads per head. Many threads can each handle a part of the tokens, find their own largest score and sum, and then combine them. Today 24 threads do all the work.
   </details>

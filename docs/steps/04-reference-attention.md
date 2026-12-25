# Step 04: Model loader and attention layers in PyTorch

**Task:** 04 · **PR:** [#4](https://github.com/skycrane98/llm-inference/pull/4) · **Previous step:** [01, project skeleton](01-scaffold.md)

## In short

The project can now read a published Qwen model: its settings, weights and tokenizer. It also has the first real layers, written in plain PyTorch: RMSNorm, RoPE, the MLP and gated attention with a KV cache. On real text they give exactly the same bits as Hugging Face's version. Decoding token by token differs by about 0.1%, and this page explains why.

## The problem

Later steps write the same layers as CUDA kernels. A small mistake in a kernel rarely crashes. The model still writes fluent text, only slightly worse, so reading the output does not reveal it. Every kernel therefore needs a trusted version to compare with, and that version must be simple enough to check by reading.

The target model is Qwen3.8-27B. Its weights are 55.6 GB, too large for quick tests. Qwen has published no smaller 3.8 model, so most tests use Qwen3.5-0.8B, which has the same architecture. Tests at the 27B's exact sizes use random weights.

## The idea

**Attention** lets a token collect information from earlier tokens. Each token produces three vectors:

- a **query**: what am I looking for?
- a **key**: what do I contain?
- a **value**: what do I pass on if I match?

The query is compared with the key of every earlier token. Good matches get a large share, and the output is the average of the values, weighted by those shares.

Example with three tokens, where the comparison gives the scores 2, 1 and 0. Softmax turns scores into shares that add up to 1: `e² : e¹ : e⁰ = 7.39 : 2.72 : 1`, which is **67%, 24% and 9%**. If the values are 10, 20 and 30, the output is `0.67 × 10 + 0.24 × 20 + 0.09 × 30 = 14.2`.

**Heads** do this several times side by side, each with its own queries. The 27B has 24 query heads but only 4 key/value heads, so 6 query heads share one. That makes the cache 6 times smaller.

**KV cache:** keys and values of earlier tokens never change. Storing them means that each new token needs only its own query, key and value.

**RoPE** tells attention how far apart two tokens are. It rotates pairs of numbers in each query and key by an angle that grows with the position. Only the difference between two angles affects the comparison, so shifting all positions by the same amount changes nothing. Qwen rotates 64 of each head's 256 numbers.

**The gate** is particular to this model family. Each head also produces 256 numbers between 0 and 1, and the output is multiplied by them. The model can switch parts of a head off.

**RMSNorm** rescales a vector so that its values have a typical size of 1. This keeps numbers in a range that BF16 can represent well.

## Code walkthrough

**1. [`config.py`](../../python/llm_inference/model/config.py): settings.** All sizes come from the model's `config.json`. The reader rejects settings that this engine does not support. Ignoring them would be simpler, but could give a model that is wrong without any error.

**2. [`weights.py`](../../python/llm_inference/model/weights.py): weights.** `expected_shapes` lists every tensor the settings imply, and `Checkpoint` compares that list with the files before anything runs. Two details:

- Small models reuse the embedding table as output layer ("tied"). The 27B has a separate one. `tensor("lm_head.weight")` works for both.
- Tensors are read one at a time. Loading everything at once is simpler, but the 27B needs 55.6 GB.
- `tensor` returns a copy. Without it, the tensor points into the file, and Windows reserves memory for the whole file for as long as the tensor exists. Six small tensors of the 0.8B, 0.04 GiB together, reserved 9.8 GiB, and loading many of them crashed.

**3. [`tokenizer.py`](../../python/llm_inference/model/tokenizer.py): text to tokens.** Each model brings its own chat template, a small program that formats a conversation. The 27B's template contains a tag, `{% generation %}`, that standard Jinja does not know, so the class `_GenerationTag` adds it. The small models have no `generation_config.json`, so for them the stop tokens come from two other files.

**4. [`layers.py`](../../python/llm_inference/reference/layers.py): the layers.** Read `RMSNorm`, `MLP`, `rope_tables`, `apply_rope`, `KVCache` and then `GatedAttention`. These lines are easy to get wrong:

- `RMSNorm` multiplies by `1 + weight`. The stored weights are differences from 1.
- `q_proj` returns query and gate together, **for each head**: 256 query numbers, then 256 gate numbers, then the next head. Cutting the whole vector in half would mix up the heads.
- `triu(earlier + 1)` hides later tokens. With a cache, the first new token is not token 0, so the hidden triangle must start further right.
- Hugging Face's order of operations is kept exactly. As the next section shows, a different order gives slightly different results.

**5. [`test_layers.py`](../../tests/reference/test_layers.py): the comparison.** The test runs Hugging Face's full model on a text, records what goes into and out of every layer, and gives our layer the same input. Comparing one layer at a time matters: in a full model, a small difference in layer 1 grows through all later layers and hides where it started.

## Why results are not always identical

### How the error is calculated

Treat all outputs of a layer as one long list of numbers, then:

```
error = length(ours - reference) / length(reference)
length(v) = square root of the sum of all squared values
```

Example: the reference is (3, 4) and ours is (3, 4.1). The difference is (0, 0.1), with length 0.1. The reference has length √(9 + 16) = 5. The error is 0.1 / 5 = **0.02**, or 2%.

Dividing by the reference makes layers with large and small numbers comparable. The test reports the worst layer, so one bad layer cannot hide behind good ones.

### Where the error comes from

The model stores its numbers in **BF16**, a 16-bit format with only 8 significant binary digits. After 1, the next number it can store is 1.0078. After 256, it is 258.

Calculating happens in **FP32**, which has 24 significant binary digits. Each step, such as a matrix product, multiplies and adds in FP32 and rounds its result to BF16 once:

```
BF16 inputs → multiply and add in FP32 → round to BF16 → next step
```

This is how Hugging Face's version works. Our layers do the same, and the CUDA kernels will too.

FP32 also rounds, but much more finely. Adding thousands of numbers in a different order changes only the last digits of the sum, and rounding to BF16 usually removes that difference. Sometimes, however, the sum lies almost exactly between two BF16 numbers, here 1 and 1.0078125:

```
added in one order:      1.0039061  →  1
added in another order:  1.0039064  →  1.0078125      the middle is 1.00390625
```

A tiny difference has become a step of 0.8%. This is rare: in a matrix product of the MLP, adding in FP32 ourselves gave the same BF16 number as PyTorch in more than 99.9% of cases. The few others are the error we measure.

PyTorch uses different code for one row than for many rows, and that code may add in a different order. Processing a text at once and processing it token by token can therefore give different results, although the formula is the same.

We checked where the difference first appears, by running each operation both ways on the same input:

| Operation | Difference, CPU | Difference, GPU |
|---|---|---|
| Matrix products (`q_proj`, `k_proj`, `v_proj`, `o_proj`) | up to 0.00005 | up to 0.0001 |
| Query × key scores | 0 | 0.00005 |
| RMSNorm | 0 | 0 |
| RoPE tables | 0 | 0 |

Only the matrix products differ. By the end of the layer, these small differences have grown to about 0.001.

RMSNorm is a single step: it stays in FP32 until the end, and rounds to BF16 once.

### How the limits were chosen

There is no official standard for this. A limit must be above normal differences, or correct code fails. A CUDA kernel will use the same precision as the reference but add numbers in its own order. So we wrote the layers that way, with the additions shuffled and split into partial sums, and compared them with Hugging Face's. The table shows the worst layer over five texts, on the CPU:

| Layer | Normal difference | Limit |
|---|---|---|
| RMSNorm | 0.0003 | 0.0005 |
| MLP | 0.0005 | 0.001 |
| Attention | 0.0019 | 0.005 |

The limits are 1.6 to 2.6 times the normal difference. RMSNorm has the smallest margin. Its number comes from adding the squares one by one, which is the least accurate order.

The size of the margin is our choice, and the measurement uses the 0.8B on a CPU. It must be repeated with the real 27B weights, and separately for INT4.

### What the limits catch

We broke attention on purpose and measured the error (in FP32, so that rounding does not disturb the measurement; worst layer):

| Mistake | Error | Above the limit of 0.005? |
|---|---|---|
| RMSNorm without the "1 +" | 0.94 | yes |
| Gate split down the middle | 3.7 | yes |
| Wrong sharing of key/value heads | 2.7 | yes |
| Attention sees one token ahead | 0.45 | yes |
| RoPE rotates the wrong way | 0.71 | yes |
| RoPE base 1,000,000, not 10,000,000 | 0.17 | yes |
| Epsilon 0.00001, not 0.000001 | 0.00006 | **no** |

The last one is smaller than the normal difference, so this comparison cannot find it. That value is read from the model's settings, and a separate test checks the reading.

The limits also catch a kernel that does not follow the official precision. Keeping FP32 between the steps, and rounding only at the end of the layer, is more accurate, but it is not what the reference does. On ordinary text the error is then about 0.004 for the MLP and 0.015 for attention, above both limits.

## Run it yourself

### 1. Download the test model

You need about 1.8 GB. The model is published by Qwen under the Apache-2.0 license. The second command downloads only the tokenizer and settings of the 27B, about 13 MB.

```powershell
uv run hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir C:\models\Qwen3.5-0.8B
```

```powershell
uv run hf download Qwen/Qwen3.8-27B config.json generation_config.json tokenizer.json tokenizer_config.json chat_template.jinja --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir C:\models\Qwen3.8-27B
```

The first `uv run` after this step also installs PyTorch, which takes about 3.3 GB of disk space.

Tell the project where the models are, then **open a new terminal**:

```powershell
[Environment]::SetEnvironmentVariable('ENGINE_MODELS_DIR', 'C:\models', 'User')
```

### 2. Run the tests

```powershell
uv run python tools/gpu_lock.py acquire --task 04
```

```powershell
uv run pytest
```

Expected: `85 passed`, in about 20 seconds. The kernel tests from step 01 need the finished build (`uv run python tools/build.py`).

| If you see | Do this |
|---|---|
| `Set ENGINE_MODELS_DIR` | Do part 1, then open a new terminal |
| `No such file` with a model name | The download is not complete: run it again |

### 3. See the measured errors

```powershell
uv run pytest tests/reference -s
```

Expected: `11 passed`, and one line for each comparison, such as `Attention token by token, 0.8B on cuda: worst error 0.001137 over 6 layers, limit 0.005`. Your last digits may differ on other hardware.

```powershell
uv run python tools/gpu_lock.py release --task 04
```

Without an NVIDIA GPU or without the models, run `uv run pytest -m "not gpu and not model"`.

## Record your results

| Measurement | Agent's trial | Official |
|---|---|---|
| All tests | 85 passed | 84 passed |
| Norm, 0.8B on cuda | 0.000000 | 0.000000 |
| MLP, 0.8B on cuda | 0.000000 | 0.000000 |
| Attention whole text, 0.8B on cuda | 0.000000 | 0.000000 |
| Attention token by token, 0.8B on cuda | 0.001137 | 0.001137 |

The numbers come from part 3. Official results recorded on 2026-12-24, on an RTX 5090 Laptop GPU, before one test for the weight loader was added and the limits were made stricter. If you follow this guide on another machine, compare your results with these.

## What we learned

- BF16 is how results are stored, not how they are calculated. Our first limits came from a comparison with FP32 from start to end, which is not how the model runs. They were 6 to 10 times looser than the ones we use now.
- Keeping Hugging Face's order of operations gives identical bits, not just close ones. Any difference in the whole-text test now means that something changed.
- The 0.8B cannot replace the 27B in every test. It has 4 query heads per key/value head and the 27B has 6. In the DeltaNet layers it has as many value heads as key heads, while the 27B has 3 times as many. The next step needs tests at 27B sizes too.
- The 27B's settings include `output_gate_type: swish`, which the 0.8B does not have. It is another name for the SiLU gate already used in the DeltaNet layers. It does not affect attention, whose gate is a sigmoid.

## Check your understanding

1. Why does a KV cache make generating text faster?
   <details><summary>Answer</summary>

   Keys and values of earlier tokens never change. Without a cache, every new token would mean computing them again for the whole text.
   </details>

2. Two programs add the same numbers in a different order. Why are the BF16 results almost always equal, but not always?
   <details><summary>Answer</summary>

   Both add in FP32, so the sums differ only in the last digits. Rounding to BF16 usually removes that difference. If the sum is almost exactly between two BF16 numbers, the difference decides which of them is chosen.
   </details>

3. Why compare layer by layer, and not only the final output?
   <details><summary>Answer</summary>

   Small differences grow through the layers, so the final output cannot show where a mistake is. With identical inputs, each layer is judged on its own work.
   </details>

4. Why is it a problem if the limit is too loose, and why if it is too strict?
   <details><summary>Answer</summary>

   Too loose, and real mistakes pass. Too strict, and correct code fails because it rounds in a different order. The limit must lie between normal rounding and the smallest mistake worth catching.
   </details>

5. The mask uses `triu(earlier + 1)`. What would go wrong with `triu(1)` when there is a cache?
   <details><summary>Answer</summary>

   Row 0 is the first new token, but column 0 is the first token of the whole text. `triu(1)` would hide everything after the first cached token, so a new token could see almost nothing of the text before it.
   </details>

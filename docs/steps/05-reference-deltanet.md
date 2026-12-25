# Step 05: Gated DeltaNet and the full PyTorch model

**Task:** 05 · **PR:** [#5](https://github.com/skycrane98/llm-inference/pull/5) · **Previous step:** [04, loader and attention layers](04-reference-attention.md)

## In short

The PyTorch model is complete and writes text. This step adds Gated DeltaNet, the layer type that makes up 48 of the 27B's 64 layers, and puts all layers together behind the same interface as every later engine. The outputs, the layer's memory and the final scores match Hugging Face's within limits that a script in this step measures.

## The problem

Step 04 built ordinary attention. Its cache grows with every token: 4 KiB per token and layer in the 27B. Most of the model's layers use Gated DeltaNet instead, whose memory never grows.

That saves space, but makes mistakes harder to see. Every token changes the whole memory, so an error made at token 10 is still there at token 1,000. The model still writes fluent text. The comparison must therefore check what the layer remembers, and not only what it returns.

## The idea

### From attention to a table

Ordinary attention keeps every key and value, and compares a new query with all of them. **Linear attention** keeps only one table `S` per head. Think of it as a notebook with a fixed number of pages:

- **Write:** add `key × value` to the table. Every row of the table gets the value, multiplied by one number of the key.
- **Read:** multiply each row by one number of the query, and add up the rows.

If the query is similar to an earlier key, the read returns mostly that key's value. The price is that everything shares the same table, so entries with similar keys mix.

### Delta: write only the correction

Suppose the table is empty and has 2 rows and 2 columns. The key is (1, 0), so only the first row is used.

| Token | Value | Linear attention: first row | DeltaNet: first row |
|---|---|---|---|
| 1 | (10, 20) | (10, 20) | (10, 20) |
| 2, same key | (30, 20) | (40, 40), the sum | (30, 20), the new value |

Linear attention adds the two values up, which is neither of them. DeltaNet first reads what the table already gives for this key, here (10, 20), and writes only the difference, (20, 0). This is the **delta rule**.

### Gated: how much to correct, and how much to forget

Two more numbers per head are calculated from each token, both between 0 and 1:

- **beta**: how much of the correction to write. With beta = 0.5, token 2 gives (20, 20), half of the way.
- **decay**: how much of the old table to keep. With decay = 0.5, that row then becomes (10, 10).

The order is fixed: **forget, correct, then read**. The token finds what it just wrote. [`test_deltanet.py`](../../tests/reference/test_deltanet.py) contains exactly this example.

### Around the table

- **Convolution:** query, key and value are mixed with those of the 3 tokens before. Without it, they would depend only on the token itself.
- **L2 norm:** queries and keys are scaled to length 1. The delta rule needs this: with longer keys the correction overshoots, and the table grows without end. The measurements below show it.
- **Output gate:** as in step 04, a gate can switch parts of the result off.

### How large the memory is

In the 27B, a layer has 48 tables of 128 × 128 numbers in FP32, which is 3 MiB. An attention layer needs the same space for 768 tokens. After that, DeltaNet is smaller. The cost is that the whole table is read **and** written for every token. A later step optimizes this.

## Code walkthrough

**1. [`deltanet.py`](../../python/llm_inference/reference/deltanet.py): the layer.** Read `update_and_read` first. It is the whole idea in six lines. Then `DeltaNetState`, and `GatedDeltaNet` for everything around it. These lines are easy to get wrong:

- `GatedRMSNorm` multiplies by `weight`. The ordinary `RMSNorm` multiplies by `1 + weight`.
- The convolution runs before the split into query, key and value, and SiLU comes after it.
- `repeat_interleave` gives neighbouring value heads the same key: 1, 1, 1, 2, 2, 2. In the 27B three value heads share a key head. In the 0.8B none do, so only the test at 27B size can find a mistake here.
- `.to(dtype)` when loading: the 0.8B's files store two kinds of weights in FP32, and Hugging Face rounds them to BF16.

Hugging Face handles a prompt in blocks of 64 tokens, which is faster but takes about 100 more lines. We go token by token, because this version must be easy to check.

**2. [`model.py`](../../python/llm_inference/reference/model.py): the model.** `DecoderLayer` and `Model` put the layers together. `Model` has no memory of its own. The state is a list with one entry per layer, which makes saving and restoring simple.

`choose_token` picks the next token. With temperature 0 it takes the highest score. Otherwise it lays all probabilities side by side on a line and sees where a random number falls.

`ReferenceEngine` connects this to the interface from step 01. A **snapshot** is a copy of all states. It is needed because a table cannot go back: the old entries are mixed into it.

**3. [`measure_errors.py`](../../tests/reference/measure_errors.py): the evidence.** It produces every measured number in the next section.

## How the limits were chosen

### How the error is calculated

```
error = length(ours - reference) / length(reference)
length(v) = square root of the sum of all squared values
```

Step 04 explains this with an example. All numbers of a layer's output form one long list, and likewise its memory. For the final scores, the list holds the scores of all tokens of a text. For each layer type, the tables show the **worst layer**.

### The texts

The texts are fixed and stored in the repo, so that anyone can repeat the measurement:

| Name | Tokens | Content | Where |
|---|---|---|---|
| mixed | 200 | Prose, code, several scripts, emoji | `SAMPLE_TEXT` in [`conftest.py`](../../tests/conftest.py) |
| code | 253 | C++ | [`code.txt`](../../tests/reference/texts/code.txt) |
| data | 269 | JSON, a table, SQL | [`data.txt`](../../tests/reference/texts/data.txt) |
| languages | 155 | Eight languages, five scripts | [`languages.txt`](../../tests/reference/texts/languages.txt) |
| prose | 197 | A short story | [`prose.txt`](../../tests/reference/texts/prose.txt) |
| chat | 18 | One question in chat format | `read_texts` in [`comparison.py`](../../tests/reference/comparison.py) |
| all | 1,074 | The first five, one after the other | the same |

### What two correct versions differ by

A CUDA kernel will add the same numbers in another order. The script imitates this. It runs our layers with every sum shuffled and split into 8 parts, in the same precision: FP32 inside a step, rounded to BF16 once. Inside the norms it adds one number after the other, the least exact order. The reference is Hugging Face's model with the 0.8B's weights. The table shows the worst of the seven texts:

| | Our order, CPU | Other order, CPU | Our order, GPU | Other order, GPU | Limit |
|---|---|---|---|---|---|
| DeltaNet output | 0.0003 | 0.0011 | 0.0043 | 0.0036 | **0.005** |
| DeltaNet memory | 0.000001 | 0.0002 | 0.000005 | 0.0022 | **0.005** |
| DeltaNet convolution inputs | 0 | 0.0002 | 0 | 0.0004 | **0.001** |
| Final scores | 0.0169 | 0.0185 | 0.0185 | 0.0202 | **0.03** |

Hugging Face's own final scores differ by 0.0203 between CPU and GPU. Our distance to them is no larger than that.

### What mistakes cause

The script also builds wrong versions on purpose and compares them on the text "mixed", on the GPU:

| Mistake | Output | Memory | Final scores | Found? |
|---|---|---|---|---|
| none | 0.0003 | 0.000002 | 0.012 | |
| Read before the update | 0.77 | 0 | 0.81 | yes |
| Decay after the update | 0.57 | 0.40 | 0.36 | yes |
| Nothing subtracted (plain linear attention) | 0.76 | 42 | 0.53 | yes |
| Keys and values of the table exchanged | 12 | 0 | 1.3 | yes |
| Norm with 1 + weight | 1.3 | 0 | 0.50 | yes |
| Convolution weights reversed | 1.1 | 0.66 | 0.90 | yes |
| SiLU before the convolution | 2.1 | 9.4 | 1.2 | yes |
| Beta and decay exchanged | 0.64 | 1.1 | 0.75 | yes |
| `dt_bias` left out | 0.44 | 0.87 | 0.35 | yes |
| No L2 norm | 2.0 | overflow | overflow | yes |
| Norm epsilon 0.00001, not 0.000001 | 0.65 | 0 | 0.57 | yes |
| Key heads shared in the wrong pattern (27B size) | 1.4 | not measured | not measured | yes |
| Memory stored in BF16 | 0.012 | 0.020 | 0.014 | yes, by output and memory |
| Norm weights kept in FP32 | 0.0045 | 0 | 0.013 | **no**, has its own test |
| L2 norm epsilon 0.00001, not 0.000001 | 0.0025 | 0.0004 | 0.013 | **no**, has its own test |

The final scores alone would miss the last three. That is why every layer is compared separately.

### The decisions and their reasons

| Decision | Reason, with the measurement |
|---|---|
| DeltaNet output and memory: 0.005 | Above the largest normal difference (0.0043 and 0.0022), and below the smallest structural mistake (0.012 and 0.020). It is also the attention limit from step 04. |
| Convolution inputs: 0.001 | More than twice the normal difference (0.0004). |
| Final scores: 0.03 | 1.5 times the normal difference (0.0202). They only check that the layers are connected correctly: such mistakes give about 0.35 or more. |
| Two separate tests | A weight kept in FP32 and a wrong epsilon stay below the limits. These tests compare for exact equality instead. |
| Weights rounded to BF16 | Hugging Face does this by default. Otherwise the output differs by 0.0045. |
| Memory in FP32 | So does Hugging Face. In BF16 the output is wrong by 0.012. |
| Random number from seed and position only | Generating 4 + 4 tokens then gives the same text as generating 8, and so does continuing from a snapshot. Tests check both. |

**The margin of the output limit is small on the GPU: 0.0043 against 0.005.** On the CPU it is 4.5 times. The next section explains the difference.

### Why the GPU differs more

Rounding the exact result of a matrix product to BF16 once gives an error of about 0.0017. Nothing in BF16 can be closer. The script compares PyTorch's products with that best case, using random numbers:

| Product | Best | GPU, 1 row | GPU, 16 rows | GPU, 128 rows | GPU, 256 rows |
|---|---|---|---|---|---|
| 1024 to 16 (beta and decay, 0.8B) | 0.00169 | 0.00169 | 0.00169 | **0.00234** | **0.00236** |
| 1024 to 3584 (MLP, 0.8B) | 0.00166 | 0.00166 | 0.00166 | 0.00166 | 0.00166 |
| 3584 to 1024 (MLP, 0.8B) | 0.00167 | 0.00167 | 0.00167 | **0.00237** | 0.00167 |
| 5120 to 48 (beta and decay, 27B) | 0.00165 | 0.00165 | **0.00236** | **0.00237** | **0.00237** |

On the CPU, every size reaches the best case. On the GPU, one row always does, but some larger products are less exact. The size of the error fits rounding to BF16 twice: `0.00167 × √2 = 0.00236`. We cannot see inside PyTorch's GPU library, so this explanation is likely but not proven.

For later steps this means:

- **Compare CUDA kernels with a reference calculated on the CPU.** A kernel that rounds once is more exact than PyTorch on the GPU, and could fail a comparison with it although it is correct.
- This also affects step 04. Its MLP limit is 0.001, measured on the CPU, where the normal difference is 0.0004. On the GPU it reaches 0.0029 for two of the seven texts.

## Run it yourself

You need the 0.8B model and `ENGINE_MODELS_DIR` from [step 04](04-reference-attention.md#run-it-yourself).

### 1. Talk to the model

```powershell
uv run python tools/gpu_lock.py acquire --task 05
```

```powershell
uv run python -m llm_inference.reference.model Qwen3.5-0.8B "Why is the sky blue?"
```

Use your own prompt. The answer appears word by word, followed by a line such as `[stop_token: 22 prompt tokens in 0.5 s, 24 generated in 0.9 s]`. The 0.8B is a very small model, so expect simple and sometimes wrong answers. For more varied text, add `--temperature 0.7 --top-p 0.9 --seed 1`. The same seed gives the same text.

### 2. Run the tests

```powershell
uv run pytest
```

Expected: `132 passed`, in 1 to 2 minutes. The kernel tests from step 01 need the finished build (`uv run python tools/build.py`).

```powershell
uv run pytest tests/reference -s
```

This shows one line per comparison, such as `DeltaNet token by token, 0.8B on cuda: worst error 0.003439 over 18 layers, limit 0.005`.

### 3. Repeat the measurements

```powershell
uv run python tests/reference/measure_errors.py rounding --device cpu
```

```powershell
uv run python tests/reference/measure_errors.py rounding --device cuda
```

```powershell
uv run python tests/reference/measure_errors.py mistakes
```

```powershell
uv run python tests/reference/measure_errors.py products
```

The first takes up to 2 minutes, the others less than 1 minute each. The last digits can differ on other hardware.

```powershell
uv run python tools/gpu_lock.py release --task 05
```

| If you see | Do this |
|---|---|
| `set ENGINE_MODELS_DIR` | Do part 1 of step 04, then open a new terminal |
| `GPU is locked` | Another job is using the GPU: wait for it, do not delete the lock |

## Record your results

| Measurement | Agent's trial | Official |
|---|---|---|
| All tests | 132 passed | all passed |
| DeltaNet output, whole text, 0.8B on cuda | 0.000258 | 0.000258 |
| DeltaNet output, token by token, 0.8B on cuda | 0.003439 | 0.003439 |
| DeltaNet memory, token by token, 0.8B on cuda | 0.001729 | 0.001729 |
| Final scores of "all", 0.8B on cuda | 0.012030 | 0.012030 |

The numbers come from part 2. Official results recorded on 2026-12-24, on an RTX 5090 Laptop GPU. If you follow this guide on another machine, compare your results with these.

## What we learned

- The first version had an error of 0.0045 while its memory matched to 0.000002. That did not fit together, and led to the weights stored in FP32. The error was below the limit we use now, so the test alone would not have found it. Numbers that do not fit together are worth following up, even when a test passes.
- PyTorch on the GPU is not always the most exact version. The CPU is the better reference.
- A small error per layer grows: 0.0003 per DeltaNet layer becomes 0.009 to 0.017 in the final scores after all 24 layers (on the CPU). Hugging Face's own versions are just as far apart.
- The 27B's real weights are still untested. The limits must be measured again with them, and separately for INT4.

## Check your understanding

1. Why does DeltaNet's memory not grow with the text, and what is the price?
   <details><summary>Answer</summary>

   It keeps one table of fixed size instead of all keys and values. The price is that everything shares this table: similar keys mix, old entries fade, and the whole table is read and written for every token.
   </details>

2. What does the delta rule change compared with plain linear attention?
   <details><summary>Answer</summary>

   Before writing, it reads what the table already gives for the key, and writes only the difference to the new value. A repeated key then replaces its old value instead of adding to it.
   </details>

3. Why does the engine need snapshots? An ordinary KV cache can just be shortened.
   <details><summary>Answer</summary>

   A KV cache has one entry per token, so the last ones can be dropped. In the table, all tokens are mixed together, so a single one cannot be removed. The only way back is a saved copy.
   </details>

4. The final scores match within the limit. Why is that not enough?
   <details><summary>Answer</summary>

   Normal rounding already changes the scores by up to 2%. Storing the memory in BF16 gives 1.4%, which looks normal there. Compared directly, the memory is 2% off, although 0.2% is normal.
   </details>

5. A correct CUDA kernel fails the comparison with PyTorch on the GPU. How can that be?
   <details><summary>Answer</summary>

   For some sizes PyTorch's GPU products are less exact than a single rounding. A kernel that rounds only once then differs from them because it is more exact. Comparing with the CPU shows which of the two is off.
   </details>

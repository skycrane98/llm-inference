# Step 07: Reference outputs and perplexity

**Task:** 07 · **PR:** [#12](https://github.com/skycrane98/llm-inference/pull/12) · **Previous step:** [06, INT4 weights](06-int4-weights.md)

## In short

The PyTorch model's results for one fixed prompt are now saved: the output of all 64 layers, the state, the scores and the next 32 tokens. A CUDA engine can be compared with them without PyTorch, Hugging Face or llama.cpp. On 4,096 tokens of a public text, our model's perplexity is 6.037 and llama.cpp's is 6.043, a difference of 0.09%.

## The problem

The CUDA engine will be built from many kernels. Each one is tested alone, but the whole engine also has to be right, and that needs a reference for the full 27B.

Calculating this reference again for every test is slow, and the PyTorch model and a CUDA engine do not fit on the GPU together: each needs over 14 GB of 24. So we calculate it once and save it.

One question was also still open from step 06: is the model as *good* as in llama.cpp? Small differences in scores do not say whether the text gets worse.

## The idea

### Save more than the final answer

If only the final scores were saved, a wrong engine would fail the test without any hint where to look. So the file has the results of every stage:

| Saved | Shape | Size |
|---|---|---|
| Output of each of the 64 layers, for each of the 64 prompt tokens | 64 × 5,120 per layer | 84 MB |
| Memory of the 48 DeltaNet layers after the prompt | 48 × 128 × 128 per layer | 151 MB |
| Their convolution inputs | 3 × 10,240 per layer | 6 MB |
| Keys and values of the 16 attention layers, in FP16 | 4 × 64 × 256, twice per layer | 4 MB |
| Scores after every prompt token, and after the last generated one | 248,320 per token | 65 MB |

The first layer with a large error is the place to look.

At 310 MB, this file is too large for git. Git has a small one of 1.5 KB instead, with the tokens and two **checksums**. A checksum (SHA-256) is a short number calculated from a whole file. If one bit of the file changes, the checksum changes too. One belongs to the weights and one to the large file, so nobody can compare with the wrong files by accident.

### Why the generated tokens need a second number

The model always picks the token with the highest score. An example with two tokens:

| | Token A | Token B | Picked |
|---|---|---|---|
| Our model | 17.3002 | 17.3001 | A |
| Another correct engine | 17.3001 | 17.3002 | B |

Both are right, but from here on the texts differ. So the file also has the **lead** of each picked token: its score minus the second best. In our 32 tokens the smallest lead is 0.11, which is far from such a tie.

### Perplexity: how surprised is the model by real text?

Give a model a real text and look at each step at the probability of the token that really follows. **Surprise** is `-log(probability)`: 0 if the model was certain, and larger the less it expected the token. **Perplexity** is `exp(average surprise)`.

An example with three tokens that got the probabilities 0.5, 0.25 and 0.125:

```
surprise:   0.693, 1.386, 2.079    average 1.386
perplexity: exp(1.386) = 4
```

A perplexity of 4 means: on average, the model was as unsure as if it had to choose between 4 equally likely tokens. Lower is better.

We use the first 4,096 tokens of the test text of WikiText-2, a collection of Wikipedia articles that is often used for this. Both programs read the same INT4 numbers and the same tokens.

## Code walkthrough

**1. [`golden.py`](../../python/llm_inference/reference/golden.py)** saves and compares. "Golden" is a common name for saved, trusted results. Read `calculate` first: it replaces each layer for one run by a small function that also keeps the output, so the model's own code does not change. `worst_errors` returns the largest error of each kind of result. `save` never replaces a file, because an accidental new reference would hide exactly the mistakes that it should find.

**2. [`Qwen3.8-27B-INT4.json`](../../tests/golden/Qwen3.8-27B-INT4.json)** is the small file.

**3. [`test_golden.py`](../../tests/golden/test_golden.py)** tests this with a small made-up model, and calculates the 27B's outputs again.

**4. [`measure_outputs.py`](../../tests/golden/measure_outputs.py)** measures the numbers behind the limit, and **[`measure_perplexity.py`](../../tests/golden/measure_perplexity.py)** compares with llama.cpp. llama.cpp runs as a program of its own, as in step 06.

## How the limits were chosen

The error is `length(ours - saved) / length(saved)`, as in the earlier steps. But there, every layer got a perfect input from Hugging Face. Here it gets the output of the layer before it, as in real use, so small differences can add up over 64 layers.

| Version | Layer outputs | DeltaNet memory | Convolution inputs | Keys | Values | Scores of the prompt | Last scores |
|---|---|---|---|---|---|---|---|
| The same again | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Sums in another order | 0.000023 | 0.000032 | 0.000029 | 0.000089 | **0.000103** | 0.000015 | 0.000018 |
| *Mistakes:* | | | | | | | |
| KV cache in BF16 | 0.00082 | 0.0013 | 0.0011 | 0.0018 | 0.0019 | **0.00056** | 0.00064 |
| Weights rounded to BF16 | 0.0023 | 0.0035 | 0.0029 | 0.0021 | 0.0028 | 0.0020 | 0.0019 |
| Products rounded to BF16 | 0.0031 | 0.0045 | 0.0037 | 0.0030 | 0.0037 | 0.0028 | 0.0029 |
| Inputs rounded to INT8 | 0.014 | 0.023 | 0.020 | 0.028 | 0.038 | 0.011 | 0.010 |
| Two weights of a byte exchanged | 3.8 | 2.2 | 3.7 | 1.5 | 3.0 | 1.2 | 1.1 |

| Decision | Reason, with the measurement |
|---|---|
| One limit for everything: 0.0003 | 3 times the largest difference of a correct version (0.000103), and about half of the smallest effect of a mistake (0.00056). |
| Perplexity: at most 0.5% from llama.cpp | About 5 times the measured difference (0.09%), and a third of what it cost to turn the last matrices into INT4 (1.6%, step 06). |

The keys and values differ the most because they are rounded to FP16. A tiny difference before the rounding can move a number to the neighbouring FP16 value.

## Run it yourself

You need the files of [step 06](06-int4-weights.md#run-it-yourself). Close other programs that use the GPU.

### 1. Get the text

4.7 MB. Skip this if the folder `wikitext-2` exists.

```powershell
curl.exe -L --create-dirs -o "$env:ENGINE_MODELS_DIR\wikitext-2\wikitext-2-raw-v1.zip" https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
```

```powershell
Expand-Archive "$env:ENGINE_MODELS_DIR\wikitext-2\wikitext-2-raw-v1.zip" "$env:ENGINE_MODELS_DIR\wikitext-2"
```

### 2. Save or check the outputs

```powershell
uv run python tools/gpu_lock.py acquire --task 07
```

If you have the large file `golden\Qwen3.8-27B-INT4.safetensors` in your models folder, check it. This calculates everything again and takes about 45 seconds:

```powershell
uv run python -m llm_inference.reference.golden check
```

Expected: seven lines with an error, all below the limit of 0.0003, then `generated tokens: the same` and the text about a brass clock. On the same machine, all errors are 0.

If you do not have it, delete `tests/golden/Qwen3.8-27B-INT4.json` and create both files, which also takes about 45 seconds:

```powershell
uv run python -m llm_inference.reference.golden save
```

### 3. Compare the perplexity

About one minute. Use your own folder of llama.cpp b13713:

```powershell
uv run python tests/golden/measure_perplexity.py --llama-cpp C:\tools\llama.cpp\b13713
```

Expected: two perplexities of about 6.04, less than 0.5% apart.

### 4. Repeat the measurement behind the limit

This is optional and takes about 80 seconds:

```powershell
uv run python tests/golden/measure_outputs.py
```

### 5. Run the tests

```powershell
uv run pytest
```

Expected: `209 passed`, in about 3 minutes.

### 6. Release the GPU

```powershell
uv run python tools/gpu_lock.py release --task 07
```

| If you see | Do this |
|---|---|
| `delete ... first if you want new ones` | The files exist. Use `check` instead of `save` |
| `the checksum is different` | The large file does not belong to the small one. Restore the small one with git, or create both again |
| `is not the expected file` | The text is another version of WikiText-2. Download it again as in part 1 |
| `CUDA out of memory` | Close other programs that use the GPU |

## Record your results

| Measurement | Agent's trial | Official |
|---|---|---|
| Check: largest of the seven errors | 0 | 0 |
| Check: generated tokens | the same | the same |
| Perplexity, ours | 6.0372 | 6.0372 |
| Perplexity, llama.cpp | 6.0426 | 6.0426 |
| Difference | -0.09% | -0.09% |
| All tests | 242 passed | 242 passed |

The numbers come from parts 2, 3 and 5. The tests with a second, smaller model were removed later, so part 5 now expects 209 instead of 242. Official results recorded on 2026-12-25, on an RTX 5090 Laptop GPU.

## What we learned

- **PyTorch gives exactly the same bits when it runs again** on the same machine. Every difference on this laptop therefore has a cause that can be found.
- **Errors add up over the layers, but stay small.** With another order of the sums, a single DeltaNet layer differs by at most 0.0000021 (step 06). With all layers in a row, the worst layer output differs by 0.000023, about 11 times as much. That is why this comparison needs a limit of its own.
- **Rounding inside llama.cpp does not cost quality.** Its scores differ from ours by 0.029 (step 06), about 100 times our limit, but the perplexity is the same within 0.1%. The differences go in both directions and cancel out.
- **The PyTorch model is a reference for accuracy, not for speed.** It writes about one token per second. In a trial, 0.91 of 1.03 seconds per token were spent on unpacking the INT4 weights to FP32. A speedup over that would say little, so later steps compare their speed with llama.cpp.

## Check your understanding

1. Why is the output of every layer saved, and not only the final scores?
   <details><summary>Answer</summary>

   To find a mistake. Final scores only say that something is wrong. With every layer, the first one with a large error is the place to look.
   </details>

2. Another engine generates a different 20th token. Is it wrong?
   <details><summary>Answer</summary>

   Look at the lead of that token. If the two best scores were almost equal, a correct engine can pick the other one, and the text after it differs too. With a clear lead, it is a mistake.
   </details>

3. A model gives every token that really follows a probability of 0.1. What is its perplexity?
   <details><summary>Answer</summary>

   The surprise is always `-log(0.1)`, so the average is the same, and `exp(-log(0.1))` = 10. It is as unsure as with 10 equally likely tokens.
   </details>

4. Our scores and llama.cpp's differ by 0.029, but the perplexity only by 0.09%. How is that possible?
   <details><summary>Answer</summary>

   llama.cpp rounds the inputs of its products to 8 bits. That makes some probabilities a little higher and others a little lower. Perplexity is an average over 4,095 tokens, where these cancel out.
   </details>

5. Why does `save` refuse to replace existing files?
   <details><summary>Answer</summary>

   A test compares with the saved results. If a broken model could replace them without anyone noticing, the test would compare the mistake with itself and pass.
   </details>

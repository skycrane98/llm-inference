# Step 06: INT4 weights and the 27B

**Task:** 06 · **PR:** [#10](https://github.com/skycrane98/llm-inference/pull/10) · **Previous step:** [08, CUDA runtime](08-cuda-runtime.md) (step 07 comes later)

## In short

Qwen3.8-27B now runs in our PyTorch model, completely on the GPU of a 24 GB laptop. Its weights take 14.1 GiB in INT4, where the published BF16 files take 55.6 GB. Every INT4 number is the same as in the file that llama.cpp uses, and every layer matches Hugging Face's code on those numbers.

## The problem

The CUDA kernels will only work with INT4 weights. To test them, we need three things: the weights in a format that suits a kernel, a slow but correct model that uses them, and proof that this model is correct.

The model from step 05 was only checked with BF16 weights and the small 0.8B. The 27B in BF16 does not fit on the GPU, so its INT4 version is the only one that this project uses.

## The idea

### 32 weights share one scale

**INT4** stores a weight as a **code**: a whole number from 0 to 15, which takes 4 bits. Neighbouring weights in a row form groups of 32. Each group has one **scale** in FP16:

```
weight = (code - 8) * scale
```

An example. The weight furthest from zero in a group is -0.40. It gets code 0, so the scale is -0.40 / -8 = 0.05:

| Weight | Divided by the scale, plus 8 | Code | Unpacked again |
|---|---|---|---|
| -0.40 | 0 | 0 | -0.40 |
| 0.12 | 10.4 | 10 | 0.10 |
| 0.01 | 8.2 | 8 | 0.00 |

A group takes 16 bytes of codes and 2 bytes for the scale, together 18 instead of 64 bytes in BF16. That is **4.5 bits per weight**.

### Move the numbers, never calculate them again

llama.cpp calls this format Q4_0, and published files of the 27B exist. We convert such a file, and only **move** its codes and scales. If we calculated them again, every difference to another engine would have two possible causes: the weights or the calculation. With identical weights, only the calculation is left.

The published files keep some matrices in more exact formats. In the 27B these are 153 of 498: the output layer, the output projection of every DeltaNet layer, 8 MLP matrices, and the small ones for beta and decay. In the 0.8B it is only the embedding. `llama-quantize`, a program of llama.cpp, turns them into Q4_0 too. Then one INT4 kernel is enough. The matrices that were already Q4_0 stay identical, byte for byte. What this costs is measured below.

### What llama.cpp changed

Its converter stores some things in another way, and ours changes them back:

- **Norms** are stored as `1 + weight`, except the one inside DeltaNet.
- **`A_log`** is stored as `-exp(A_log)`.
- **Value heads** are in another order. With 2 key heads that have 3 value heads each, the key head of every value head is:

| | Value heads |
|---|---|
| Ours, and Hugging Face's | 0 0 0 1 1 1 |
| llama.cpp's | 0 1 0 1 0 1 |

The order matters in 8 tensors of each DeltaNet layer. In one of them the heads are columns, and columns are cut into groups of 32. A value head has 128 values, exactly 4 groups, so whole groups move and no scale changes.

### Which precision between the steps

INT4 is only how weights are **stored**. A product unpacks them and calculates in FP32. Everything between the steps stays in FP32 too, and only the KV cache is rounded, to FP16. It grows with every token, so its size matters. llama.cpp uses the same precisions, with one addition: it rounds the inputs of every product to 8 bits, which is faster on a CPU.

## Code walkthrough

**1. [`int4.py`](../../python/llm_inference/quant/int4.py): the format.** `Int4Matrix` holds the codes and scales. `__getitem__` unpacks some rows, and `multiply` unpacks a part of the matrix, uses it, and goes on with the next. Unpacked at once, the 27B's output layer alone would need 5 GB.

**2. [`gguf.py`](../../python/llm_inference/quant/gguf.py): reading llama.cpp's file.** Only the parts that the converter needs. An existing package can read these files too, but this is short, and it shows what is in such a file.

**3. [`convert.py`](../../python/llm_inference/quant/convert.py): the converter.** Read `split_blocks` and `value_head_order`, then `convert_tensor`. llama.cpp puts weights 0 and 16 into the first byte, we put 0 and 1 there. The index file is written last, so an unfinished folder cannot be loaded.

**4. [`checkpoint.py`](../../python/llm_inference/quant/checkpoint.py), and small changes in [`layers.py`](../../python/llm_inference/reference/layers.py) and [`model.py`](../../python/llm_inference/reference/model.py).** The layers from steps 04 and 05 are the same for both formats. Only `Linear` looks at which kind of matrix it has.

**5. [`hugging_face_int4.py`](../../tests/reference/hugging_face_int4.py): the reference.** Hugging Face's code reads the same file, unpacks it, restores the order and calculates in FP32. Nothing in it comes from our engine. The 27B would need over 100 GB that way, so it unpacks one layer at a time.

## How the limits were chosen

The error is calculated as in [step 05](05-reference-deltanet.md#how-the-error-is-calculated), on the same texts. The tables show the worst layer. For the 0.8B it is also the worst of all seven texts. The 27B is slow and gets only the longest text, "all".

### What correct versions differ by

"Other order" adds the numbers of every sum in another order, as a CUDA kernel will.

| | 0.8B, our order | 0.8B, other order | 27B, our order | 27B, other order | Limit |
|---|---|---|---|---|---|
| Norm | 0 | 0.0000011 | 0 | 0.0000013 | **0.00005** |
| MLP | 0 | 0.0000013 | 0.0000014 | 0.0000015 | **0.00005** |
| DeltaNet output | 0.0000016 | 0.0000019 | 0.0000018 | 0.0000021 | **0.00005** |
| DeltaNet memory | 0.0000055 | 0.0000056 | 0.0000060 | 0.0000060 | **0.00005** |
| DeltaNet convolution inputs | 0.0000007 | 0.0000007 | 0.0000008 | 0.0000008 | **0.00005** |
| Attention | 0.00066 | 0.00066 | 0.00038 | 0.00038 | **0.0015** |
| Final scores | 0.00033 | 0.00033 | 0.00036 | 0.00042 | **0.0012** |

Attention and the final scores differ more because of the KV cache, which Hugging Face keeps in FP32. With an FP32 cache, our attention differs by at most 0.0000011 and the final scores by 0.0000101.

### What mistakes cause

| Mistake | Attention | DeltaNet output | MLP | Final scores |
|---|---|---|---|---|
| Products rounded to BF16, 0.8B | 0.0049 | 0.0043 | 0.0040 | 0.0093 |
| The same, 27B | 0.0040 | 0.0033 | 0.0029 | 0.0095 |
| Weights rounded to BF16, 0.8B | 0.0034 | 0.0024 | 0.0021 | 0.0056 |
| The same, 27B | 0.0029 | 0.0024 | 0.0024 | 0.0102 |
| Inputs rounded to INT8, 0.8B | 0.026 | 0.019 | 0.013 | 0.037 |
| The same, 27B | 0.018 | 0.019 | 0.014 | 0.032 |
| KV cache in BF16, 0.8B | 0.0043 | no change | no change | 0.0034 |
| The same, 27B | 0.0032 | no change | no change | 0.0073 |
| Two weights of a byte exchanged, 0.8B | 5.4 | 5.8 | 1.9 | 1.4 |
| The same, 27B | 16 | 3.3 | 1.9 | 1.1 |

The tests find all of them.

### The decisions and their reasons

| Decision | Reason, with the measurement |
|---|---|
| Most limits: 0.00005 | 8 times the largest normal difference (0.0000060). The smallest mistake in these parts is 20 times the limit (0.0010, convolution inputs with weights in BF16). |
| Attention: 0.0015 | About twice the normal difference (0.00066) and half of the smallest mistake (0.0029). |
| Final scores: 0.0012 | Almost 3 times the normal difference (0.00042), and a third of the smallest mistake (0.0034). |
| KV cache in FP16, not BF16 | Both take 2 bytes. BF16 makes the attention error 6 to 8 times as large. |
| FP32 between the steps | Rounding products to BF16 changes the final scores by 0.009. |
| Weights compared for equality | They are only moved, so no difference is acceptable. |

**These limits are stricter than those for BF16 in steps 04 and 05:** 3 times for attention, 25 times for the final scores and 100 times for DeltaNet. Rounding to BF16 between the steps was the main reason for differences there.

### The second opinion: llama.cpp

Hugging Face and our model are both written in PyTorch. llama.cpp is independent of it. We compare the final scores after all 1,074 tokens of "all", with the same INT4 file:

| | 0.8B | 27B |
|---|---|---|
| Error of the final scores | 0.0186 | 0.0294 |
| Same most likely token | 98.8% | 99.4% |
| KL divergence | 0.00076 | 0.00038 |

**KL divergence** measures how much two sets of probabilities differ. 0 means identical.

The error is far above our limit, but it has a known reason. llama.cpp rounds the inputs of its products to 8 bits. If our model does the same, its final scores change by 0.0186 (0.8B) and 0.0322 (27B), which is about as much. So this is a check of the whole, not a limit in a test.

### What it costs to have every matrix in INT4

llama.cpp ran both files on the same text: the published one with its more exact matrices, and ours with INT4 only. **Perplexity** says how surprised a model is by the real text. Lower is better.

| | 0.8B | 27B |
|---|---|---|
| Perplexity, published file | 10.772 | 4.036 |
| Perplexity, every matrix in INT4 | 11.004 (+2.2%) | 4.100 (+1.6%) |
| Same most likely token | 92.2% | 95.5% |

The model gets slightly worse. The difference is about 3 times its statistical uncertainty, so it is probably real, but one text of 1,074 tokens is too short for a precise number.

## Run it yourself

You need `ENGINE_MODELS_DIR` and the 0.8B model from [step 04](04-reference-attention.md#run-it-yourself), and about 50 GB of free disk space for all files. If you already have the converted folders `Qwen3.5-0.8B-INT4` and `Qwen3.8-27B-INT4`, start with part 2.

### 1. Get the files

**llama.cpp:** download build [b13713](https://github.com/ggml-org/llama.cpp/releases/tag/b13713) for Windows with CUDA, together with its CUDA libraries. Extract both into one folder, and tell the terminal where it is:

```powershell
$llama = "C:\tools\llama.cpp\b13713"
```

**The INT4 files**, 0.6 GB and 16.1 GB:

```powershell
uv run hf download ggml-org/Qwen3.5-0.8B-GGUF Qwen3.5-0.8B-Q4_0.gguf --revision 1c0b5292de5ccd62235595d1557c0d70d46c3d9d --local-dir "$env:ENGINE_MODELS_DIR\Qwen3.5-0.8B-GGUF"
```

```powershell
uv run hf download unsloth/Qwen3.8-27B-GGUF Qwen3.8-27B-Q4_0.gguf --revision 4af51b3542f775b0a8e4b310bfb3f17e01c306c9 --local-dir "$env:ENGINE_MODELS_DIR\Qwen3.8-27B-GGUF"
```

The converter also needs the 27B's settings and tokenizer in the folder `Qwen3.8-27B`: `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` from the original model. Its large weight files are not needed.

**Turn the remaining matrices into INT4.** This takes about 20 seconds for the 27B:

```powershell
& "$llama\llama-quantize.exe" --allow-requantize --pure "$env:ENGINE_MODELS_DIR\Qwen3.5-0.8B-GGUF\Qwen3.5-0.8B-Q4_0.gguf" "$env:ENGINE_MODELS_DIR\Qwen3.5-0.8B-GGUF\Qwen3.5-0.8B-all-INT4.gguf" Q4_0
```

```powershell
& "$llama\llama-quantize.exe" --allow-requantize --pure "$env:ENGINE_MODELS_DIR\Qwen3.8-27B-GGUF\Qwen3.8-27B-Q4_0.gguf" "$env:ENGINE_MODELS_DIR\Qwen3.8-27B-GGUF\Qwen3.8-27B-all-INT4.gguf" Q4_0
```

**Convert to our format.** This takes 3 and about 40 seconds:

```powershell
uv run python -m llm_inference.quant.convert Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-all-INT4.gguf Qwen3.5-0.8B Qwen3.5-0.8B-INT4
```

```powershell
uv run python -m llm_inference.quant.convert Qwen3.8-27B-GGUF/Qwen3.8-27B-all-INT4.gguf Qwen3.8-27B Qwen3.8-27B-INT4
```

Expected: `405.3 MiB of weights` and `14,437.0 MiB of weights`.

### 2. Talk to the 27B

Close other programs that use the GPU.

```powershell
uv run python tools/gpu_lock.py acquire --task 06
```

```powershell
uv run python -m llm_inference.reference.model Qwen3.8-27B-INT4 "Why is the sky blue? Answer in one sentence." --max-tokens 110
```

The model first writes down its thoughts, then `</think>`, and then the answer. It writes about **one token per second**, because PyTorch unpacks all weights again for every token. This version must be correct, not fast. Making it fast is the job of the kernels.

### 3. Run the tests

```powershell
uv run pytest
```

Expected: `232 passed`, in 2 to 3 minutes.

```powershell
uv run pytest tests/reference/test_int4_model.py -s
```

This shows one line per comparison, such as `27B, all, DeltaNet: worst error 0.0000018, limit 5e-05`.

### 4. Repeat the measurements

Each command also works with `0.8B`, which takes less than a minute. For the 27B, the first two take 3 and 4 minutes, the others about 40 seconds.

```powershell
uv run python tests/reference/measure_int4.py rounding 27B
```

```powershell
uv run python tests/reference/measure_int4.py mistakes 27B
```

```powershell
uv run python tests/reference/measure_int4.py llama.cpp 27B --llama-cpp $llama
```

```powershell
uv run python tests/reference/measure_int4.py published 27B --llama-cpp $llama
```

```powershell
uv run python tools/gpu_lock.py release --task 06
```

| If you see | Do this |
|---|---|
| `is neither FP32 nor Q4_0` | You are converting the downloaded file. Use the one from `llama-quantize` |
| `FileExistsError` | The converted folder exists. The converter never overwrites: rename or delete the old folder first |
| `CUDA out of memory` | Close other programs that use the GPU |
| `GPU is locked` | Another job is using the GPU: wait for it, do not delete the lock |

## Record your results

| Measurement | Agent's trial | Official |
|---|---|---|
| All tests | 231 passed | 231 passed |
| 27B, attention | 0.0003784 | 0.0003784 |
| 27B, DeltaNet | 0.0000018 | 0.0000018 |
| 27B, DeltaNet memory | 0.0000060 | 0.0000060 |
| 27B, final scores | 0.0003631 | 0.0003631 |
| 27B against llama.cpp, same top token | 99.4% | 99.4% |
| 27B writes a sensible answer | yes | yes |

The numbers come from parts 2 to 4. Official results recorded on 2026-12-25, on an RTX 5090 Laptop GPU. One more test was added after both runs, so part 3 now expects 232. If you follow this guide on another machine, compare your results with these.

## What we learned

- With exact weights and FP32 between the steps, our layers and Hugging Face's agree to about 5 digits. That makes tests strict enough to find a KV cache in the wrong 2-byte format, which no reader would notice in the text.
- The 0.8B cannot show a mistake in the order of the value heads, because each of its key heads has only one. A small made-up model with three per key head tests this without any download.
- A logarithm can have another last bit on the GPU than on the CPU. `A_log` is the only stored number that needs one, so the test calculates it on the CPU on both sides, and can still ask for equality.
- PyTorch keeps freed GPU memory for itself. After the 27B test, 7 tests of the CUDA runtime found no free memory, although each part of the tests passed alone. The INT4 tests now give the memory back.
- llama.cpp and PyTorch cannot run in the same process on Windows: both bring the OpenMP library, and the second copy stops the program. The script therefore starts llama.cpp as a program of its own.

## Check your understanding

1. Why does the converter move the INT4 numbers instead of calculating them from the original weights?
   <details><summary>Answer</summary>

   All engines then use identical weights. If the outputs differ, only the calculation can be the reason. It also avoids the download of the original 55.6 GB.
   </details>

2. How many bytes does a group of 32 weights take, and how many bits per weight is that?
   <details><summary>Answer</summary>

   16 bytes of codes and 2 bytes for the scale: 18 bytes. 18 × 8 / 32 = 4.5 bits per weight.
   </details>

3. FP16 and BF16 both take 2 bytes. Why is FP16 better for the KV cache?
   <details><summary>Answer</summary>

   FP16 has 10 bits for the digits and BF16 only 7, so FP16 rounds 8 times finer. BF16 can hold much larger numbers, but keys and values are small and do not need that.
   </details>

4. In `out_proj` the value heads are columns. Why can they be moved without changing a scale?
   <details><summary>Answer</summary>

   A scale belongs to 32 neighbouring columns. A value head has 128 columns, exactly 4 groups. Moving a head moves whole groups, each with its scale.
   </details>

5. Our scores differ from llama.cpp's by 0.029, but the limit against Hugging Face is 0.0012. Is one of them wrong?
   <details><summary>Answer</summary>

   No. llama.cpp rounds the inputs of its products to 8 bits. When our model does the same, its scores change by about as much (0.032). Both choose the same most likely token 99.4% of the time.
   </details>

# Step 12: The complete CUDA engine

**Task:** 12 · **PRs:** [#17](https://github.com/skycrane98/llm-inference/pull/17) (engine), [#18](https://github.com/skycrane98/llm-inference/pull/18) (speed and profile) · **Previous step:** [11, Gated DeltaNet kernels](11-kernels-deltanet.md)

## In short

The kernels of the last three steps are now connected. The 27B reads a prompt and writes a reply with our own CUDA code, and PyTorch is not involved in any calculation. All layers, the complete state and the scores agree with the outputs saved in [step 07](07-start-speed.md), and so do all 32 generated tokens. The engine writes 4.7 tokens per second and uses 8% of the memory bandwidth. The profile shows why: the GPU is almost always busy, but 80% of the time goes to matrix products that read their weights far too slowly.

## The problem

Every kernel was tested, but each one alone or within one layer. The tests copied all arrays to the GPU before a kernel and back after it. For a whole model, that is far too slow, and nobody had checked what happens over 64 layers in a row.

An engine also has to do things that no kernel does: keep track of the position, choose the next token, stop at the right moment, and save and restore its memory.

## The idea

### One token

```
x = row of the embedding table                       on the CPU, then copied to the GPU
for each of the 64 layers:
    x = x + mixer(norm(x))                           DeltaNet or attention
    x = x + mlp(norm(x))
scores = output layer · norm(x)                      copied back to the CPU
next token = choose(scores)                          on the CPU
```

That is 1,570 kernels for each token: 25 in each of the 48 DeltaNet layers, 23 in each of the 16 attention layers, and 2 at the end.

### The CPU does not wait for each kernel

Starting a kernel only puts it into a queue, called a **stream**. The CPU continues at once, and the GPU works through the queue in order. So the CPU can start all 1,570 kernels, one after the other, although each one needs the result of the one before it.

It has to wait only when it needs a result itself. That happens once per token, when it reads the scores.

### A prompt needs fewer scores

A prompt is processed in the same way, one token at a time. But its next token is already known, so its scores are of no use. The engine skips the output layer for all prompt tokens except the last.

### Choosing a token

At temperature 0, the token with the highest score wins. Otherwise chance decides. An example with three tokens, temperature 1 and `top_p` 0.9:

| | A | B | C |
|---|---|---|---|
| Score | 2 | 1 | 0 |
| Share: `exp(score)`, divided by the sum | 0.665 | 0.245 | 0.090 |
| Shares of the better tokens before it | 0 | 0.665 | 0.910 |
| Kept, because that is below 0.9? | yes | yes | no |
| Share, divided by the new sum | 0.731 | 0.269 | 0 |

Now lay the shares side by side: A covers the line from 0 to 0.731, and B from there to 1. A random number of 0.8 falls on B.

The random number is calculated from the seed and the position, and from nothing else. So 4 + 4 tokens give the same text as 8, and a restored snapshot continues in the same way.

## Code walkthrough

**1. [`engine.h`](../../cpp/runtime/engine.h): what the engine consists of.** `Layer`, `Attention` and `DeltaNet` hold the addresses of their weights and state. They are looked up by name once, when the engine is created, and not for every token.

**2. [`engine.cpp`](../../cpp/runtime/engine.cpp), `add`: one token.** It is the pseudocode from above. `attention`, `deltanet` and `mlp` start their kernels in the order of steps 09 to 11. Three details:

- **Every layer writes its output to a place of its own**, 1.3 MB for all. One shared array would be enough for the calculation. But with separate ones, a test can look at every layer after a token, and the engine does nothing extra for it.
- **`stream_.wait()` stands at the end of `add`**, and nowhere else.
- **`has_scores_` is false while a token is calculated.** If something fails in the middle, the next `decode` reports an error instead of continuing with old scores.

**3. `look_up`: the embedding.** The table stays in CPU memory ([step 08](08-cuda-runtime.md)). The CPU unpacks one row of 5,120 numbers and copies it.

**4. `decode`: the order matters.** A token is added to the state first, and passed to the caller after that. The state is then right even if the caller stops or fails at this moment. A stop token is neither added nor passed on.

**5. `snapshot` and `restore`.** The state is copied to CPU memory. From the KV cache, only the rows in use are copied. They are not neighbours in memory: each of the 4 heads has room for the whole context. A snapshot therefore also fits into an engine with another context size.

**6. [`sampling.cpp`](../../cpp/runtime/sampling.cpp)** follows the same rules as the PyTorch version. Its random numbers are different, so the same seed gives another text than PyTorch.

**7. [`cuda.py`](../../python/llm_inference/cuda.py)** loads the model and offers the same interface as the other engines. Python is called once per token, to pass it on, and never in between.

## Is the result right?

We compare the scores, because every layer before them has to be right for the scores to be right. The error is `length(ours - saved) / length(saved)`. The prompt has 64 tokens, and 32 more are generated.

| | Error of the scores | Limit | Generated tokens |
|---|---|---|---|
| 27B, against the outputs saved in [step 07](07-start-speed.md) | 0.0000190 | 0.005 | the same, 32 of 32 |

The limit leaves room for faster kernels that round differently. In step 07, coarser rounding changed the scores by up to 0.003, and a real mistake by more than 1. If the scores are wrong, the test also shows the errors of the layers and the state. We looked at those once for this version: the largest was 0.0000981, for the values in the KV cache.

A small made-up model with random weights, 3 DeltaNet layers and 1 attention layer, is compared with PyTorch too. Its test runs in seconds and needs no downloads.

### Do the tests find mistakes?

We put 20 mistakes into the engine on purpose and ran the tests with the small model. At that time, they also compared all layers and the state, with a limit of 0.0003:

| Part | Mistakes |
|---|---|
| Order of a layer | final norm missing; second sum starts from the wrong value; wrong norm before the MLP |
| Attention | position off by one for the queries; weights of keys and values exchanged; norm of the keys missing; softmax missing; wrong gate |
| DeltaNet | key scaled like a query; first read with the query; forgetting after the update; weights of decay and beta exchanged; query used as key; gate and value exchanged; SiLU missing |
| Around the layers | the two halves of a byte in the embedding exchanged; reset keeps the state; snapshot without the last token; old scores after a restore; random number without the position |

The first version of the tests found 19. It missed the last one: with a random number that is the same at every position, 4 + 4 tokens still equal 8. We added a test that checks each position.

## First numbers

These are short, single measurements. The full measurement is under [Results](#results).

| Measurement | Value |
|---|---|
| Loading the 27B | 5.0 s, files already in the system's file cache |
| GPU memory with room for 4,096 tokens | 14,220 MiB |
| One prompt token | 207 ms |
| One generated token | 212 ms, so 4.7 per second |
| The same with `top_p` 0.95 | 230 ms |
| Saving and restoring a snapshot after 16 tokens | 49 and 16 ms |

- **`top_p` costs 19 ms per token,** because the CPU sorts up to 248,320 numbers. The most likely token takes 0.03 ms to find.

## Where does the time go?

NVIDIA's profiler Nsight Systems writes down when every kernel starts and ends. Our script [`measure_timeline.py`](../../tests/runtime/measure_timeline.py) adds that up for 32 generated tokens after a prompt of 128. This is one token. A second recording gave 213.0 ms with the same shares:

| | Kernels | Time | Share | Weights read at |
|---|---|---|---|---|
| Matrix 5,120 × 17,408 (MLP, `down`) | 64 | 58.2 ms | 27.4% | 55 GB/s |
| Matrix 17,408 × 5,120 (MLP, `gate` and `up`) | 128 | 36.5 ms | 17.2% | 176 GB/s |
| `rms_norm` | 161 | 34.8 ms | 16.4% | |
| Matrix 5,120 × 6,144 (output of the mixer) | 64 | 21.0 ms | 9.9% | 54 GB/s |
| Matrix 10,240 × 5,120 | 48 | 13.3 ms | 6.3% | 106 GB/s |
| Matrix 6,144 × 5,120 | 48 | 13.2 ms | 6.2% | 65 GB/s |
| Matrix 48 × 5,120 | 96 | 10.0 ms | 4.7% | 1.3 GB/s |
| Matrix 1,024 × 5,120 | 32 | 8.7 ms | 4.1% | 11 GB/s |
| Matrix 12,288 × 5,120 | 16 | 4.5 ms | 2.1% | 126 GB/s |
| Matrix 248,320 × 5,120 (output layer) | 1 | 3.5 ms | 1.7% | 203 GB/s |
| All other kernels | 912 | 3.6 ms | 1.7% | |
| Gaps between kernels | | 4.4 ms | 2.1% | |
| Gap between two tokens | | 0.5 ms | 0.2% | |
| **Total** | **1,570** | **212.1 ms** | | |

- **The GPU hardly ever waits.** All gaps together are 4.9 ms, or 2.3%. Removing them would not make the engine noticeably faster today. That changes later: if a token took 20 ms, the same gaps would be a quarter of it.
- **The matrix products take 80% of the time.** The memory can deliver 870 GB/s ([step 02](02-bench-harness.md)), but the best matrix reaches 203.
- **The number of rows decides.** The kernel uses one thread per row, and each thread reads its row byte by byte. With 1,024 rows, only 1,024 threads work, and most of the GPU has nothing to do. The matrix with 12,288 rows is 12 times as large, but takes about the same time: 0.28 ms. The smallest matrix, with 48 rows, still takes 0.10 ms.
- **`rms_norm` is slow for the same reason.** It uses a single thread for the 5,120 numbers of a layer. Its 16% are easy to win.

### How much of the memory bandwidth is used?

For every token, the GPU must at least read all weights once, read and write DeltaNet's memory, and read the keys and values so far. For 128 prompt tokens and 256 generated ones:

| | GB per token |
|---|---|
| Weights | 14.418 |
| DeltaNet memory, read and written | 0.302 |
| Keys and values, on average | 0.017 |
| **Sum**, before rounding | **14.736** |

At 870 GB/s, that takes 16.9 ms. So with this approach, no engine on this GPU can write more than about 59 tokens per second. We are at 4.7, or 8% of it.

## Run it yourself

You need the converted 27B from [step 06](06-int4-weights.md#run-it-yourself) and the saved outputs from [step 07](07-start-speed.md#run-it-yourself).

### 1. Build

```powershell
uv run python tools/build.py
```

Expected: `Build finished`, in less than a minute.

### 2. Test the engine

Close other programs that use the GPU.

```powershell
uv run python tools/gpu_lock.py acquire --task 12
```

```powershell
uv run pytest tests/runtime/test_engine.py -s
```

Expected: `27 passed` (more after later steps), in about 35 seconds. It prints the error of the scores for the small model and for the 27B.

### 3. Ask the 27B something

```powershell
uv run python -m llm_inference.cuda Qwen3.8-27B-INT4 "Why is the sky blue? Answer in two sentences."
```

Expected: after about 20 seconds the reply appears, word by word. The model thinks first, and the reply follows after `</think>`. The last line shows the speed. Try a question of your own, and `--temperature 0.7 --top-p 0.95 --seed 1` for another reply each time you change the seed. `--max-tokens` is 300 if you do not set it. Ctrl+C stops it.

### 4. Run all tests

```powershell
uv run pytest
```

Expected: `491 passed` (more after later steps), in 4 to 5 minutes.

### 5. Measure the speed

Connect the power supply, set the power mode to Turbo, and leave the laptop alone during the measurement.

```powershell
uv run python -m llm_inference.bench engine --task 12 --power-mode "Turbo" --backend cuda --variant simple --model Qwen3.8-27B-INT4
```

Expected: after about 8 minutes, the speeds and `Result written: ...`. It generates 256 tokens after a prompt of 128, once to warm up and then five times. There is no progress display. `--variant simple` selects the kernels of this step, because later steps added faster ones.

### 6. See where the time goes

```powershell
uv run python tests/runtime/measure_timeline.py --variant simple
```

Expected: a table like the one above, after about a minute. It lists every small kernel separately. With `--keep build/profile`, the recording stays in that folder, which git ignores, and you can open `engine.nsys-rep` in Nsight Systems.

```powershell
uv run python tools/gpu_lock.py release --task 12
```

| If you see | Do this |
|---|---|
| `Nsight Systems was not found` | It comes with the CUDA Toolkit. Repair the installation, or add `nsys` to the PATH |
| `has no attribute 'Engine'` | The build is older than this step: do part 1 |
| `skipped` | The converted 27B or the saved outputs are missing. The message names the file |
| `do not fit into the GPU memory` | Close other programs that use the GPU, or ask for fewer tokens |
| Much less than 4 tokens per second | Another program uses the GPU, or the laptop runs on battery |

## Results

| Measurement | Result |
|---|---|
| Engine tests | 27 passed |
| 27B: error of the scores | 0.0000190 |
| 27B: generated tokens | the same, 32 of 32 |
| All tests | 491 passed, run in four groups |

The speed, with 128 prompt tokens and 256 generated ones, is the median of five runs. The file is [`results/12-cuda-Qwen3.8-27B-INT4-int4-128-20261226-111416.json`](../../results/12-cuda-Qwen3.8-27B-INT4-int4-128-20261226-111416.json):

| Measurement | Median | Lowest to highest |
|---|---|---|
| Prompt tokens per second | 4.805 | 4.802 to 4.805 |
| **Generated tokens per second** | **4.704** | 4.701 to 4.705 |
| Time to the first token | 26.85 s | 26.85 to 26.87 s |
| Joules per generated token, with the prompt | 42.3 | 42.2 to 42.8 |
| Use of the measured bandwidth | 8.0% | |

This is the starting point for all optimizations.

## What we learned

- **Errors grow over the layers, but slowly.** A single layer had an error of about 0.000003 (step 11). After 64 layers in a row, the worst layer output is at 0.000022.
- **A test model must follow the rules of the real one.** The small model first differed from PyTorch by 0.8%. The engine stores norms and other small weights in BF16. The 27B's weights fit into that exactly, but the small model's random numbers do not. After PyTorch got the rounded numbers too, the error was 0.000002.
- **Measure in the real program.** Before the profile, we had added up kernels that were measured one by one, and seemed to be missing 39 ms per token. That was a mistake in our sum: it treated all three matrices of the MLP as equally fast, but `down` takes three times as long as the others. The profile shows that no such gap exists.
- **A comparison with itself proves little.** 4 + 4 = 8 held for the broken random numbers as well.

## Check your understanding

1. The CPU starts 1,570 kernels without waiting. Why does no kernel read a result that is not finished yet?
   <details><summary>Answer</summary>

   They are all in the same stream. The GPU starts a kernel of a stream only after the one before it has finished.
   </details>

2. Why can the engine skip the output layer for most prompt tokens, but not the layers before it?
   <details><summary>Answer</summary>

   The scores only serve to choose the next token, and in a prompt it is known. The layers also change the state, and all later tokens need that.
   </details>

3. Why is a snapshot needed to go back to an earlier point? Would it not be enough to set the position back?
   <details><summary>Answer</summary>

   For the KV cache, yes: later entries are ignored and then overwritten. But DeltaNet's memory is changed as a whole by every token, and the earlier version no longer exists.
   </details>

4. The caller stops the reply after a token. Is this token in the state?
   <details><summary>Answer</summary>

   Yes. It is added before the caller gets it. What the caller has seen and what the model remembers are therefore always the same.
   </details>

5. The matrix with 1,024 rows is 12 times smaller than the one with 12,288 rows. Why does it take the same time?
   <details><summary>Answer</summary>

   Every row has its own thread, and all rows are equally long. So each thread has the same amount of work, and the GPU has room for all 12,288 at once. With 1,024 rows, most of it is idle. (Only the matrix with 48 rows is faster, 0.10 ms. It does not even fill one block of 256 threads, so its threads probably disturb each other less.)
   </details>

6. The gaps are only 2.3% of the time. Why will they matter later?
   <details><summary>Answer</summary>

   Faster kernels do not make the gaps shorter. The 4.9 ms stay, while the total gets smaller, so their share grows.
   </details>

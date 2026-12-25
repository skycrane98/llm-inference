# Step 02: Benchmark harness and memory bandwidth

**Task:** 02 · **PR:** [#6](https://github.com/skycrane98/llm-inference/pull/6) · **Previous step:** [01, project skeleton](01-scaffold.md)

This step was built after [step 05](05-reference-deltanet.md), so the PyTorch model already exists.

## In short

This step adds the tools that measure every later version of the engine in the same way. It also measures how fast this laptop's GPU can really read its memory: about 96% of the 896 GB/s that the hardware could reach in theory.

## The problem

The goal of this project is speed, so its results are numbers such as "46 tokens per second". A number like that is easy to get wrong. A laptop slows down when it gets warm, on battery, or when another program uses the GPU. A result from last month may come from code that no longer exists.

There is also a question behind every number: is it good? For language models, memory answers it. To write one token, the engine must read almost all of the model's weights once. How fast the GPU can read is therefore a ceiling for the engine. Until now we only knew the theoretical ceiling, from the data sheet.

## The idea

### Bandwidth is the ceiling

**Bandwidth** is the amount of data that can be moved per second. The theoretical value follows from two properties of the memory:

```
14,001 MHz × 2 transfers per tick × 256 lines ÷ 8 bits per byte = 896 GB/s
```

An engine that reads 14.4 GB per token can then never write more than 896 ÷ 14.4 = 62 tokens per second, however good its code is. **Bandwidth use** says how close it gets. For example, 40 tokens per second are 40 × 14.4 = 576 GB/s:

| Compared with | Calculation | Bandwidth use |
|---|---|---|
| Theoretical, 896 GB/s | 576 ÷ 896 | 64% |
| Measured, 858 GB/s in the trial | 576 ÷ 858 | 67% |

Every result stores both. Our headline numbers use the measured value, because it says how much a better engine could still gain on this machine.

### Measuring a ceiling

The test program does nothing except reading memory, or copying it from one place to another. Three things could make its result wrong:

- **The cache.** The GPU keeps recently used data in a small, very fast memory on the chip. A small buffer fits into it, and then we measure the cache.
- **The compiler.** It removes work whose result nobody uses. A kernel that only reads would become an empty one.
- **Skipped data.** A mistake in an index could leave out half of the buffer and look twice as fast.

The test therefore uses a 4 GiB buffer, and adds up everything it reads. The sum is compared with the known correct one, so a kernel that skips data stops with an error.

### Repeating and recording

One measurement says little. The harness first does a **warm-up** run and throws it away, because the first run includes one-time work and starts at low clock speeds. Then it measures at least 5 runs. It reports the **median**, which is the middle value: one disturbed run hardly changes it. The smallest and largest values show the spread.

During the runs, a second thread reads the GPU's clocks, temperature and power every 0.05 s. If a result looks strange later, these numbers often tell why.

## Code walkthrough

**1. [`bandwidth.cu`](../../cpp/kernels/bandwidth/bandwidth.cu): the kernels.** Each block of 256 threads handles 1 MiB. `element` decides which 16 bytes a thread takes in each step: in one step, all threads of a block together cover 4 KiB without gaps. `fill_kernel` writes each word's own position into it, which is why the correct sum is known in advance. The sum has 64 bits, for a reason explained [below](#is-our-test-itself-right). `time_passes` waits for the GPU before it starts and before it stops the clock. Without this it would only measure how fast the CPU can start kernels.

**2. [`module.cpp`](../../cpp/bindings/module.cpp): the connection to Python.** `bandwidth_seconds` returns only the time, and raises an error if the sum is wrong. It releases Python's global lock while the GPU works, so that the sensor thread can run.

**3. [`machine.py`](../../python/llm_inference/bench/machine.py): the sensors and the computer.** `GpuMonitor` is used in a `with` block around each measured run. Energy comes from a counter in the driver, read before and after the run. `describe_machine` records the GPU, its driver, the power settings and the theoretical bandwidth.

**4. [`results.py`](../../python/llm_inference/bench/results.py): the file format.** Each result is one JSON file. The classes describe its fields, and their `__post_init__` functions contain the rules. They run when a result is created **and** when it is read, so a file edited by hand is checked too. A file is rejected if

- a field is missing, unknown or has the wrong type,
- the laptop was on battery, or there are fewer than 5 runs,
- a summary does not fit its runs,
- or a speed is above the theoretical bandwidth. That is impossible, so something was counted wrongly.

A library could check the types, but not the last three rules, and it would be one more dependency.

**5. [`runner.py`](../../python/llm_inference/bench/runner.py): the measuring loop.** `measure_engine` works with every engine that follows the interface from step 01. The clock is here and not in the engines, so that all are timed the same way. Stop tokens are ignored, so each run generates the same number of tokens.

**6. [`prompts.py`](../../python/llm_inference/bench/prompts.py): the prompts.** The two texts in [`benchmarks/prompts`](../../benchmarks/prompts) were written for this project. They are repeated and cut to the exact length, for example 32,768 tokens.

**7. [`chart.py`](../../python/llm_inference/bench/chart.py): the chart.** It writes an SVG file, which is text, so no plotting library is needed. It shows the newest result of each step, engine version and weight format, and refuses to compare results with different models or lengths.

**8. [`tests/bench`](../../tests/bench): the tests.** Most use a fake engine and fake sensors, so they also run without a GPU.

## How the choices were made

### The buffer size

The command `sizes` reads buffers of different sizes. From the trial:

| Buffer | Read speed |
|---|---|
| 16 MiB | 1,084 GB/s |
| 32 MiB | 1,866 GB/s |
| 64 MiB | 2,064 GB/s |
| 128 MiB | 845 GB/s |
| 256 MiB | 856 GB/s |
| 512 MiB | 850 GB/s |
| 1 GiB | 861 GB/s |
| 4 GiB | 863 GB/s |
| 8 GiB | 864 GB/s |

Up to 64 MiB the result is **above** what the memory can do, so it must come from the cache. From 128 MiB on it hardly changes. 4 GiB is far away from the cache, and leaves room for the two buffers of the copy test. (16 MiB is slower than 64 MiB probably because it gives work to only 16 blocks, too few to fill the GPU.)

### The other choices

| Choice | Reason |
|---|---|
| About 2 s per run | The driver updates its energy counter every 0.1 s (measured). In 2 s, that is an error of at most about 5%. |
| Read speed as "measured bandwidth" | Writing a token mostly reads weights. The copy speed is lower, so bandwidth use could look better than it is. |
| A copy counts twice | Every byte is read once and written once, and both use the memory. |

### Is our test itself right?

PyTorch can do the same work with its own code. The script [`compare_with_pytorch.py`](../../tests/bench/compare_with_pytorch.py) runs both, one after the other:

| | Our kernel | PyTorch | Difference |
|---|---|---|---|
| Read (PyTorch: sum of 1 billion numbers) | 853.1 GB/s | 864.0 GB/s | 1.3% |
| Copy | 769.4 GB/s | 778.4 GB/s | 1.2% |

Two independent programs agree, so the numbers describe the memory and not a mistake in our kernel.

The checksum has to be tested too: does it notice a broken kernel? We put two mistakes into `element` on purpose and ran the read and copy tests:

| Mistake | Sum with 32 bits | Sum with 64 bits |
|---|---|---|
| Every block reads the first 1 MiB | not noticed at any size | noticed from 3 MiB on |
| Every thread repeats its first step | not noticed at 256 MiB and 4 GiB (calculated, not run) | noticed at every size |

(With 1 MiB there is only one block, so the first mistake changes nothing.)

Our first version used 32 bits. A 32-bit sum only keeps the remainder after dividing by 2^32, and the sums of two 1 MiB pieces differ by a multiple of 2^32. All pieces therefore looked the same. A kernel that reads one piece again and again would have measured the cache and passed the check. With 64 bits nothing is cut off.

The larger sum costs almost nothing. In 12 alternating runs each, the median was 844.3 GB/s with 32 bits and 841.8 GB/s with 64 bits (0.3% less), and the ranges overlap. The other trial numbers on this page were measured with the 32-bit version.

## Run it yourself

You need the finished setup from [step 01](01-scaffold.md). Before you start:

- Plug the laptop in, and choose the power mode you want to use for all later measurements.
- Close programs that use the GPU, such as games, video players and VPN apps. `nvidia-smi` lists them.

### 1. Build and test

```powershell
uv run python tools/build.py
```

```powershell
uv run python tools/gpu_lock.py acquire --task 02
```

```powershell
uv run pytest tests/bench
```

Expected: `52 passed`, in a few seconds.

### 2. See the cache

```powershell
uv run python -m llm_inference.bench sizes --task 02
```

This takes about 10 seconds. Expected: a table like the one above, with a sudden drop after 64 MiB.

### 3. Measure the bandwidth

Replace `NAME` with the name of your power mode, for example `Performance`:

```powershell
uv run python -m llm_inference.bench bandwidth --task 02 --power-mode "NAME"
```

This takes about 30 seconds. The output looks like this:

```
Memory of the NVIDIA GeForce RTX 5090 Laptop GPU: 896 GB/s theoretical
read: median 857.6 GB/s (95.7%), 851.4 to 860.0 in 5 runs
  GPU 2475 MHz, memory 14001 MHz, 53 °C at most, 157 W
copy: median 768.9 GB/s (85.8%), 768.8 to 769.9 in 5 runs
  GPU 2476 MHz, memory 14001 MHz, 57 °C at most, 154 W
Result written: ...\results\02-bandwidth-20261224-203143.json
```

The memory clock should be 14001 MHz, or 14101 MHz in the laptop's Turbo mode ([why this matters](#the-memory-clock-in-turbo-mode)). Commit the new file in `results/`: every later result refers to it.

To repeat the comparison with PyTorch, in about 30 seconds:

```powershell
uv run python tests/bench/compare_with_pytorch.py
```

### 4. Try the engine benchmark (optional)

The fake engine shows that the runner works. Its speed means nothing, so the result goes into the ignored folder `build/`:

```powershell
uv run python -m llm_inference.bench engine --task 02 --power-mode "NAME" --backend fake --output build/trial
```

With the 0.8B model from [step 04](04-reference-attention.md#run-it-yourself), in about 45 seconds:

```powershell
uv run python -m llm_inference.bench engine --task 02 --power-mode "NAME" --backend reference --model Qwen3.5-0.8B --output build/trial
```

```powershell
uv run python -m llm_inference.bench chart --model Qwen3.5-0.8B --results build/trial --output build/trial/speed.svg
```

Open `build/trial/speed.svg` in a browser. It has one bar for now. Later steps add theirs.

### 5. Release the GPU

```powershell
uv run python tools/gpu_lock.py release --task 02
```

| If you see | Do this |
|---|---|
| `Take the GPU first` | Run the `acquire` command from part 1 |
| `plug the laptop in` | Connect the power supply. Results on battery are not accepted |
| `has no attribute 'read_seconds'` | The build is older than this step: run `tools/build.py` again |
| A median below about 800 GB/s for reading | Look for other programs on the GPU, and check the memory clock in the output |

## Record your results

| Measurement | Agent's trial | Official |
|---|---|---|
| Read, median | 857.6 GB/s (95.7%) | 869.8 GB/s (97.1%) |
| Read, range | 851.4 to 860.0 GB/s | 869.7 to 870.1 GB/s |
| Copy, median | 768.9 GB/s (85.8%) | 775.6 GB/s (86.6%) |
| Copy, range | 768.8 to 769.9 GB/s | 775.1 to 776.5 GB/s |
| Power mode | not recorded | Turbo |

The numbers come from part 3, and the file to commit is the one it writes to `results/`. All later official measurements use Turbo too, so that they can be compared.

### The memory clock in Turbo mode

In the official run, the memory ran at 14101 MHz, 100 MHz faster than in the trial. The harness does not know this. It calculates the theoretical bandwidth from the maximum clock that the driver reports, and the driver still reports 14001 MHz in Turbo mode. The percentages in the table are therefore slightly too high:

| Theoretical bandwidth | Read | Copy |
|---|---|---|
| 896 GB/s, at 14001 MHz (used by the harness) | 97.1% | 86.6% |
| 902 GB/s, at 14101 MHz (the real clock) | 96.4% | 85.9% |

The measured speeds in GB/s are not affected. Our headline numbers compare with the measured speed, so they are not affected either.

## What we learned

- **Reading reaches about 96% of the theoretical speed.** Memory chips regularly pause to refresh their contents, so 100% is not possible. The ceiling for our engine is therefore about 4% lower than the data sheet suggests.
- **Copying reaches only about 86%.** A likely reason is that the memory lines are shared by both directions, and switching between reading and writing costs time. We did not measure this separately. It matters later, because the DeltaNet layers read **and** write their memory for every token.
- **The PyTorch model is far from its ceiling.** In the trial, the 0.8B wrote 41 tokens per second at an average of 95 W, while the bandwidth test used 157 W. The GPU was not working at its limit.
- **Bytes per token are not filled in yet.** The engine interface does not report them, so engine results have no bandwidth use for now. The step that measures the INT4 model adds them.

## Check your understanding

1. Why does memory bandwidth limit the speed of a language model, and not the number of calculations?
   <details><summary>Answer</summary>

   For each token, almost all weights are read once, but only two calculations are done with each: one multiplication and one addition. The GPU can calculate much faster than it can load the numbers, so it waits for the memory.
   </details>

2. A test with a 32 MiB buffer shows 1,866 GB/s. Is the data sheet wrong?
   <details><summary>Answer</summary>

   No. The buffer fits into the GPU's cache, so after the first pass the data no longer comes from the memory chips. The test measures the cache.
   </details>

3. Why does the read kernel add up all the numbers?
   <details><summary>Answer</summary>

   For two reasons. The compiler removes loads whose result is never used. And the sum shows whether every word was really read: a kernel that skips data would look faster than it is.
   </details>

4. Why the median and not the average?
   <details><summary>Answer</summary>

   If one of five runs is disturbed, for example by a Windows update, the average moves noticeably. The median stays almost the same. The minimum still shows that something happened.
   </details>

5. What could go wrong if the clock is stopped without waiting for the GPU?
   <details><summary>Answer</summary>

   Starting a kernel returns immediately, while the GPU still works. The measured time would only be the time to start the kernels, and the speed would look far too high.
   </details>

6. Why does the harness reject a result above the theoretical bandwidth, and not just warn?
   <details><summary>Answer</summary>

   No program can be faster than the hardware. Such a result proves that something was measured or counted wrongly, for example bytes that came from the cache. A warning could be overlooked, and the wrong number could end up in a chart.
   </details>

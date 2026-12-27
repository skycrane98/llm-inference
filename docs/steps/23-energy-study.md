# Step 23: Speed and energy

**Task:** 23 · **PR:** [#32](https://github.com/skycrane98/llm-inference/pull/32) · **Previous step:** [22, The energy of a request](22-energy-metrics.md)

## In short

A GPU at full speed is not economical. With its clock limited to 1,800 MHz, our engine keeps about **87% of its speed and needs about 85% of the energy** for each token. A limit far below 1,650 MHz makes no sense: the engine becomes slower and needs more energy again.

## The problem

At full speed, the GPU uses 171 W and writes 41.7 tokens per second. That is 4.23 joules per token. Can we save energy without losing much speed?

## The idea

### Why a lower clock can save energy

The **clock** says how many steps a chip does per second. For a higher clock, the chip also needs a higher voltage. The power grows with the clock and with the square of the voltage. So the last few percent of speed are the most expensive ones.

Our engine has a second reason. For each token, it reads 14.7 GB of weights from the GPU's memory. The memory has its own clock. If only the calculating part becomes slower, the memory is still as fast as before.

### Why a very low clock wastes energy

A part of the power does not depend on the GPU clock: the memory, for example, still runs at full speed. The slower the engine is, the longer this part is needed for each token.

An example with invented numbers. 60 W are always needed, and the rest depends on the clock:

| | Fast | Medium | Slow |
|---|---|---|---|
| Always needed | 60 W | 60 W | 60 W |
| Depends on the clock | 110 W | 50 W | 15 W |
| Tokens per second | 40 | 34 | 17 |
| Joules per token | 170 ÷ 40 = 4.25 | 110 ÷ 34 = 3.24 | 75 ÷ 17 = 4.41 |

So there is a best point somewhere in the middle. This step looks for it.

## Code walkthrough

**1. [`sweep.py`](../../benchmarks/energy/sweep.py)** measures with ten limits between 700 and 2,100 MHz. For each one, it starts the normal benchmark. Three things make the comparison fair:

- **Mixed order.** The GPU gets warmer with time. If we went from high to low, warmth and clock would change together, and we could not tell them apart.
- **No limit at the start and at the end.** If both results are the same, nothing else has changed in between.
- **A test before.** Not every laptop obeys a limit. The script first looks at the clock under load, without a limit and with one.

The limit belongs to the driver, not to the script. If the script crashed, the GPU would stay slow until the next restart. So there are two ways back:

- `finally` removes the limit after an error and after Ctrl+C.
- `start_guard` starts a second process that only waits until the first one is gone. It removes the limit even if the window is closed or the script is killed. A `finally` block does not run then. It also stops the running benchmark. Otherwise, that would go on without the limit, and save a result with the wrong name.

**2. [`chart.py`](../../benchmarks/energy/chart.py)** reads the files in `results/`, and creates the chart and the tables below.

## Run it yourself

You need the converted 27B from [step 06](06-int4-weights.md#run-it-yourself). Connect the power supply, set the laptop to Turbo, and close other programs that use the GPU.

### 1. Try it without changing anything

```powershell
uv run python tools/gpu_lock.py acquire --task 23
```

```powershell
uv run python benchmarks/energy/sweep.py --dry-run --power-mode "Turbo" --limits 1500 --output build/trial
```

Expected: three measurements in about two and a half minutes, all with about the same speed. The clock at the start is the same twice, because a dry run sets no limit.

### 2. The clock limits

Changing the limit needs administrator rights. Open **Terminal (Admin)**, go to the project folder, and run:

```powershell
uv run python benchmarks/energy/sweep.py --power-mode "Turbo"
```

Expected: 12 results in about 13 minutes. The last line must show about the same clock as the first line without a limit. This means that the limit is gone. Ours was 2,857 MHz.

### 3. The power modes

Switch the mode in the app of the laptop's maker. Then measure, with the name of the mode:

```powershell
uv run python -m llm_inference.bench engine --task 23 --power-mode "Performance" --backend cuda --model Qwen3.8-27B-INT4
```

### 4. The chart

```powershell
uv run python tools/gpu_lock.py release --task 23
```

```powershell
uv run python benchmarks/energy/chart.py
```

This uses all results of this step, ours and yours. On another computer, first save yours in an own folder with `--output`, and give that folder to the chart with `--results`.

| If you see | Do this |
|---|---|
| `Start this in a terminal with administrator rights` | Use Terminal (Admin), or add `--dry-run` |
| `This GPU does not obey the limit` | The laptop does not allow it. Only the power modes are left |
| The GPU stays slow after an interrupted run | Run `nvidia-smi --reset-gpu-clocks` as administrator, or restart the laptop |

## Results

![Joules per generated token and speed, with different clock limits and power modes](23-energy.svg)

The thin vertical lines show the smallest and the largest value of all runs. Most are so short that the dot hides them. The axes do not start at 0.

Qwen3.8-27B INT4, 128 prompt tokens, 256 generated tokens. The values are the median of five runs, and of ten runs without a limit. The energy includes the prompt. The files are `results/23-*.json`.

| Setting | GPU clock | Power | Tokens per second | Joules per token |
|---|---|---|---|---|
| Turbo, no limit | 2,127 MHz | 171 W | 41.7 | 4.23 |
| At most 2,100 MHz | 1,909 MHz | 148 W | 39.7 (95.3%) | 3.88 (91.6%) |
| At most 1,950 MHz | 1,788 MHz | 135 W | 38.0 (91.2%) | 3.71 (87.8%) |
| **At most 1,800 MHz** | 1,668 MHz | 125 W | **36.2 (86.9%)** | **3.57 (84.5%)** |
| At most 1,650 MHz | 1,538 MHz | 115 W | 34.0 (81.7%) | 3.51 (83.0%) |
| At most 1,500 MHz | 1,230 MHz | 101 W | 29.1 (69.9%) | 3.60 (85.0%) |
| At most 1,350 MHz | 1,096 MHz | 95 W | 26.3 (63.2%) | 3.73 (88.3%) |
| At most 1,200 MHz | 943 MHz | 88 W | 23.3 (56.0%) | 3.91 (92.5%) |
| At most 1,050 MHz | 908 MHz | 84 W | 21.4 (51.4%) | 4.05 (95.8%) |
| At most 900 MHz | 798 MHz | 79 W | 19.7 (47.3%) | 4.18 (98.8%) |
| At most 700 MHz | 649 MHz | 74 W | 17.7 (42.4%) | 4.37 (103.2%) |
| Performance mode | 1,995 MHz | 157 W | 39.9 (95.8%) | 4.04 (95.4%) |
| Silent mode | 2,238 MHz | 148 W | 36.5 (87.5%) | 4.17 (98.6%) |

The two measurements without a limit, before and after all others, gave 41.7 and 41.6 tokens per second, and 4.20 and 4.27 joules. So differences below about 2% mean nothing here. One reason is the energy counter: it moves in steps of 0.1 seconds, which is 1.6% of a run at full power.

That is why we cannot say exactly where the lowest point is. The smallest value belongs to the limit of 1,650 MHz, but 1,800 MHz is within these 2%. From 1,350 MHz down, the energy clearly rises again.

### Prompts suffer more

| Setting | Prompt tokens per second |
|---|---|
| Turbo, no limit | 645 |
| At most 1,800 MHz | 473 (73%) |
| At most 1,650 MHz | 436 (68%) |
| At most 1,200 MHz | 308 (48%) |
| Performance mode | 616 (95%) |
| Silent mode | 609 (94%) |

Reading a prompt uses each weight for up to 512 tokens at once. So it needs much calculation and little memory traffic, and its speed follows the GPU clock. So for long prompts with short answers, a limit costs much speed. We did not measure how much energy it saves there.

### Which setting to use

- **For long answers:** a limit of 1,800 MHz. It needs administrator rights, and a restart removes it: `nvidia-smi --lock-gpu-clocks=180,1800`.
- **Without administrator rights:** Performance mode. It costs 4% of the speed and saves 5% of the energy.
- **Not Silent mode:** it writes about as fast as the limit of 1,800 MHz, but needs 17% more energy per token.

## What we learned

- **Two ways to the same speed.** Silent mode lowers the clock of the memory by 20%, from 14,000 to 11,200 MHz, and the GPU clock stays high. The limit of 1,800 MHz lowers the clock of the GPU by 22%, and the memory stays fast. Both cost 13% of the speed. But Silent mode uses 148 W, and the limit 125 W. For this engine, slowing down the GPU saves more than slowing down the memory. The likely reason is the voltage, which we cannot see.
- **Generating is limited by both clocks.** We first wrote that it depends mostly on the memory. These numbers say otherwise: 20% less of one or the other costs about the same.
- **The real clock is lower than the limit.** With a limit of 1,500 MHz, the GPU ran at 1,230 MHz on average. In the script's first test, which only reads memory, a limit of 1,200 MHz gave 1,177 MHz. We do not know why the engine stays further below. The table has both numbers.
- **The saving is real but moderate.** At the best point, a token still needs about 83% of the energy. Making the engine itself faster helped much more: [in step 12](../../results/12-cuda-Qwen3.8-27B-INT4-int4-128-20261226-111416.json), the same work needed 42.3 joules per token. Now it is a tenth of that, without any limit. This includes the prompt, which took a third of the time then, and 3% now.
- **Not measured:** the energy of the whole laptop, its noise, other models and longer prompts. NVML sees only the GPU.

## Check your understanding

<details>
<summary>1. Why does the energy per token have a lowest point?</summary>

At a high clock, the chip needs a high voltage, and each step costs much energy. At a low clock, each token takes long, and the power that is always needed adds up. The best point is in between.
</details>

<details>
<summary>2. The clock went down by 22%, but the speed only by 13%. Why?</summary>

Only a part of the time depends on the GPU clock. The rest does not become longer, for example waiting for the memory, which has its own clock.
</details>

<details>
<summary>3. Why did we measure the limits in a mixed order?</summary>

Other things change during the 13 minutes, for example the temperature. In a sorted order, such a change would look like an effect of the clock.
</details>

<details>
<summary>4. Why is <code>finally</code> not enough to restore the clock?</summary>

If the process is killed or its window is closed, Python does not run any more code. The limit is stored in the driver and would stay. So a second process waits for the end of the first one.
</details>

<details>
<summary>5. Why is Silent mode worse than a clock limit with the same speed?</summary>

Both cost 13% of the speed. Silent mode slows down the memory and leaves the GPU clock high, and the GPU uses 148 W. The limit slows down the GPU itself, and it uses only 125 W.
</details>

# Step 22: The energy of a request, and `/metrics`

**Task:** 22 · **PR:** [#31](https://github.com/skycrane98/llm-inference/pull/31) · **Previous step:** [21, OpenAI's chat API](21-openai-api.md)

## In short

Every reply of the server now says how much energy the GPU used for it. A new page, `/metrics`, adds up tokens, time and energy over all requests. With the 27B, one generated token needs about 4.4 joules.

## The problem

Our goal is speed, but on a laptop energy matters too. It becomes heat and noise, and empties the battery. The benchmark already measures joules, but only for its own fixed prompts. The server should show them for each real request.

That sounds simple, because the GPU has an energy counter. But can we trust it for a request of one second?

## The idea

### Joules and watts

A **watt** is one joule per second. If the GPU uses 170 W for 5 seconds, that is 170 × 5 = 850 joules. If it wrote 200 tokens in this time, each token needed 850 ÷ 200 = 4.25 joules.

An idle GPU also uses power, here 8 W. In 5 seconds, that is 40 joules that would have been used without the request too. We report both: 850 joules in total and 810 **above idle**.

### Two ways to measure

| | Energy counter | Power sensor |
|---|---|---|
| What it returns | All joules since the driver started | Watts at this moment |
| How to use it | Read it before and after, and subtract | Read it often, and multiply with the time |
| Changes every | 0.1 s | About 0.5 s |
| Delay | Small | About 0.45 s, see [Results](#results) |

We compared both. That showed two surprises:

**The counter counts too much if you read it while the GPU is idle.** We read it several times during 3 seconds in which the GPU did nothing. The power sensor said 8 W all the time:

| Reads of the counter in 3 s | Power that follows from the counter |
|---|---|
| 2 | 12 W |
| 13 | 49 W |
| 100 | 151 W |

A GPU that really used 151 W would get warm, but it stayed at 38 °C in a similar test. So the reading itself makes the counter wrong. We do not know why. While the GPU works, this does not happen.

**The power sensor is too slow for short requests.** A request of 0.6 seconds is over before the sensor shows it.

So each method is good where the other one is bad. We use the counter for requests, and the power sensor for the idle power.

### How long must a request be?

The counter changes every 0.1 seconds. At 170 W, this is a step of 17 joules. So a measurement can be wrong by about one step. For 100 joules (0.6 seconds) that is 17%, and for 850 joules (5 seconds) it is 2%.

**Rule: trust the energy of requests that take at least 1.5 seconds. For them, the two methods differ by up to 10%.** Shorter ones, and short phases such as the prompt in 0.2 seconds, are only a rough estimate. In a sum over many requests, the error of the 0.1-second steps becomes smaller, because it goes in both directions.

This comparison cannot find an error that both sensors share. For that, we would need a separate power meter.

## Code walkthrough

**1. [`gpu.py`](../../python/llm_inference/energy/gpu.py)** reads the sensors through NVML, the library of NVIDIA's driver. If NVML or one sensor is missing, it returns `None` instead of an error. `measure_idle_watts` runs before the model is loaded. A loaded model hardly changes the idle power: in a trial, the sensor showed 8 W before loading, and 8 to 9 W from 6 seconds after it.

**2. [`meter.py`](../../python/llm_inference/energy/meter.py)** reads the clock and the counter three times: at the start, when the prompt is done, and at the end. The differences are the two phases. It never reads the counter between requests, because of the first surprise.

**3. [`metrics.py`](../../python/llm_inference/server/metrics.py)** adds everything up and writes it as text for **Prometheus**, a common program that collects such numbers from servers. The format is one number per line:

```
# HELP llm_tokens_total Tokens that the engine processed.
# TYPE llm_tokens_total counter
llm_tokens_total{phase="prompt"} 26
llm_tokens_total{phase="generation"} 203
```

Counters only grow. To get a speed, Prometheus divides the growth of the tokens by the growth of the seconds. A **histogram** counts how many requests took at most 0.1 s, 0.25 s and so on. This shows slow requests, which an average would hide.

A library for this format exists. We wrote it ourselves because it is short, and saves a dependency.

**4. [`chat.py`](../../python/llm_inference/server/chat.py)** measures around the engine. A `finally` block adds every request to the metrics, even if the client left or the engine failed. The GPU used energy for these, too.

**5. [`app.py`](../../python/llm_inference/server/app.py)** puts the energy into the reply, next to `usage`:

```json
"energy": {
  "prompt_joules": 44.485,
  "generation_joules": 841.001,
  "total_joules": 885.486,
  "above_idle_joules": 842.874,
  "joules_per_token": 4.362
}
```

OpenAI's API does not have this field, and its official client accepts it. While streaming, the last event has it. `joules_per_token` divides the energy of the whole request, with the prompt, by the generated tokens. The benchmark does the same. Without NVML, the field is missing.

### What the numbers do not include

- Only the GPU is measured. The processor, the screen and the losses of the power supply are not.
- The counter belongs to the whole GPU. If another program uses it at the same time, its energy is counted too.

## Run it yourself

### 1. Test

```powershell
uv run pytest tests/server tests/energy -m "not gpu"
```

Expected: `98 passed` in about 20 seconds.

### 2. Compare `/metrics` before and after a request

You need the converted 27B from [step 06](06-int4-weights.md#run-it-yourself). Nothing else should use the GPU.

```powershell
uv run python -m llm_inference.server --backend cuda --model Qwen3.8-27B-INT4
```

In a second terminal, look at the numbers, send a request, and look again:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/metrics
```

```powershell
uv run python -m llm_inference.server.example "Explain in about 150 words how a refrigerator works." --no-thinking
```

```powershell
Invoke-RestMethod http://127.0.0.1:8000/metrics
```

Expected: the script prints the energy of the reply. In the second list, the tokens, seconds and joules have grown by the same numbers.

With `--backend fake`, the page works too, but without energy: the fake engine does not use the GPU.

### 3. Compare the counter with the power sensor

Stop the server first with Ctrl+C.

```powershell
uv run python tools/gpu_lock.py acquire --task 22
```

```powershell
uv run python tests/energy/measure_counter.py
```

```powershell
uv run python tools/gpu_lock.py release --task 22
```

Expected: the tables below after about a minute.

| If you see | Do this |
|---|---|
| `The GPU's energy counter is not available` when the server starts | The NVIDIA driver is missing, or the GPU has no such counter. Everything except the energy works |
| `llm_gpu_idle_power_watts` far above 8 | The GPU was busy when the server started. After work, ours needed about 6 seconds to get back to 8 W. Start the server again |

## Results

From `tests/energy/measure_counter.py` with the 27B, each line is one request:

| Prompt | Generated | Seconds | Counter | Power sensor | Difference |
|---|---|---|---|---|---|
| 30 | 20 | 0.62 | 106 J | 105 J | +1.5% |
| 30 | 20 | 0.70 | 114 J | 101 J | +12.6% |
| 30 | 20 | 0.68 | 112 J | 77 J | +45.3% |
| 100 | 60 | 1.60 | 270 J | 263 J | +2.9% |
| 100 | 60 | 1.60 | 267 J | 259 J | +2.9% |
| 100 | 60 | 1.60 | 266 J | 256 J | +4.1% |
| 100 | 150 | 3.74 | 642 J | 611 J | +5.1% |
| 100 | 150 | 3.75 | 635 J | 625 J | +1.6% |
| 100 | 150 | 3.83 | 643 J | 662 J | −2.9% |
| 4,096 | 30 | 5.94 | 1,035 J | 974 J | +6.3% |
| 4,096 | 30 | 5.93 | 1,027 J | 980 J | +4.8% |
| 100 | 400 | 9.78 | 1,664 J | 1,668 J | −0.2% |

- The counter changes every 100 ms.
- From 1.6 seconds on, the difference is at most 6.3%. In an earlier trial with a similar script it was at most 9%.
- All requests from 1.6 seconds on together: 6,449 J by the counter, 6,298 J by the sensor. That is 2.4% more, so there may be a small constant difference between the methods.
- The sensor is late, so the script compares a request with the sensor's values 0.45 seconds later. We chose this delay in the earlier trial, because the methods agreed best with it. So the difference looks a little smaller than with a delay from another source.
- For the three short requests, the difference is up to 45%. This is mostly the slow sensor: the counter gives 106 to 114 joules each time, the sensor 77 to 105.
- By the counter, the GPU uses 163 to 174 W in every request, short or long.

The reply about the refrigerator, measured once through the server:

| | |
|---|---|
| Generated tokens | 203 at 41.7 tokens per second |
| Energy | 885 J, of which 843 J above idle |
| Energy per generated token | 4.4 J |

In the [benchmark of step 20](../../results/20-cuda-Qwen3.8-27B-INT4-int4-128-20261226-160928.json), a token needs 4.27 joules, with a prompt of 128 and 256 generated tokens.

## What we learned

- **Measuring can change the result.** Our first test read the counter 50 times per second. It showed 160 W for an idle GPU. Only the comparison with a second sensor made us suspicious.
- **Even a "current" value can be old.** The driver has a reading named "instant power". It shows a new value only about every half second, and it is late too.
- **Almost all energy is for real work.** The idle power is only about 5% of a request. So a faster engine at the same power also saves energy: each token needs less time at 170 W.

## Check your understanding

<details>
<summary>1. A request takes 4 seconds at 170 W and writes 160 tokens. How much energy does each token need?</summary>

170 W × 4 s = 680 J, and 680 ÷ 160 = 4.25 J per token.
</details>

<details>
<summary>2. Why not use the power sensor for requests?</summary>

It shows a new value only about every 0.5 seconds, and late. A request of 0.7 seconds can be over before the sensor notices it.
</details>

<details>
<summary>3. Why not use the counter for the idle power?</summary>

Each read while the GPU is idle adds joules that were not used. The more often we read, the higher the result.
</details>

<details>
<summary>4. Why do cancelled requests count in the metrics?</summary>

The GPU worked for them and used energy. If they were missing, the totals would be too low.
</details>

<details>
<summary>5. Why does <code>/metrics</code> offer seconds and tokens, and not only a speed?</summary>

A speed cannot be added up. From two totals, any program can calculate the average speed over any time it wants: the growth of the tokens divided by the growth of the seconds.
</details>

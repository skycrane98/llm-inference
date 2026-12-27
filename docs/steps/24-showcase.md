# Step 24: Results page and README

**Task:** 24 · **PR:** [#33](https://github.com/skycrane98/llm-inference/pull/33) · **Previous step:** [23, Speed and energy](23-energy-study.md)

## In short

The project now has a [README](../../README.md) and a [results page](https://skycrane98.github.io/llm-inference/) with interactive charts. Both also explain how to run the engine every day. A small script writes all their results from the files in `results/`, so nobody has to type a number.

## The problem

The results were spread over more than 20 guides. A visitor could not see in two minutes what the engine can do, how it got there, and where it is still slow.

Numbers on a page have a second problem: they become outdated. Someone measures again, updates one place and forgets another. Then nobody knows which number is right.

## The idea

### One source for every number

The measurements are already in `results/`, one file for each. The page is only another view of them:

```
results/*.json  →  site/build.py  →  site/public/index.html
                                  →  site/public/speed.svg
                                  →  the results in README.md
```

An example: the page says that the engine is 8.9 times as fast as its first version. The script takes the median speed from two files, 41.74 and 4.70, and divides them. If we measure again, it uses the newest file for each version.

Every number in the bar charts is a link to its file. So a visitor can check it.

### Compare only what can be compared

The script uses a result only if it has the right model, 256 generated tokens, and was measured in the laptop's Turbo mode. The results with a limited clock from step 23 belong only to the energy chart. Otherwise, a test with a slow clock would look like a slower engine.

### Honest charts

- Bars start at 0. In the energy chart, small differences matter, so its axes do not start at 0, and the text says so.
- llama.cpp is in the same chart as our versions, also where it is much faster.
- Colors keep their meaning on the whole page. Every value also has a label, for readers who cannot tell the colors apart.

## Code walkthrough

**1. [`build.py`](../../site/build.py)** has three parts. `Results` finds the newest file for each version and prompt length. `METRICS` and `COMPARISONS` describe what the charts show. The `build_…` functions fill the page and the README. The names of the versions and their guides are in `VERSIONS`, and this is the only list that needs a new line after a new step.

**2. [`template.html`](../../site/template.html)** is the page without numbers. `{{SPEED}}` and similar names are the gaps. The script stops if a gap stays empty, or if it has a value that the page does not use.

The page needs no library and loads nothing from other servers. The bars are simple HTML boxes with a width in percent, so they fit every screen. Without JavaScript, the page shows all four views of the first chart below each other, and the energy as a table. Only the energy chart is drawn in the browser. A picture would shrink on a phone until its text is too small to read.

**3. [`pages.yml`](../../.github/workflows/pages.yml)** publishes the folder `site/public/` with GitHub Pages after each merge that changes it. It has only the rights that it needs for this.

A simpler way would be to build the page on GitHub, too. We build it on the laptop, because the visible page is then a part of each pull request and can be reviewed.

## Run it yourself

### 1. Build the page

```powershell
uv run python site/build.py
```

Expected: `Everything is up to date.`, or the names of the changed files after a new measurement.

### 2. Check that nothing is outdated

```powershell
uv run python site/build.py --check
```

This writes nothing. It ends with an error if the page or the README does not fit the files in `results/`.

### 3. Look at it

```powershell
start site/public/index.html
```

| If you see | Do this |
|---|---|
| `Not up to date: README.md` | Someone changed the results by hand, or measured again. Run part 1 |
| `the README has no place for the results` | The two comment lines around the results are missing. Get them back with git |
| `KeyError` with the name of a version | There is no result file for this version in Turbo mode |

## Results

This step measures nothing new. We checked the page in a browser:

| Check | Result |
|---|---|
| Width of a phone (375 pixels) | Everything fits, nothing scrolls sideways except the table of the energy chart |
| Dark mode | Follows the system setting |
| Keyboard only | All buttons, links and points can be reached, and show their details |
| Numbers | `site/build.py --check` finds no difference |
| Section "How to run it" | We ran each command and the Python example with the 27B, and all of them answered |

## What we learned

- **Rounding twice changes a number.** Our first version calculated the energy share from values that were already rounded for the chart. The page said 84.4%, and the guide of step 23 said 84.5%. Now the script calculates with the full numbers and rounds only at the end.
- **The newest result is not always the right one.** Step 23 added slower results on purpose. Without a rule for the power mode, the charts would have shown them as the current speed.
- **Most of the work was done early.** Three things made writing faster: reading the weights in wide blocks (3.2 times), using many threads for the norm (1.9 times), and then fewer kernels with fewer starts (1.5 times). The last four versions changed the writing speed by less than 1%. They made reading a prompt of 128 tokens 15 times as fast.
- **A number needs its conditions.** Our first page said that a clock limit keeps 87% of the speed. A review pointed out that this is true only for writing. Reading prompts keeps only 73%. Now the text says both.

## Check your understanding

<details>
<summary>1. Why does the page not calculate the numbers in the browser from the files?</summary>

It would need to load all files first, and would not work without JavaScript. The files only change when we measure, so calculating once is enough.
</details>

<details>
<summary>2. Why is the finished page stored in the repository, although a script can build it?</summary>

A pull request then shows exactly what visitors will see. Publishing also needs no Python and no GPU libraries on GitHub's machines.
</details>

<details>
<summary>3. The memory use of our engine is 71%. Can it ever reach 100%?</summary>

No. The engine also has to calculate, and some work cannot run at the same time as the reading. But llama.cpp reaches 86% on this laptop, so more is possible.
</details>

<details>
<summary>4. Why do the bar charts have a link on every number?</summary>

A chart asks for trust. With the link, everyone can look at the measurement behind it, with all runs, the clock, the temperature and the version of the driver.
</details>

<details>
<summary>5. Why are the actions in the workflow pinned to long commit numbers?</summary>

A version name such as `v5` can later point to other code. If someone took over the action, their code would run with our rights. A commit number always means the same code.
</details>

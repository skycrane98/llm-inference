# Step 01: Project skeleton and build

**Task:** 01 · **PR:** [#2](https://github.com/skycrane98/llm-inference/pull/2) (build), [#3](https://github.com/skycrane98/llm-inference/pull/3) (interface and GPU lock) · **Previous step:** none, this is the first

## In short

Python can now call a function that runs on the GPU. The kernel only adds two arrays, but it goes through every part that later kernels need: a CUDA compiler, a C++ library, a Python module, one build command and a test.

This step also adds two things that later steps share: the interface that every engine version follows, and a lock that keeps two jobs from using the GPU at the same time.

## The problem

The repository had no code. Later steps write custom CUDA kernels and compare them with a Python reference, so they need a reliable way to compile a kernel, call it from Python and test the result. It is easier to find build problems with a kernel that is too simple to be wrong.

## The idea

**A kernel** is a function that runs on the GPU. Thousands of threads run the same function at once, and each uses its own number to decide which data to handle.

**A block** is a group of threads that the GPU starts together. Here a block has 256 threads, and each thread adds one pair of numbers. Work is always started in whole blocks.

Example with 1,000 numbers:

- Blocks needed: 1,000 ÷ 256 = 3.9, rounded up to **4**.
- Threads started: 4 × 256 = **1,024**.
- Threads without work: 1,024 − 1,000 = **24**.

Those 24 threads must do nothing. Without a check they would write past the end of the array, which can silently damage other data. The kernel therefore contains `if (i < n)`.

**Bindings** are the small layer that lets Python call C++. Python and C++ store objects differently, so something must translate arguments, results and errors. This project uses [nanobind](https://github.com/wjakob/nanobind).

One call travels like this:

```
Python: _native.add(a, b)
  -> cpp/bindings/module.cpp        checks the arrays, releases Python's global lock
    -> cpp/kernels/example/add.cu   copies inputs to the GPU, starts the kernel, copies back
      -> add_kernel                 runs on the GPU, one thread per element
```

**An interface** is a list of functions that several implementations promise to provide. This project will have a PyTorch engine and a CUDA engine. The benchmark tool and the API server should not care which one they use, so both follow the same interface. A third, fake engine returns fixed tokens. It lets the other parts be tested without a GPU or a model.

**A lock** prevents two jobs from running at once. The danger is a race. Suppose two programs both check "is the lock file there?", both see "no", and both create it. Now each believes it has the GPU. The check and the creation must be one step that cannot be interrupted, and the operating system offers exactly that: "create this file, but fail if it exists".

## Code walkthrough

**1. [`add.cu`](../../cpp/kernels/example/add.cu): the kernel.** `add_kernel` works out its element number from its block and thread number, checks that it is in range, and adds. The function `add` around it manages memory. Two details matter for all later kernels:

- CUDA reports errors through return codes that are easy to ignore. `check` turns each one into an exception, which reaches Python as an error.
- `GpuBuffer` frees its GPU memory in its destructor. The simpler alternative, calling `cudaFree` at the end, would leak memory whenever a step in between fails.

Copying data to the GPU and back for every call is slow. That is fine for a build test. The real engine keeps its data on the GPU.

**2. [`module.cpp`](../../cpp/bindings/module.cpp): the bindings.** The kernel receives plain pointers and cannot see the size or type of an array. So the types here accept only one-dimensional, contiguous `float32` arrays. `noconvert()` makes a `float64` array an error. Without it, the array would be copied and converted without telling anyone, which would hide a real cost in later benchmarks.

**3. [`CMakeLists.txt`](../../CMakeLists.txt): the build.** Kernels are one library and the bindings another, so kernels never depend on Python. The GPU type is fixed to `120` (compute capability 12.0, the RTX 50 series). The alternative, `native`, looks at whichever GPU is present, so the same source could give different kernels on different machines.

**4. [`tools/build.py`](../../tools/build.py): one command.** On Windows the Microsoft compiler works only after a setup script, `vcvars64.bat`, has run in the same terminal. The build tool runs that script itself and passes on the result, so any terminal works.

**5. [`test_add_kernel.py`](../../tests/test_add_kernel.py): the test.** It uses lengths 255, 256 and 257, because mistakes in the block calculation show up around the block size. It asks for exactly equal results, not nearly equal ones: a single `float32` addition is rounded the same way on a CPU and a GPU. Later kernels add many numbers in a different order and will need a tolerance.

**6. [`api.py`](../../python/llm_inference/api.py): the engine interface.** `Engine` is a Python `Protocol`: a class counts as an engine if it has these functions, with no base class needed. The rules are in the comments, and two of them are easy to get wrong:

- Every token reported by `decode` is already part of the model's memory when `decode` returns. With greedy decoding, generating 4 tokens twice therefore gives the same text as generating 8 once.
- A stop token ends the reply. It is not reported and not added to the memory. Benchmarks can set `ignore_stop_tokens`, because they need every run to have the same length.

`snapshot` and `restore` save and reload the model's memory. They are part of the interface from the start because some layers in the target model keep a running summary of the text. Unlike a list of past tokens, a summary cannot be cut back to an earlier point, so the only way back is a saved copy.

**7. [`gpu_lock.py`](../../tools/gpu_lock.py): the GPU lock.** The lock is a file in the git directory that all worktrees of one clone share. (A worktree is a second working folder of the same repository.) `os.O_EXCL` is the "fail if it exists" option described above. Only the folder and task that took the lock can release it. A damaged lock file still counts as locked, because stopping for no reason is better than ruining a benchmark.

**8. [`test_gpu_lock.py`](../../tests/test_gpu_lock.py): the lock's tests.** One test starts 12 attempts at once from two worktrees and checks that exactly one succeeds. The tests use a temporary repository, so they never touch the real lock.

**9. [`ci.yml`](../../.github/workflows/ci.yml) and [`tools/check.py`](../../tools/check.py): automatic checks.** GitHub checks the code style and runs the CPU-only tests on every pull request. Its free machines have no GPU, so tests marked `gpu` run only on your own computer.

## Run it yourself

You need Windows 11 and an NVIDIA RTX 50 series GPU. For another NVIDIA GPU, change `CMAKE_CUDA_ARCHITECTURES` in `CMakeLists.txt`.

### 1. Install the tools

Skip any that you already have. Installers may ask for administrator rights.

```powershell
winget install --id Git.Git -e
```

```powershell
winget install --id astral-sh.uv -e
```

```powershell
winget install --id Kitware.CMake -e
```

```powershell
winget install --id Ninja-build.Ninja -e
```

```powershell
winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
```

Install the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) **after** Visual Studio. This step was tested with CUDA 13.3, Visual Studio 2022 Build Tools (compiler 14.44), CMake 4.5.2 and Ninja 1.13.2.

You do not need to install Python: `uv` downloads Python 3.12 if it is missing.

**Open a new terminal afterwards.** An open terminal does not see newly installed tools.

### 2. Get the code

```powershell
git clone https://github.com/skycrane98/llm-inference.git
```

```powershell
cd llm-inference
```

### 3. Build

```powershell
uv run python tools/build.py
```

The first run creates `.venv`, downloads the Python packages and compiles everything. Compiling takes roughly 10 seconds; the download depends on your connection. The last line should be:

```
Build finished: python/llm_inference/_native
```

| If you see | Do this |
|---|---|
| `cmake`, `ninja` or `nvcc not found on PATH` | Install the tool, then open a new terminal |
| `Visual Studio Build Tools not found`, or `without the C++ workload` | Run the Visual Studio command from part 1 |
| Strange errors after changing tools or versions | Run `uv run python tools/build.py --clean` |

### 4. Test

Take the GPU lock, so that nothing else uses the GPU:

```powershell
uv run python tools/gpu_lock.py acquire --task 01
```

Expected: `GPU lock acquired`, with the task, time and folder. `GPU is locked` means another job is using it: wait for that job to finish.

```powershell
uv run pytest
```

Expected: `27 passed`, in a few seconds. `ImportError` means that the build in part 3 did not finish.

Release the lock, even if a test failed:

```powershell
uv run python tools/gpu_lock.py release --task 01
```

To see whether the GPU is free at any time:

```powershell
uv run python tools/gpu_lock.py status
```

On a computer without an NVIDIA GPU, skip the build and the lock and run only the CPU tests. Expected: `19 passed, 8 deselected`.

```powershell
uv run pytest -m "not gpu"
```

### 5. Check the code style

```powershell
uv run python tools/check.py
```

Expected: `All checks passed!` and `files already formatted`. Add `--fix` to correct formatting automatically.

## Record your results

This step has no benchmark, only a check that the setup works from a fresh clone. Results from 2026-12-23, on an RTX 5090 Laptop GPU:

| Measurement | Result |
|---|---|
| Build from a fresh clone | Works as described |
| Tests passed | All, as expected (27) |
| Anything unclear in this guide | Nothing reported |

If you follow this guide on another machine, compare your results with these.

## What we learned

- CMake scans C++ files for C++20 modules by default. This project uses none, so scanning is switched off. That cut a full build from 36 steps to 16.
- Git Bash can put a second C++ compiler on `PATH`. The build names the Microsoft compiler explicitly, so CMake cannot pick the wrong one.

## Check your understanding

1. Why does the kernel need `if (i < n)`?
   <details><summary>Answer</summary>

   Threads start in whole blocks, so there are usually more threads than elements. The extra ones would read and write past the end of the arrays.
   </details>

2. Why does `add` call `cudaGetLastError` after starting the kernel?
   <details><summary>Answer</summary>

   Starting a kernel returns no value, so a failed start is invisible unless you ask for the last error.
   </details>

3. How does the program know the kernel has finished before it reads the result?
   <details><summary>Answer</summary>

   Kernels run asynchronously: the CPU continues straight away. The copy back to the CPU runs after the kernel in the same stream, and that copy makes the CPU wait until it is done.
   </details>

4. Why is a `float64` array rejected and not converted?
   <details><summary>Answer</summary>

   Conversion makes a hidden copy, which costs time and memory and loses precision. In a project about performance, that should be a visible choice by the caller.
   </details>

5. Why can this test demand identical results, when most GPU tests need a tolerance?
   <details><summary>Answer</summary>

   Each result comes from a single addition, and the IEEE 754 standard defines exactly how it is rounded. Differences appear when many numbers are added in a different order, because every addition rounds.
   </details>

6. Why is "check whether the lock file exists, then create it" not safe?
   <details><summary>Answer</summary>

   Another program can create the file between the two steps, and then both believe they hold the lock. `O_EXCL` makes the operating system do both in one step.
   </details>

7. What is the fake engine for?
   <details><summary>Answer</summary>

   It follows the same interface as the real engines but needs no GPU and no weights. The API server and benchmark tool can be developed and tested against it, in seconds and on any machine.
   </details>

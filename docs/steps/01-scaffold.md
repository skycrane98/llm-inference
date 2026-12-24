# Step 01: Project skeleton and build

**Task:** 01 · **PR:** [#2](https://github.com/skycrane98/llm-inference/pull/2) (build), part 2 to follow (interface and GPU lock) · **Previous step:** none, this is the first

## In short

Python can now call a function that runs on the GPU. The kernel only adds two arrays, but it goes through every part that later kernels need: a CUDA compiler, a C++ library, a Python module, one build command and a test.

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

## Code walkthrough

**1. [`add.cu`](../../cpp/kernels/example/add.cu): the kernel.** `add_kernel` works out its element number from its block and thread number, checks that it is in range, and adds. The function `add` around it manages memory. Two details matter for all later kernels:

- CUDA reports errors through return codes that are easy to ignore. `check` turns each one into an exception, which reaches Python as an error.
- `GpuBuffer` frees its GPU memory in its destructor. The simpler alternative, calling `cudaFree` at the end, would leak memory whenever a step in between fails.

Copying data to the GPU and back for every call is slow. That is fine for a build test. The real engine keeps its data on the GPU.

**2. [`module.cpp`](../../cpp/bindings/module.cpp): the bindings.** The kernel receives plain pointers and cannot see the size or type of an array. So the types here accept only one-dimensional, contiguous `float32` arrays. `noconvert()` makes a `float64` array an error. Without it, the array would be copied and converted without telling anyone, which would hide a real cost in later benchmarks.

**3. [`CMakeLists.txt`](../../CMakeLists.txt): the build.** Kernels are one library and the bindings another, so kernels never depend on Python. The GPU type is fixed to `120` (compute capability 12.0, the RTX 50 series). The alternative, `native`, looks at whichever GPU is present, so the same source could give different kernels on different machines.

**4. [`tools/build.py`](../../tools/build.py): one command.** On Windows the Microsoft compiler works only after a setup script, `vcvars64.bat`, has run in the same terminal. The build tool runs that script itself and passes on the result, so any terminal works.

**5. [`test_add_kernel.py`](../../tests/test_add_kernel.py): the test.** It uses lengths 255, 256 and 257, because mistakes in the block calculation show up around the block size. It asks for exactly equal results, not nearly equal ones: a single `float32` addition is rounded the same way on a CPU and a GPU. Later kernels add many numbers in a different order and will need a tolerance.

**6. [`ci.yml`](../../.github/workflows/ci.yml) and [`tools/check.py`](../../tools/check.py): style checks.** GitHub checks the code style of every pull request. Its free machines have no GPU, so the kernel test runs only on your own computer.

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

```powershell
uv run pytest
```

Expected: `8 passed`, in a few seconds. `ImportError` means that the build in part 3 did not finish.

### 5. Check the code style

```powershell
uv run python tools/check.py
```

Expected: `All checks passed!` and `files already formatted`. Add `--fix` to correct formatting automatically.

## Record your results

This step has no benchmark. Record whether the setup works from a fresh clone.

| Measurement | Result |
|---|---|
| Build from a fresh clone | not measured |
| Tests passed | not measured |
| Anything unclear in this guide | not measured |

Fill in the table and commit this file.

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

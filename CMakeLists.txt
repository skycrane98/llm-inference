cmake_minimum_required(VERSION 3.28)

# Compute capability 12.0 = Blackwell (RTX 50 series). Fixed rather than "native", so the same
# source always produces the same kernels. For another GPU: -DCMAKE_CUDA_ARCHITECTURES=<arch>.
set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "CUDA architectures to compile for")

project(llm_inference LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)  # we do not use C++20 modules; scanning only adds steps
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# tools/build.py passes Python_EXECUTABLE, so this finds the project's own .venv.
find_package(Python 3.12 EXACT REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE nanobind_ROOT
  COMMAND_ERROR_IS_FATAL ANY)
find_package(nanobind CONFIG REQUIRED)

# Kernels are a separate library, so they stay free of Python code.
add_library(kernels STATIC
  cpp/kernels/bandwidth/bandwidth.cu
  cpp/kernels/example/add.cu)
target_include_directories(kernels PUBLIC cpp)

nanobind_add_module(_native cpp/bindings/module.cpp)
target_link_libraries(_native PRIVATE kernels)

# Put the module inside the Python package. The package is installed in editable mode, so
# "import llm_inference._native" works right after a build, with no install step.
# The generator expression stops CMake from appending a per-configuration folder.
set_target_properties(_native PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_SOURCE_DIR}/python/llm_inference>")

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

# The engine is a separate library, so it stays free of Python code. New files are found on the next
# build (CONFIGURE_DEPENDS), so that work on different kernels never edits the same list.
file(GLOB engine_sources CONFIGURE_DEPENDS
  cpp/runtime/*.cpp
  cpp/runtime/*.cu
  cpp/kernels/*/*.cu)
find_package(CUDAToolkit REQUIRED)  # the CUDA headers for files compiled as ordinary C++
add_library(engine STATIC ${engine_sources})
target_include_directories(engine PUBLIC cpp)
target_link_libraries(engine PUBLIC CUDA::cudart_static)

nanobind_add_module(_native cpp/bindings/module.cpp cpp/bindings/runtime.cpp
  cpp/bindings/engine.cpp)
target_link_libraries(_native PRIVATE engine)

# Put the module inside the Python package. The package is installed in editable mode, so
# "import llm_inference._native" works right after a build, with no install step.
# The generator expression stops CMake from appending a per-configuration folder.
set_target_properties(_native PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_SOURCE_DIR}/python/llm_inference>")

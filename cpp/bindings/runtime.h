#pragma once

#include <nanobind/nanobind.h>

// Adds the runtime to the Python module: kernels, memory plan and model memory.
void bind_runtime(nanobind::module_& m);

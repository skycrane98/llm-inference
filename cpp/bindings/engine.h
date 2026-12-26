#pragma once

#include <nanobind/nanobind.h>

// Adds the engine and its sampling to the Python module. Call `bind_runtime` first.
void bind_engine(nanobind::module_& m);

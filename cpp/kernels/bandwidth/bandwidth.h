#pragma once

#include <cstddef>
#include <cstdint>

namespace llm {

// Buffers must be a multiple of this size: every GPU block reads one piece of 1 MiB. They can be
// at most 16 GiB.
constexpr std::size_t kBandwidthPiece = std::size_t{1} << 20;

struct BandwidthRun {
    double seconds;          // time for all passes, without allocating and filling the buffers
    std::uint64_t checksum;  // sum of all 32-bit words that arrived, see expected_checksum
};

// Reads a GPU buffer of `bytes` bytes from start to end, `passes` times.
// Moves bytes * passes bytes.
BandwidthRun measure_read(std::size_t bytes, int passes);

// Copies one GPU buffer of `bytes` bytes to another, `passes` times.
// Moves 2 * bytes * passes bytes, because every byte is read and written.
BandwidthRun measure_copy(std::size_t bytes, int passes);

// The checksum of a buffer in which every word was read exactly once.
std::uint64_t expected_checksum(std::size_t bytes);

// All functions throw std::invalid_argument for bad sizes and std::runtime_error if CUDA fails.

}  // namespace llm

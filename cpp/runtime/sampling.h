#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace llm {

// How the next token is chosen. The fields mean the same as in python/llm_inference/api.py.
struct SamplingParams {
    double temperature = 0;  // 0: always the most likely token
    std::size_t top_k = 0;   // 0: off
    double top_p = 1;        // 1: off
    std::uint64_t seed = 0;
    bool ignore_stop_tokens = false;
};

// A number from 0 to just below 1. It depends only on seed and position, so generating 4 + 4 tokens
// gives the same text as generating 8, and so does continuing from a snapshot.
double random_number(std::uint64_t seed, std::uint64_t position);

// Chooses a token from the scores of the whole vocabulary. `random` decides between the likely
// ones, and is not used at temperature 0.
int choose_token(std::span<const float> scores, const SamplingParams& sampling, double random);

}  // namespace llm

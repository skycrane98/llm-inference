#include "runtime/sampling.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <vector>

namespace llm {
namespace {

// Mixes the bits of a number (the last steps of the generator SplitMix64). Neighbouring inputs,
// such as the positions 7 and 8, give completely different results.
std::uint64_t mix(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

}  // namespace

double random_number(std::uint64_t seed, std::uint64_t position) {
    const std::uint64_t bits = mix(mix(seed) ^ position);
    return static_cast<double>(bits >> 11) * 0x1p-53;  // a double has room for 53 bits
}

int choose_token(std::span<const float> scores, const SamplingParams& sampling, double random) {
    const auto largest = std::ranges::max_element(scores);
    if (sampling.temperature == 0) {
        return static_cast<int>(largest - scores.begin());
    }

    // Keep the top_k best scores, and those that are equal to the last of them.
    float smallest_kept = -std::numeric_limits<float>::infinity();
    if (sampling.top_k > 0 && sampling.top_k < scores.size()) {
        std::vector<float> sorted(scores.begin(), scores.end());
        const auto last_kept = sorted.begin() + static_cast<std::ptrdiff_t>(sampling.top_k - 1);
        std::ranges::nth_element(sorted, last_kept, std::greater{});
        smallest_kept = *last_kept;
    }

    // Shares, not yet divided by their sum. Subtracting the largest score keeps exp() in range.
    std::vector<double> shares(scores.size(), 0.0);
    std::vector<int> kept;
    for (std::size_t i = 0; i < scores.size(); ++i) {
        if (scores[i] >= smallest_kept) {
            shares[i] = std::exp((double{scores[i]} - *largest) / sampling.temperature);
            kept.push_back(static_cast<int>(i));
        }
    }
    double total = std::accumulate(shares.begin(), shares.end(), 0.0);

    if (sampling.top_p < 1) {
        // Keep the most likely tokens until together they reach top_p.
        std::ranges::stable_sort(kept, std::greater{}, [&](int token) { return shares[token]; });
        const double enough = sampling.top_p * total;
        double reached = 0;
        for (const int token : kept) {
            if (reached >= enough) {
                shares[token] = 0;
            }
            reached += shares[token];
        }
        total = std::accumulate(shares.begin(), shares.end(), 0.0);
    }

    // Lay the shares side by side on a line, and see where the random number falls.
    const double target = random * total;
    double end = 0;
    int chosen = static_cast<int>(largest - scores.begin());
    for (std::size_t i = 0; i < shares.size(); ++i) {
        if (shares[i] > 0) {
            chosen = static_cast<int>(i);
            end += shares[i];
            if (end > target) {
                break;
            }
        }
    }
    return chosen;
}

}  // namespace llm

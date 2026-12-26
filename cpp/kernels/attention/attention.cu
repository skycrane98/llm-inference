// The attention of one new token: how well does its query fit the key of every token so far
// (scores), which share does each token get (softmax), and what do these shares of their values
// add up to (mix)?
//
// Several query heads share one key/value head: with 24 and 4 heads, query heads 0 to 5 use
// key/value head 0, heads 6 to 11 use head 1, and so on.

#include <cuda_fp16.h>

#include "kernels/attention/attention.h"
#include "kernels/linear/linear.h"

namespace llm {
namespace {

// scores[head, token] = query of the head * key of the token / sqrt(head size)
//
// One thread calculates one score.
__global__ void attention_scores_kernel(const float* queries, const __half* keys, float* scores,
                                        std::size_t heads, std::size_t tokens, std::size_t sharing,
                                        std::size_t max_context, std::size_t head_dim) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i >= heads * tokens) {
        return;
    }
    const std::size_t head = i / tokens, token = i % tokens;
    const float* query = queries + head * head_dim;
    const __half* key = keys + (head / sharing * max_context + token) * head_dim;

    float sum = 0;
    for (std::size_t d = 0; d < head_dim; ++d) {
        sum += query[d] * __half2float(key[d]);
    }
    scores[i] = sum / sqrtf(static_cast<float>(head_dim));
}

// out = exp(scores) / sum(exp(scores)), for each row. The results are positive and add up to 1.
//
// One thread handles one whole row.
__global__ void softmax_kernel(const float* scores, float* out, std::size_t rows,
                               std::size_t columns) {
    const std::size_t row = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    scores += row * columns;
    out += row * columns;

    // exp(89) does not fit into FP32. Subtracting the largest score first makes every exp() at most
    // 1, and does not change the result.
    float largest = scores[0];
    for (std::size_t i = 1; i < columns; ++i) {
        largest = fmaxf(largest, scores[i]);
    }
    float sum = 0;
    for (std::size_t i = 0; i < columns; ++i) {
        out[i] = expf(scores[i] - largest);
        sum += out[i];
    }
    for (std::size_t i = 0; i < columns; ++i) {
        out[i] /= sum;
    }
}

// out[head, d] = sum over all tokens of attention[head, token] * values[token, d]
//
// One thread calculates one output. It visits every token in the cache.
__global__ void attention_mix_kernel(const float* attention, const __half* values, float* out,
                                     std::size_t heads, std::size_t tokens, std::size_t sharing,
                                     std::size_t max_context, std::size_t head_dim) {
    const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i >= heads * head_dim) {
        return;
    }
    const std::size_t head = i / head_dim, d = i % head_dim;
    attention += head * tokens;
    values += head / sharing * max_context * head_dim;

    float sum = 0;
    for (std::size_t token = 0; token < tokens; ++token) {
        sum += attention[token] * __half2float(values[token * head_dim + d]);
    }
    out[i] = sum;
}

// The checks that scores and mix have in common. `per_head` is [heads, head size], `per_token` is
// [heads, tokens so far], and `cache` holds the keys or the values.
void check_shapes(const Tensor& per_head, const Tensor& cache, const Tensor& per_token) {
    require(cache.shape.size() == 3 && cache.count() > 0,
            "attention: the cache must be [heads, max context, head size]");
    require(
        per_head.shape.size() == 2 && per_head.count() > 0 && per_head.shape[1] == cache.shape[2],
        "attention: queries and out must be [heads, head size]");
    require(per_head.shape[0] % cache.shape[0] == 0,
            "attention: every key/value head must serve the same number of query heads");
    require(per_token.shape.size() == 2 && per_token.shape[0] == per_head.shape[0] &&
                per_token.shape[1] > 0,
            "attention: scores and attention must be [heads, tokens]");
    require(per_token.shape[1] <= cache.shape[1], "attention: more tokens than the cache has");
}

}  // namespace

void attention_scores_simple(const KernelArgs& args, cudaStream_t stream) {
    const Tensor &queries = args.tensors[0], &keys = args.tensors[1], &scores = args.tensors[2];
    check_shapes(queries, keys, scores);
    const std::size_t heads = scores.shape[0], tokens = scores.shape[1];
    attention_scores_kernel<<<blocks_for(heads * tokens), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<const __half>(1), args.data<float>(2), heads, tokens,
        heads / keys.shape[0], keys.shape[1], keys.shape[2]);
}

void softmax_simple(const KernelArgs& args, cudaStream_t stream) {
    const auto& scores = args.tensors[0].shape;
    require(scores.size() == 2 && args.tensors[0].count() > 0,
            "softmax: scores must be [rows, columns]");
    require(args.tensors[1].shape == scores, "softmax: out must have the shape of scores");
    softmax_kernel<<<blocks_for(scores[0]), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<float>(1), scores[0], scores[1]);
}

void attention_mix_simple(const KernelArgs& args, cudaStream_t stream) {
    const Tensor &attention = args.tensors[0], &values = args.tensors[1], &out = args.tensors[2];
    check_shapes(out, values, attention);
    const std::size_t heads = attention.shape[0], tokens = attention.shape[1];
    attention_mix_kernel<<<blocks_for(out.count()), kThreadsPerBlock, 0, stream>>>(
        args.data<const float>(0), args.data<const __half>(1), args.data<float>(2), heads, tokens,
        heads / values.shape[0], values.shape[1], values.shape[2]);
}

}  // namespace llm

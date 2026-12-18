#pragma once

#include "weights.hpp"

#include <deque>

namespace qwen4 {

#ifdef TINTERO_SYCL
struct PleInputs {
    int position = 0;
    std::vector<int> tokens;
    Vec values;
};
#endif

struct PleState {
#ifdef TINTERO_SYCL
    PleInputs prepared;
#endif
    int next_position = 0;
    int64_t eos = 0;
    size_t width = 0;
    size_t streams = 0;
    size_t heads_per_ngram = 0;
    size_t kernel = 0;
    float epsilon = 0;
    float table_scale = 1;
    std::vector<int64_t> multipliers, offsets, vocab_sizes;
    Vec norm_key, norm_query, norm_conv, conv;
    std::deque<int> previous_tokens;   // newest first, bounded by ngram size - 1
    std::deque<Vec> previous_conv;     // normalized, gated values, newest first
};

Vec ple(Weights& weights, int layer, const Vec& hidden, int token, int position, PleState& state);

#ifdef TINTERO_SYCL
PleInputs prepare_ple(Weights& weights, const PleState& state,
                      std::span<const int> tokens, bool background);
bool ple_batch(Weights& weights, int layer, std::vector<Vec>& hidden, std::span<const int> tokens,
               int position, PleState& state);
#endif

} // namespace qwen4

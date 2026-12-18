#pragma once

#include "weights.hpp"

#include <cstddef>

namespace qwen4 {

// One instance per recurrent layer and sequence. A fresh instance starts at token zero.
struct RecurrentState {
    Vec convolution; // [time slot][QKV channel], holding the raw projections
    size_t next_slot = 0;
#ifdef TINTERO_SYCL
    std::shared_ptr<SyclDeltaState> device_memory;
#endif
    Vec memory;      // [value head][value channel][key channel]
};

#ifdef TINTERO_SYCL
Vec recurrent_batch(Weights& weights, int layer, Weights::PromptInput input, RecurrentState& state, size_t n);
#endif
Vec recurrent(Weights& weights, int layer, const Vec& mixed_hidden, RecurrentState& state);

} // namespace qwen4

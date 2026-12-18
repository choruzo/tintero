#pragma once

#include "weights.hpp"

namespace qwen4 {

Vec moe(Weights& weights, int layer, const Vec& hidden);
// The feed-forward of a block without experts: one SwiGLU.
Vec swiglu_ffn(Weights& weights, int layer, const Vec& hidden);

} // namespace qwen4

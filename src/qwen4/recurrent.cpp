#include "recurrent.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace qwen4 {
namespace {

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

float softplus(float x) {
    return std::max(x, 0.0f) + std::log1p(std::exp(-std::abs(x)));
}

size_t product(size_t a, size_t b) {
    if (a == 0 || b == 0 || a > std::numeric_limits<size_t>::max() / b) {
        throw std::runtime_error("invalid Qwen4 recurrent dimensions");
    }
    return a * b;
}

size_t ssm_size(const Weights& weights, const std::string& field) {
    const auto value = weights.integer(weights.key("ssm." + field));
    if (value <= 0) {
        throw std::runtime_error("invalid Qwen4 SSM " + field);
    }
    return static_cast<size_t>(value);
}

void check_size(const Vec& x, size_t size, const std::string& name) {
    if (x.size() != size) {
        throw std::runtime_error("invalid Qwen4 recurrent tensor size: " + name);
    }
}

// Converters may concatenate two matrices in the output dimension.
std::pair<Vec, Vec> project_pair(Weights& weights, const Vec& x, const std::string& prefix,
                                 const char* merged, const char* first, const char* second,
                                 size_t first_rows, size_t second_rows) {
    const std::string name = prefix + merged + ".weight";
    if (weights.has(name)) {
        Vec both = weights.mul(name, x);
        if (first_rows > both.size() || both.size() - first_rows != second_rows) {
            throw std::runtime_error("invalid Qwen4 recurrent tensor size: " + name);
        }
        Vec tail(both.begin() + first_rows, both.end());
        both.resize(first_rows);
        return {std::move(both), std::move(tail)};
    }
    Vec a = weights.mul(prefix + first + ".weight", x);
    Vec b = weights.mul(prefix + second + ".weight", x);
    check_size(a, first_rows, prefix + first);
    check_size(b, second_rows, prefix + second);
    return {std::move(a), std::move(b)};
}

// The GGUF time coefficients run from oldest to newest for each channel.
void causal_conv_silu(Vec& qkv, const Vec& kernel, size_t taps, RecurrentState& state) {
    const size_t channels = qkv.size();
    const size_t hist_size = product(channels, taps);
    check_size(kernel, hist_size, "ssm_conv1d");
    if (state.convolution.empty()) {
        state.convolution.resize(hist_size);
    }
    check_size(state.convolution, hist_size, "convolution state");
    std::copy(qkv.begin(), qkv.end(), state.convolution.begin() + state.next_slot * channels);
    state.next_slot = (state.next_slot + 1) % taps;
    std::fill(qkv.begin(), qkv.end(), 0.0f);
    for (size_t t = 0; t < taps; ++t) {
        const float* past = state.convolution.data() + ((state.next_slot + t) % taps) * channels;
        for (size_t c = 0; c < channels; ++c) {
            qkv[c] += past[c] * kernel[c * taps + t];
        }
    }
    for (float& x : qkv) {
        x *= sigmoid(x);
    }
}

void l2_normalize(float* x, size_t size, float eps) {
    const float squares = std::inner_product(x, x + size, x, 0.0f);
    const float scale = 1.0f / std::sqrt(squares + eps);
    for (size_t i = 0; i < size; ++i) {
        x[i] *= scale;
    }
}

} // namespace

#ifdef TINTERO_SYCL
Vec recurrent_batch(Weights& weights, int layer, Weights::PromptInput input, RecurrentState& state, size_t n) {
    // The initial single step has already checked the model dimensions.
    if (!state.device_memory || weights.arch().silu_recurrent_gate ||
        ssm_size(weights, "state_size") != 128 || ssm_size(weights, "conv_kernel") != 4) return {};
    Vec output;
    if (!weights.recurrent_block("blk." + std::to_string(layer) + ".", input,
                                 ssm_size(weights, "group_count"), ssm_size(weights, "time_step_rank"),
                                 weights.number(weights.key("attention.layer_norm_rms_epsilon")),
                                 state.device_memory, output, n)) return {};
    return output;
}
#endif

Vec recurrent(Weights& weights, int layer, const Vec& mixed_hidden, RecurrentState& state) {
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    const size_t dim = ssm_size(weights, "state_size");
    const size_t key_heads = ssm_size(weights, "group_count");
    const size_t value_heads = ssm_size(weights, "time_step_rank");
    const size_t key_width = product(key_heads, dim);
    const size_t value_width = product(value_heads, dim);
    if (key_width > (std::numeric_limits<size_t>::max() - value_width) / 2 ||
        value_heads % key_heads != 0 || value_width != ssm_size(weights, "inner_size")) {
        throw std::runtime_error("invalid Qwen4 recurrent head dimensions");
    }
    const size_t channels = 2 * key_width + value_width;
    const float eps = weights.number(weights.key("attention.layer_norm_rms_epsilon"));
#ifdef TINTERO_SYCL
    Vec projected;
    if (!weights.arch().silu_recurrent_gate && dim == 128 && ssm_size(weights, "conv_kernel") == 4 &&
        weights.recurrent_block(prefix, mixed_hidden, key_heads, value_heads, eps,
                                state.device_memory, projected))
        return projected;
#endif
    auto [qkv, z] = project_pair(weights, mixed_hidden, prefix, "attn_qkv_gate", "attn_qkv",
                                 "attn_gate", channels, value_width);
    auto [beta, alpha] = project_pair(weights, mixed_hidden, prefix, "ssm_beta_alpha", "ssm_beta",
                                      "ssm_alpha", value_heads, value_heads);
    const Vec dt = weights.tensor(prefix + "ssm_dt.bias");
    const Vec a = weights.tensor(prefix + "ssm_a");
    const Vec norm = weights.tensor(prefix + "ssm_norm.weight");
    check_size(dt, value_heads, prefix + "ssm_dt");
    check_size(a, value_heads, prefix + "ssm_a");
    check_size(norm, dim, prefix + "ssm_norm");
    causal_conv_silu(qkv, weights.tensor(prefix + "ssm_conv1d.weight"),
                     ssm_size(weights, "conv_kernel"), state);
    for (size_t head = 0; head < key_heads; ++head) {
        l2_normalize(qkv.data() + head * dim, dim, eps);
        l2_normalize(qkv.data() + key_width + head * dim, dim, eps);
    }

    const size_t state_size = product(value_width, dim);
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(dim));
    const bool silu_gate = weights.arch().silu_recurrent_gate;
    Vec output(value_width), decays(value_heads), updates(value_heads);
    for (size_t head = 0; head < value_heads; ++head) {
        decays[head] = std::exp(a[head] * softplus(alpha[head] + dt[head]));
        updates[head] = sigmoid(beta[head]);
    }
#ifdef TINTERO_SYCL
    if (dim != 128 || !weights.delta_step(state.device_memory, qkv, key_heads, decays, updates, output))
#endif
    {
        if (state.memory.empty()) state.memory.resize(state_size);
        check_size(state.memory, state_size, "delta state");
        for (size_t head = 0; head < value_heads; ++head) {
            const float* q = qkv.data() + (head % key_heads) * dim;
            const float* k = q + key_width;
            const size_t offset = head * dim;
            const float* v = qkv.data() + 2 * key_width + offset;
            const float decay = decays[head];
            const float update = updates[head];
            for (size_t j = 0; j < dim; ++j) {
                float* row = state.memory.data() + (offset + j) * dim;
                float predicted = 0.0f;
                for (size_t i = 0; i < dim; ++i) {
                    row[i] *= decay;
                    predicted += row[i] * k[i];
                }
                const float delta = (v[j] - predicted) * update;
                float value = 0.0f;
                for (size_t i = 0; i < dim; ++i) {
                    row[i] += delta * k[i];
                    value += row[i] * q[i];
                }
                output[offset + j] = value;
            }
        }
    }
    for (size_t head = 0; head < value_heads; ++head) {
        const size_t offset = head * dim;
        float squares = 0.0f;
        for (size_t j = 0; j < dim; ++j) {
            const float value = output[offset + j] * q_scale;
            output[offset + j] = value;
            squares += value * value;
        }
        const float inv_rms = 1.0f / std::sqrt(squares / static_cast<float>(dim) + eps);
        for (size_t j = 0; j < dim; ++j) {
            const float gate = z[offset + j];
            output[offset + j] *= inv_rms * norm[j] * sigmoid(gate) * (silu_gate ? gate : 1.0f);
        }
    }
    return weights.mul(prefix + "ssm_out.weight", output);
}

} // namespace qwen4

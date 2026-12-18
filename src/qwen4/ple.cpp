#include "ple.hpp"
#ifdef TINTERO_SYCL
#include "sycl/prompt_parallel.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <utility>

namespace qwen4 {
namespace {

void require(bool valid, const char* message) {
    if (!valid) {
        throw std::runtime_error(std::string("Qwen4 PLE: ") + message);
    }
}

size_t count(Weights& w, const char* field) {
    const auto value = w.integer(w.key(field));
    require(value > 0, "expected positive GGUF dimension");
    return static_cast<size_t>(value);
}

PleState load_ple(Weights& w, const std::string& prefix, size_t hidden_size) {
    PleState s;
    s.width = count(w, "embedding_length");
    s.streams = count(w, "hyper_connection.count");
    require(hidden_size % s.width == 0 && hidden_size / s.width == s.streams,
            "hidden size does not match hyper-connection streams");
    s.kernel = count(w, "ple.conv_kernel");
    s.heads_per_ngram = count(w, "ple.heads_per_ngram");
    const auto ngram = count(w, "ple.ngram_size");
    s.multipliers = w.integers(w.key("ple.layer_multipliers"));
    s.offsets = w.integers(w.key("ple.head_offsets"));
    s.vocab_sizes = w.integers(w.key("ple.head_vocab_sizes"));
    require(ngram >= 2 && ngram == s.multipliers.size(), "invalid hash multipliers");
    require(s.offsets.size() == s.vocab_sizes.size() &&
            s.offsets.size() % s.heads_per_ngram == 0 &&
            s.offsets.size() / s.heads_per_ngram == ngram - 1, "invalid hash head count");
    const auto dims = w.dims("per_layer_token_embd.weight");
    require(dims.size() == 2 && dims[0] > 0 && dims[1] > 0 &&
            s.width % s.offsets.size() == 0 &&
            s.width / s.offsets.size() == static_cast<size_t>(dims[0]),
            "embedding table shape does not match the hash heads");
    for (size_t h = 0; h < s.offsets.size(); ++h) {
        require(s.offsets[h] >= 0 && s.vocab_sizes[h] > 0 &&
                s.offsets[h] <= dims[1] - s.vocab_sizes[h], "hash head exceeds embedding table");
    }
    s.eos = w.integer(w.key("ple.eos_token_id"));
    s.epsilon = w.number(w.key("attention.layer_norm_rms_epsilon"));
    if (w.has("per_layer_token_embd.scale")) {
        const auto scale = w.tensor("per_layer_token_embd.scale");
        require(scale.size() == 1, "invalid embedding scale");
        s.table_scale = scale[0];
    }
    s.norm_key = w.tensor(prefix + "ple_norm_key.weight");
    s.norm_query = w.tensor(prefix + "ple_norm_query.weight");
    s.norm_conv = w.tensor(prefix + "ple_norm_conv.weight");
    s.conv = w.tensor(prefix + "ple_conv1d.weight");
    require(s.norm_key.size() == hidden_size && s.norm_query.size() == hidden_size &&
            s.norm_conv.size() == hidden_size, "invalid normalization weights");
    require(s.conv.size() % hidden_size == 0 && s.conv.size() / hidden_size == s.kernel,
            "invalid depthwise convolution weights");
    return s;
}

Vec hash_embedding(Weights& w, const PleState& s, int token, const std::deque<int>& history,
                   std::span<const int> prefix = {}) {
    Vec result;
    result.reserve(s.width);
    // Multiplication is modulo 2^64. Each longer n-gram extends the previous XOR.
    uint64_t mixed = static_cast<uint64_t>(token) * static_cast<uint64_t>(s.multipliers[0]);
    bool cut = false;
    for (size_t back = 1; back < s.multipliers.size(); ++back) {
        int64_t prev = s.eos;
        if (back <= prefix.size()) prev = prefix[prefix.size() - back];
        else if (back - prefix.size() <= history.size()) prev = history[back - prefix.size() - 1];
        cut = cut || prev == s.eos;
        mixed ^= static_cast<uint64_t>(cut ? s.eos : prev) * static_cast<uint64_t>(s.multipliers[back]);
        for (size_t g = 0; g < s.heads_per_ngram; ++g) {
            const size_t h = (back - 1) * s.heads_per_ngram + g;
            const auto idx = s.offsets[h] + static_cast<int64_t>(mixed % static_cast<uint64_t>(s.vocab_sizes[h]));
            auto row = w.row("per_layer_token_embd.weight", idx);
            result.insert(result.end(), row.begin(), row.end());
        }
    }
    if (s.table_scale != 1.0f) {
        for (float& x : result) {
            x *= s.table_scale;
        }
    }
    return result;
}

float inv_rms(const float* x, size_t width, float epsilon) {
    double sum = 0;
    for (size_t i = 0; i < width; ++i) {
        sum += static_cast<double>(x[i]) * x[i];
    }
    return 1.0f / std::sqrt(static_cast<float>(sum / width) + epsilon);
}

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

void remember(std::deque<int>& history, int token, size_t ngram) {
    history.push_front(token);
    if (history.size() >= ngram) history.pop_back();
}

Vec apply_ple(const Vec& hidden, int token, PleState& s,
              std::span<const float> key, std::span<const float> value) {
    require(key.size() == hidden.size() && value.size() == s.width, "invalid projections");

    Vec gated(hidden.size()), normalized(hidden.size());
    const float dot_scale = 1.0f / std::sqrt(static_cast<float>(s.width));
    for (size_t head = 0; head < s.streams; ++head) {
        const auto start = head * s.width;
        const auto kn = inv_rms(key.data() + start, s.width, s.epsilon);
        const auto qn = inv_rms(hidden.data() + start, s.width, s.epsilon);
        float dot = 0.0f;
        for (size_t i = start; i < start + s.width; ++i) {
            dot += (key[i] * kn * s.norm_key[i]) * (hidden[i] * qn * s.norm_query[i]);
        }
        dot *= dot_scale;
        const float signed_root = dot == 0.0f ? 0.0f : std::copysign(std::sqrt(std::max(std::abs(dot), 1e-6f)), dot);
        const float gate = sigmoid(signed_root);
        for (size_t i = 0; i < s.width; ++i) {
            gated[start + i] = value[i] * gate;
        }
        const float vn = inv_rms(gated.data() + start, s.width, s.epsilon);
        for (size_t i = start; i < start + s.width; ++i) {
            normalized[i] = gated[i] * vn * s.norm_conv[i];
        }
    }

    const size_t dilation = s.multipliers.size();
    Vec conv(hidden.size(), 0.0f);
    for (size_t k = 0; k < s.kernel; ++k) {
        const size_t back = (s.kernel - 1 - k) * dilation;
        if (back > s.previous_conv.size()) {
            continue;
        }
        const Vec& input = back == 0 ? normalized : s.previous_conv[back - 1];
        for (size_t i = 0; i < conv.size(); ++i) {
            conv[i] += s.conv[i * s.kernel + k] * input[i];
        }
    }
    Vec result(hidden.size());
    for (size_t i = 0; i < result.size(); ++i) {
        result[i] = hidden[i] + (gated[i] + conv[i] * sigmoid(conv[i]));
    }
    remember(s.previous_tokens, token, dilation);
    s.previous_conv.push_front(std::move(normalized));
    if (s.previous_conv.size() > (s.kernel - 1) * dilation) {
        s.previous_conv.pop_back();
    }
    ++s.next_position;
    return result;
}

} // namespace

Vec ple(Weights& w, int layer, const Vec& hidden, int token, int position, PleState& s) {
    require(token >= 0 && position == s.next_position, "expected consecutive text tokens");
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    if (position == 0) {
        s = load_ple(w, prefix, hidden.size());
    }
    const auto embedding = hash_embedding(w, s, token, s.previous_tokens);
    const auto key = w.mul(prefix + "ple_key.weight", embedding);
    const auto value = w.mul(prefix + "ple_value.weight", embedding);
    return apply_ple(hidden, token, s, key, value);
}

#ifdef TINTERO_SYCL
PleInputs prepare_ple(Weights& w, const PleState& s, std::span<const int> tokens, bool background) {
    const size_t n = tokens.size();
    PleInputs result{s.next_position, {tokens.begin(), tokens.end()}, Vec(n * s.width)};
    // Each hash sees the saved history followed by earlier tokens in
    // this chunk. Only the ordered convolution below advances the state.
    auto lookup = [&](size_t t) {
        require(tokens[t] >= 0, "invalid text token");
        const auto embedding = hash_embedding(w, s, tokens[t], s.previous_tokens, tokens.first(t));
        std::copy(embedding.begin(), embedding.end(), result.values.begin() + t * s.width);
    };
    // A worker blocked on storage must not hold up the prompt task arena.
    if (background) {
        for (size_t t = 0; t < n; ++t) lookup(t);
    } else {
        tintero::intel::for_prompt_tokens(n, lookup);
    }
    return result;
}

bool ple_batch(Weights& w, int layer, std::vector<Vec>& hidden, std::span<const int> tokens,
               int position, PleState& s) {
    const auto n = tokens.size();
    if (!position || !Weights::is_prompt_batch(n)) return false;
    require(position == s.next_position && hidden.size() == n, "expected consecutive text tokens");
    const std::string prefix = "blk." + std::to_string(layer) + ".ple_";
    const auto channels = s.width * s.streams;
    require(w.dims(prefix + "key.weight") == std::vector<int64_t>{int64_t(s.width), int64_t(channels)} &&
            w.dims(prefix + "value.weight") == std::vector<int64_t>{int64_t(s.width), int64_t(s.width)},
            "invalid projections");

    // A caller can supply a different suffix on the next prefill call.
    auto prepared = std::move(s.prepared);
    if (prepared.position != position ||
        !std::equal(tokens.begin(), tokens.end(), prepared.tokens.begin(), prepared.tokens.end()))
        prepared = prepare_ple(w, s, tokens, false);
    const auto& inputs = prepared.values;
    Vec keys, values;
    if (!w.mul_batch(prefix + "key.weight", inputs, keys) ||
        !w.mul_batch(prefix + "value.weight", inputs, values)) return false;

    // Convolution follows the same causal order as decode.
    for (size_t t = 0; t < n; ++t)
        hidden[t] = apply_ple(hidden[t], tokens[t], s, std::span(keys).subspan(t * channels, channels),
                              std::span(values).subspan(t * s.width, s.width));
    return true;
}
#endif

} // namespace qwen4

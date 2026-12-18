#include "model.hpp"

#include "attention.hpp"
#include "moe.hpp"
#include "ple.hpp"
#include "recurrent.hpp"
#ifdef TINTERO_SYCL
#include "sycl/prompt_parallel.hpp"
#include <future>
#endif

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace qwen4 {
namespace {

int positive_integer(Weights& weights, const std::string& key) {
    auto value = weights.integer(key);
    if (value <= 0 || value > std::numeric_limits<int>::max()) {
        throw std::runtime_error("invalid " + key);
    }
    return static_cast<int>(value);
}

void expect_matrix(Weights& weights, const std::string& name, int64_t columns, int64_t rows) {
    if (weights.dims(name) != std::vector<int64_t>{columns, rows}) {
        throw std::runtime_error("unexpected Qwen4 matrix dimensions for " + name);
    }
}

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

struct Mix {
    Vec hidden;
    Vec inject;
};

// Each stream has its own RMS normalization and gamma. The low-rank projection
// produces one gate per channel and, for block mixers, a residual weight per stream.
// A model without hyper-connections has one stream and no projection: the sublayer
// reads the normalized residual and its output is added back whole.
struct Mixer {
    Vec gamma;
    std::string down;
    std::string up;
    std::string inject;
    bool merged = false;
    bool plain = false;
    int width;
    int streams;
    int rank;
    float epsilon;

    Mixer(Weights& weights, const std::string& prefix, bool block, int width, int streams,
          int rank, float epsilon)
        : gamma(weights.tensor(prefix + "_norm.weight")),
          down(prefix + "_down.weight"), up(prefix + "_up.weight"),
          merged(block && weights.has(prefix + "_down_inject.weight")),
          width(width), streams(streams), rank(rank), epsilon(epsilon) {
        const int64_t channels = int64_t(width) * streams;
        if (gamma.size() != static_cast<size_t>(channels)) {
            throw std::runtime_error("unexpected norm width for " + prefix);
        }
        if (merged) {
            down = prefix + "_down_inject.weight";
        } else if (block) {
            inject = prefix + "_inject.weight";
            expect_matrix(weights, inject, channels, streams);
        }
        expect_matrix(weights, down, channels, int64_t(rank) + (merged ? streams : 0));
        expect_matrix(weights, up, rank, channels);
    }

    Mixer(Weights& weights, const std::string& norm, int width, float epsilon)
        : gamma(weights.tensor(norm)), plain(true), width(width), streams(1), rank(0), epsilon(epsilon) {
        if (gamma.size() != static_cast<size_t>(width)) {
            throw std::runtime_error("unexpected norm width for " + norm);
        }
    }

    void normalize(const Vec& residual, float* normalized) const {
        auto apply = [&](size_t base, float squares) {
            const float scale = 1.0f / std::sqrt(squares / width + epsilon);
            for (int i = 0; i < width; ++i)
                normalized[base + i] = residual[base + i] * scale * gamma[base + i];
        };
#ifdef TINTERO_SYCL
        // Interleave independent RMS sums without reordering any stream.
        if (streams == 4 && width == 2048) {
            float squares[4]{};
            for (int i = 0; i < 2048; ++i) {
                for (int s = 0; s < 4; ++s) {
                    const float value = residual[s * 2048 + i];
                    squares[s] += value * value;
                }
            }
            for (int s = 0; s < 4; ++s) apply(s * 2048, squares[s]);
            return;
        }
#endif
        for (int stream = 0; stream < streams; ++stream) {
            const size_t base = static_cast<size_t>(stream) * width;
            float squares = 0;
            for (int i = 0; i < width; ++i) {
                const float value = residual[base + i];
                squares += value * value;
            }
            apply(base, squares);
        }
    }

#ifdef TINTERO_SYCL
    bool read_batch(Weights& weights, const std::vector<Vec>& residuals, Mix& result, bool keep_hidden) const {
        const size_t n = residuals.size(), channels = size_t(width) * streams;
        if (merged) {
            auto input = weights.mixer_input(channels * n);
            tintero::intel::for_prompt_tokens(n, [&](size_t t) {
                normalize(residuals[t], input.data() + t * channels);
            });
            if (weights.mix_streams(down, up, input, width, n, keep_hidden ? result.inject : result.hidden, keep_hidden)) {
                if (keep_hidden) {
                    result.hidden.clear();
                    return true;
                }
                // All hidden vectors precede the per-stream injection factors.
                result.inject.assign(result.hidden.begin() + n * width, result.hidden.end());
                result.hidden.resize(n * width);
                return false;
            }
        }
        result.hidden.clear();
        result.inject.clear();
        for (const auto& residual : residuals) {
            auto mix = read(weights, residual);
            result.hidden.insert(result.hidden.end(), mix.hidden.begin(), mix.hidden.end());
            result.inject.insert(result.inject.end(), mix.inject.begin(), mix.inject.end());
        }
        return false;
    }
#endif

    Mix read(Weights& weights, const Vec& residual) const {
#ifdef TINTERO_SYCL
        if (merged && !plain) {
            auto input = weights.mixer_input(residual.size());
            normalize(residual, input.data());
            Mix result;
            if (weights.mix_streams(down, up, input, width, 1, result.hidden)) {
                result.inject.assign(result.hidden.begin() + width, result.hidden.end());
                result.hidden.resize(width);
                return result;
            }
        }
#endif
        Vec normalized(residual.size());
        normalize(residual, normalized.data());
        if (plain) return {std::move(normalized), Vec{1.0f}};
        const float mean = 1.0f / streams;
        Vec low = weights.mul(down, normalized);
        Vec scatter;
        if (merged) {
            scatter.assign(low.begin() + rank, low.end());
            low.resize(rank);
        } else if (!inject.empty()) {
            scatter = weights.mul(inject, normalized);
        }
        for (auto& value : scatter) {
            value = 2.0f * sigmoid(value * mean);
        }
        for (auto& value : low) {
            value *= mean;
            value *= sigmoid(value);
        }

        const Vec gate = weights.mul(up, low);
        Vec hidden(width, 0.0f);
        for (int stream = 0; stream < streams; ++stream) {
            const size_t base = static_cast<size_t>(stream) * width;
            for (int i = 0; i < width; ++i) {
                hidden[i] += normalized[base + i] * sigmoid(gate[base + i]);
            }
        }
        for (auto& value : hidden) {
            value *= mean;
        }
        return {std::move(hidden), std::move(scatter)};
    }
};

template<class Output, class Factors>
void combine(Vec& residual, const Output& output, const Factors& factors) {
    if (output.size() * factors.size() != residual.size()) {
        throw std::runtime_error("unexpected Qwen4 block output width");
    }
    for (size_t stream = 0; stream < factors.size(); ++stream) {
        float* dest = residual.data() + stream * output.size();
        for (size_t i = 0; i < output.size(); ++i) {
            dest[i] += factors[stream] * output[i];
        }
    }
}

struct Layer {
    Mixer attention_mixer;
    Mixer ffn_mixer;
    bool is_recurrent;
    bool has_ple;
    RecurrentState recurrence;
    AttentionState kv;
    PleState ple_state;
};

} // namespace

struct Model::Impl {
    Weights& weights;
    int width;
    int streams;
    int context_length;
    int vocab;
    int position = 0;
    Mixer head;
    std::string output;
    std::vector<Layer> layers;

    static Mixer head_mixer(Weights& w, int width, int streams) {
        const float epsilon = w.number(w.key("attention.layer_norm_rms_epsilon"));
        if (!w.arch().hyper_connections) return Mixer(w, "output_norm.weight", width, epsilon);
        return Mixer(w, "output_hc", false, width, streams,
                     positive_integer(w, w.key("hyper_connection.low_rank")), epsilon);
    }

    explicit Impl(Weights& w)
        : weights(w),
          width(positive_integer(w, w.key("embedding_length"))),
          streams(w.arch().hyper_connections ? positive_integer(w, w.key("hyper_connection.count")) : 1),
          context_length(positive_integer(w, w.key("context_length"))),
          vocab(0),
          head(head_mixer(w, width, streams)),
          output(w.has("output.weight") ? "output.weight" : "token_embd.weight") {
        const auto embedding = w.dims("token_embd.weight");
        if (embedding.size() != 2 || embedding[0] != width || embedding[1] <= 0
            || embedding[1] > std::numeric_limits<int>::max()) {
            throw std::runtime_error("unexpected Qwen4 token embedding dimensions");
        }
        vocab = static_cast<int>(embedding[1]);
        expect_matrix(w, output, width, vocab);

        int n = positive_integer(w, w.key("block_count"));
        if (w.has(w.key("nextn_predict_layers"))) {
            auto drafts = w.integer(w.key("nextn_predict_layers"));
            if (drafts < 0 || drafts >= n) {
                throw std::runtime_error("invalid number of auxiliary prediction layers");
            }
            n -= static_cast<int>(drafts);
        }

        std::vector<int64_t> recurrent_layers;
        if (w.has(w.key("attention.recurrent_layers"))) {
            recurrent_layers = w.integers(w.key("attention.recurrent_layers"));
            if (recurrent_layers.size() < static_cast<size_t>(n)) {
                throw std::runtime_error("missing Qwen4 layer attention types");
            }
        } else {
            const int interval = w.has(w.key("full_attention_interval"))
                ? positive_integer(w, w.key("full_attention_interval")) : 4;
            for (int i = 0; i < n; ++i) {
                recurrent_layers.push_back((i + 1) % interval != 0);
            }
        }
        std::vector<int64_t> ple_layers;
        if (w.arch().ple) {
            ple_layers = w.integers(w.key("ple.layers"));
            if (ple_layers.size() > 1 || (!ple_layers.empty() && (ple_layers[0] < 0 || ple_layers[0] >= n))) {
                throw std::runtime_error("unsupported Qwen4 PLE layer configuration");
            }
        }

        layers.reserve(n);
        for (int i = 0; i < n; ++i) {
            const std::string block = "blk." + std::to_string(i) + ".";
            const bool hc = w.arch().hyper_connections;
            layers.push_back({
                hc ? Mixer(w, block + "hc_attn", true, width, streams, head.rank, head.epsilon)
                   : Mixer(w, block + "attn_norm.weight", width, head.epsilon),
                hc ? Mixer(w, block + "hc_ffn", true, width, streams, head.rank, head.epsilon)
                   : Mixer(w, block + "post_attention_norm.weight", width, head.epsilon),
                recurrent_layers[i] != 0, !ple_layers.empty() && ple_layers[0] == i,
                {}, {}, {}
            });
        }
    }

    // TINTERO_QWEN4_DUMP_DIR: the reference leaves there the states of its last token, one
    // <name>.f32 per state, for tools/loyal_parity.py to compare against another implementation.
    const char* dump_dir = std::getenv("TINTERO_QWEN4_DUMP_DIR");

    void dump(const std::string& name, const Vec& state) const {
        if (!dump_dir || !*dump_dir) return;
        std::ofstream out(std::string(dump_dir) + "/" + name + ".f32", std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(state.data()),
                  static_cast<std::streamsize>(state.size() * sizeof(float)));
        if (!out) throw std::runtime_error("cannot write " + name + " to TINTERO_QWEN4_DUMP_DIR");
    }

    Vec embed_token(int token) {
        if (token < 0 || token >= vocab) {
            throw std::runtime_error("Qwen4 token ID outside vocabulary");
        }
        if (position >= context_length) {
            throw std::runtime_error("Qwen4 sequence exceeds model context length");
        }
        const Vec embed = weights.row("token_embd.weight", token);
        dump("embd", embed);
        Vec residual(static_cast<size_t>(streams) * width);
        for (int stream = 0; stream < streams; ++stream) {
            std::copy(embed.begin(), embed.end(), residual.data() + static_cast<size_t>(stream) * width);
        }

        return residual;
    }

    Vec advance(int token, bool read_head) {
        Vec residual = embed_token(token);
        for (int i = 0; i < static_cast<int>(layers.size()); ++i) {
            Layer& layer = layers[i];
            if (layer.has_ple) {
                residual = ple(weights, i, residual, token, position, layer.ple_state);
            }
#ifdef TINTERO_SYCL
            const auto& a = layer.attention_mixer;
            auto run_recurrent = [&] {
                if (!layer.is_recurrent || !a.merged || !weights.can_batch()) return false;
                auto input = weights.mixer_input(residual.size());
                a.normalize(residual, input.data());
                Vec inject;
                Vec output = weights.mix_recurrent(i, a.down, a.up, input, width, layer.recurrence, inject);
                if (output.empty()) return false;
                combine(residual, output, inject);
                return true;
            };
            if (!run_recurrent())
#endif
            {
                const Mix mixer = layer.attention_mixer.read(weights, residual);
                const Vec attention_output = layer.is_recurrent
                    ? recurrent(weights, i, mixer.hidden, layer.recurrence)
                    : attention(weights, i, mixer.hidden, position, layer.kv);
                combine(residual, attention_output, mixer.inject);
            }

#ifdef TINTERO_SYCL
            const auto& f = layer.ffn_mixer;
            if (streams > 1 && f.merged && weights.arch().moe && weights.can_batch()) {
                auto normalized = weights.mixer_input(residual.size());
                f.normalize(residual, normalized.data());
                Vec inject;
                Vec output = weights.mix_moe(i, f.down, f.up, normalized, width, inject);
                if (!output.empty()) {
                    combine(residual, output, inject);
                    continue;
                }
            }
#endif
            const Mix ffn = layer.ffn_mixer.read(weights, residual);
            combine(residual, weights.arch().moe ? moe(weights, i, ffn.hidden)
                                                 : swiglu_ffn(weights, i, ffn.hidden), ffn.inject);
            if (streams == 1) dump("blk." + std::to_string(i) + ".out", residual);
        }
        ++position;
        if (!read_head) return {};
        const Vec normalized = head.read(weights, residual).hidden;
        dump("final_norm", normalized);
        return normalized;
    }
};

Model::Model(Weights& weights) : impl_(std::make_unique<Impl>(weights)) {}
Model::~Model() = default;
void Model::reset() {
    impl_->position = 0;
    for (auto& layer : impl_->layers) {
        layer.recurrence = {};
        layer.kv = {};
        layer.ple_state = {};
    }
}
Vec Model::step(int token, bool logits) {
    auto hidden = impl_->advance(token, logits);
    return logits ? impl_->weights.mul(impl_->output, hidden) : Vec{};
}
#ifdef TINTERO_SYCL
size_t Model::prefill(std::span<const int> tokens) {
    if (tokens.empty()) return 0;
    // Use smaller kernels at the tail without padding KV or recurrent state.
    const size_t n = std::bit_floor(std::min(tokens.size(), Weights::prompt_batch));
    auto& m = *impl_;
    // Warm the cache and initialize layer state with a normal token first.
    if (!m.position || !Weights::is_prompt_batch(n) || !m.weights.can_batch()) {
        m.advance(tokens.front(), false);
        return 1;
    }
    if (size_t(m.context_length - m.position) < n)
        throw std::runtime_error("Qwen4 sequence exceeds model context length");
    // Reuse the packed mixer output across all layers of this chunk.
    Mix batch;
    std::vector<Vec> residuals(n);
    for (size_t t = 0; t < n; ++t) residuals[t] = m.embed_token(tokens[t]);
    const auto next_size = std::bit_floor(std::min(tokens.size() - n, Weights::prompt_batch));
    std::future<PleInputs> next_inputs;
    PleState* pending = nullptr;
    // Cross-token dependencies are local to one layer. Keep each layer's
    // causal operations in token order, sharing its dense weights across n.
    for (int i = 0; i < static_cast<int>(m.layers.size()); ++i) {
        auto& layer = m.layers[i];
        if (layer.has_ple && !ple_batch(m.weights, i, residuals, tokens.first(n), m.position, layer.ple_state)) {
            for (size_t t = 0; t < n; ++t)
                residuals[t] = ple(m.weights, i, residuals[t], tokens[t], m.position + t, layer.ple_state);
        }
        // PLE hashes depend only on token history. Read the next chunk
        // while the remaining layers run, joining before the prompt can expire.
        if (layer.has_ple && next_size >= 16) {
            pending = &layer.ple_state;
            const auto next = tokens.subspan(n, next_size);
            next_inputs = std::async([&m, pending, next] {
                return prepare_ple(m.weights, *pending, next, true);
            });
        }
        auto apply = [&](const Mixer& mixer, bool keep_hidden, auto project, auto single) {
            const bool resident = mixer.read_batch(m.weights, residuals, batch, keep_hidden);
            Vec outputs = project(Weights::PromptInput(batch.hidden, resident ? n * m.width : 0));
            const auto factors = std::span<const float>(batch.inject);
            if (outputs.empty()) {
                if (resident) m.weights.download_mixer(batch.hidden, n * m.width);
                // Scalar fallback updates the layer state in sequence order.
                for (size_t t = 0; t < n; ++t) {
                    const auto h = batch.hidden.begin() + t * m.width;
                    combine(residuals[t], single(Vec(h, h + m.width), t),
                            factors.subspan(t * m.streams, m.streams));
                }
                return;
            }
            tintero::intel::for_prompt_tokens(n, [&](size_t t) {
                combine(residuals[t], std::span(outputs).subspan(t * m.width, m.width),
                        factors.subspan(t * m.streams, m.streams));
            });
        };
        apply(layer.attention_mixer, layer.is_recurrent, [&](Weights::PromptInput x) {
            return layer.is_recurrent ? recurrent_batch(m.weights, i, x, layer.recurrence, n)
                                      : attention_batch(m.weights, i, x.host, m.position, layer.kv, n);
        }, [&](const Vec& x, size_t t) {
            return layer.is_recurrent ? recurrent(m.weights, i, x, layer.recurrence)
                                      : attention(m.weights, i, x, m.position + t, layer.kv);
        });
        apply(layer.ffn_mixer, true,
              [&](Weights::PromptInput x) { return m.weights.moe_batch(i, x, n); },
              [&](const Vec& x, size_t) { return moe(m.weights, i, x); });
    }
    if (pending) pending->prepared = next_inputs.get();
    m.position += n;
    return n;
}

int Model::greedy_step(int token) {
    return impl_->weights.greedy(impl_->output, impl_->advance(token, true));
}
#endif

} // namespace qwen4

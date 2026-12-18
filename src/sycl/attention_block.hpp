#pragma once

#include "projection.hpp"
#include "xmx_attention.hpp"
#include "qwen4/attention.hpp"
#include <algorithm>
#include <limits>
#include <optional>

namespace qwen4 {

// One sequence and one attention layer. The host indexer selects causal
// positions, while the full K/V rows remain in device memory in binary16.
struct SyclAttentionState {
    static constexpr size_t dim = 256;
    using KV = tintero::intel::DeviceBuffer<sycl::half>;
    std::optional<KV> cache;
    std::optional<tintero::intel::DeviceBuffer<int>> positions;
    tintero::intel::DeviceBuffer<float> params;

    SyclAttentionState(sycl::queue& q, const AttentionState& state)
        : params(q, 2 * dim + state.rope_freq.size()) {
        Vec host = state.q_norm;
        host.insert(host.end(), state.k_norm.begin(), state.k_norm.end());
        host.insert(host.end(), state.rope_freq.begin(), state.rope_freq.end());
        q.memcpy(params.data(), host.data(), host.size() * sizeof(float)).wait_and_throw();
    }

    void reserve(sycl::queue& q, const AttentionState& state, size_t selected, size_t batch) {
        const size_t stride = 2 * dim * state.kv_heads;
        const size_t size = stride * state.positions;
        if (!cache || size + batch * stride > cache->size()) {
            KV next(q, std::max(cache ? cache->size() * 2 : 16 * stride, 2 * batch * stride));
            if (size)
                q.memcpy(next.data(), cache->data(), size * sizeof(sycl::half)).wait_and_throw();
            cache.emplace(std::move(next));
        }
        if (selected && (!positions || positions->size() < selected))
            positions.emplace(q, 2 * selected);
    }

    void attend(sycl::queue& q, const AttentionState& state, size_t first_pos, size_t batch,
                size_t pitch, const int* selected,
                const float* qg, const float* k, const float* v, float* work, float* scores,
                sycl::half* split, size_t full, sycl::half* gathered, bool subgroup32, bool xmx8) {
        const size_t heads = state.heads, kv_heads = state.kv_heads;
        const size_t width = dim * kv_heads;
        const size_t pairs = state.rope_freq.size();
        const size_t hidden = heads * dim;
        const size_t pool = state.pool_size, budget = pool * state.top_pools;
        // A sparse row has all selected complete pools plus its partial pool.
        auto length = [=, sparse = selected != nullptr](size_t token) {
            const size_t n = first_pos + token + 1;
            return sparse ? budget + n % pool : n;
        };
        const float eps = state.epsilon;
        const auto* norm = params.data();
        auto* kv = cache->data();
        const int* ids = nullptr;
        if (selected) {
            q.memcpy(positions->data(), selected, batch * pitch * sizeof(int));
            ids = positions->data();
        }

        // Read the original vectors throughout the split-half rotation. The
        // scratch query and new cache row are separate from the projections.
        q.parallel_for(sycl::nd_range<2>({batch, (heads + kv_heads) * dim}, {1, dim}), [=](sycl::nd_item<2> it) {
            const size_t token = it.get_group(0), position = first_pos + token;
            const size_t h = it.get_group(1), i = it.get_local_id(1);
            const bool query = h < heads;
            const auto* src = query ? qg + 2 * (token * hidden + h * dim)
                                    : k + token * width + (h - heads) * dim;
            const auto* gamma = query ? norm : norm + dim;
            const float energy = sycl::reduce_over_group(it.get_group(), src[i] * src[i], sycl::plus<float>());
            const float inv = 1.0f / sycl::sqrt(energy / dim + eps);
            float value = src[i] * inv * gamma[i];
            if (i < 2 * pairs) {
                const size_t first = i < pairs ? i : i - pairs;
                const size_t other = i < pairs ? i + pairs : first;
                const float theta = float(position) * norm[2 * dim + first];
                const float peer = src[other] * inv * gamma[other];
                value = sycl::cos(theta) * value + sycl::sin(theta) * (i < pairs ? -peer : peer);
            }
            if (query) {
                work[token * hidden + h * dim + i] = value;
            } else {
                const size_t j = (h - heads) * dim + i;
                kv[2 * position * width + j] = sycl::half(value);
                kv[(2 * position + 1) * width + j] = sycl::half(v[token * width + j]);
            }
        });

        constexpr size_t lanes = 32;
        const bool tiled = subgroup32 && (heads / kv_heads) % 4 == 0 && pitch >= (batch == 1 ? 16 : 256);
        if (tiled) {
            // Reuse a key across query heads and each query across
            // consecutive selections. Preserve each lane's channel order.
            auto score = [&]<size_t shared, size_t keys>() {
                const size_t tiles = (pitch + keys - 1) / keys;
                q.parallel_for(sycl::nd_range<3>({batch, heads / shared, tiles * lanes}, {1, 1, lanes}),
                               [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
                    const size_t token = it.get_group(0), h = it.get_group(1) * shared;
                    const size_t lane = it.get_local_id(2), j = it.get_group(2) * keys;
                    const size_t visible = length(token);
                    if (j >= visible) return;
                    const auto* base = kv + h / (heads / kv_heads) * dim;
                    const sycl::half* rows[keys];
#pragma unroll
                    for (size_t r = 0; r < keys; ++r) {
                        // Repeat the first valid key in an incomplete tile.
                        const size_t index = j + r < visible ? j + r : j;
                        const size_t pos = ids ? size_t(ids[token * pitch + index]) : index;
                        rows[r] = base + 2 * pos * width;
                    }
                    // During sparse decode the first group of query heads
                    // for each KV head also packs its selected values. Keep
                    // all rows of a 16-column XMX strip contiguous.
                    if (gathered && h % (heads / kv_heads) == 0) {
                        constexpr size_t tile = tintero::intel::xmx_tile;
#pragma unroll
                        for (size_t r = 0; r < keys; ++r) {
                            if (j + r >= full) continue;
#pragma unroll
                            for (size_t i = lane; i < dim; i += lanes) {
                                const size_t col = h / (heads / kv_heads) * dim + i;
                                const size_t strip = col / tile * tile * full;
                                gathered[strip + (j + r) * tile + col % tile] = rows[r][width + i];
                            }
                        }
                    }
                    float dots[keys][shared] = {};
#pragma unroll
                    for (size_t i = lane; i < dim; i += lanes) {
                        float values[keys];
#pragma unroll
                        for (size_t r = 0; r < keys; ++r) values[r] = float(rows[r][i]);
#pragma unroll
                        for (size_t t = 0; t < shared; ++t) {
                            const float query = work[token * hidden + (h + t) * dim + i];
#pragma unroll
                            for (size_t r = 0; r < keys; ++r) dots[r][t] += query * values[r];
                        }
                    }
#pragma unroll
                    for (size_t t = 0; t < shared; ++t) {
#pragma unroll
                        for (size_t r = 0; r < keys; ++r) {
                            float dot = sycl::reduce_over_group(it.get_sub_group(), dots[r][t], sycl::plus<float>());
                            if (!lane && j + r < visible)
                                scores[(token * heads + h + t) * pitch + j + r] = dot * (1.0f / 16.0f);
                        }
                    }
                });
            };
            if (batch > 1 && (heads / kv_heads) % 8 == 0) score.template operator()<8, 4>();
            else if (batch == 1) score.template operator()<4, 2>();
            else score.template operator()<4, 1>();
        } else {
            q.parallel_for(sycl::nd_range<2>({batch, heads * pitch * lanes}, {1, lanes}), [=](sycl::nd_item<2> it) {
                const size_t token = it.get_group(0), index = it.get_group(1), lane = it.get_local_id(1);
                const size_t h = index / pitch, j = index % pitch;
                if (j >= length(token)) return;
                const size_t pos = ids ? size_t(ids[token * pitch + j]) : j;
                const auto* key = kv + 2 * pos * width + h / (heads / kv_heads) * dim;
                float dot = 0;
                for (size_t i = lane; i < dim; i += lanes)
                    dot += work[token * hidden + h * dim + i] * float(key[i]);
                dot = sycl::reduce_over_group(it.get_group(), dot, sycl::plus<float>());
                if (lane == 0) scores[token * heads * pitch + index] = dot * (1.0f / 16.0f);
            });
        }

        constexpr size_t group = 128;
        q.parallel_for(sycl::nd_range<2>({batch, heads * group}, {1, group}), [=](sycl::nd_item<2> it) {
            const size_t token = it.get_group(0), h = token * heads + it.get_group(1);
            const size_t visible = length(token);
            auto* row = scores + h * pitch;
            const size_t lane = it.get_local_id(1);
            float peak = -std::numeric_limits<float>::infinity();
            for (size_t j = lane; j < visible; j += group) peak = sycl::fmax(peak, row[j]);
            peak = sycl::reduce_over_group(it.get_group(), peak, sycl::maximum<float>());
            float total = 0;
            for (size_t j = lane; j < visible; j += group) {
                row[j] = sycl::exp(row[j] - peak);
                total += row[j];
            }
            total = sycl::reduce_over_group(it.get_group(), total, sycl::plus<float>());
            for (size_t j = lane; j < visible; j += group) {
                const float p = row[j] / total;
                if (j < full) {
                    // Store the FP16 rounding residual separately to retain
                    // small probabilities in the FP32 matrix accumulation.
                    const size_t index = 2 * h * full + j;
                    const sycl::half hi(p);
                    split[index] = hi;
                    split[index + full] = sycl::half(p - float(hi));
                } else {
                    row[j] = p;
                }
            }
        });

        // Queries have no further readers. Reuse their space for the result.
        if (full) {
            // Keep the compact V buffer for single-token decode only.
            if (gathered && !tiled) {
                q.parallel_for(sycl::range<2>(batch, full * width), [=](sycl::id<2> id) {
                    const size_t i = id[1], pos = ids[id[0] * pitch + i / width];
                    gathered[id[0] * full * width + i] = kv[(2 * pos + 1) * width + i % width];
                });
            }
            auto values = [&]<size_t M>() {
                if (gathered && tiled) {
                    tintero::intel::xmx_attention_values<M, false, true>(q, heads, kv_heads, dim, full,
                        gathered, tintero::intel::xmx_tile, split, work, batch, nullptr, 0);
                } else if (ids && !gathered) {
                    tintero::intel::xmx_attention_values<M, true>(q, heads, kv_heads, dim, full,
                        kv + width, 2 * width, split, work, batch, ids, pitch);
                } else {
                    tintero::intel::xmx_attention_values<M, false>(q, heads, kv_heads, dim, full,
                        gathered ? gathered : kv + width, gathered ? width : 2 * width,
                        split, work, batch, nullptr, 0);
                }
            };
            if (batch > 1 && xmx8 && (heads / kv_heads) % 8 == 0) values.template operator()<8>();
            else values.template operator()<4>();
        }
        q.parallel_for(sycl::range<2>(batch, hidden), [=](sycl::id<2> id) {
            const size_t token = id[0], i = id[1], h = i / dim, visible = length(token);
            const size_t offset = h / (heads / kv_heads) * dim + i % dim;
            float sum = full ? work[token * hidden + i] : 0.0f;
            for (size_t j = full; j < visible; ++j) {
                const size_t pos = ids ? size_t(ids[token * pitch + j]) : j;
                sum += scores[(token * heads + h) * pitch + j] * float(kv[(2 * pos + 1) * width + offset]);
            }
            const size_t gate = 2 * (token * hidden + h * dim) + dim + i % dim;
            work[token * hidden + i] = sum / (1.0f + sycl::exp(-qg[gate]));
        });
    }
};

} // namespace qwen4

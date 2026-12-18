#include "projection.hpp"
#include "qwen4/weight_codec.hpp"
#include "ik2/gguf_reader.hpp"
#include <algorithm>
#include <bit>
#include <cstring>
#include <memory>
#include <stdexcept>
#if __has_include(<sycl/ext/intel/experimental/grf_size_properties.hpp>)
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/device_architecture.hpp>
#endif

namespace tintero::intel {
namespace {

// Decode a weight once for all prompt columns. Each accumulator follows
// exactly the same channel order and lane reduction as a single input.
template<size_t N>
struct Dots {
    float sums[N] = {};
    void add(float weight, const float* x, size_t width, size_t i) {
#pragma unroll
        for (size_t t = 0; t < N; ++t) sums[t] += weight * x[t * width + i];
    }
};

// Each lane consumes eight values per Q6_K block in column order. Reuse
// the half scale and packed low/high bits across groups of 32 columns.
template<size_t N = 1>
Dots<N> q6_dot(const uint8_t* data, const float* x, size_t width, size_t lane) {
    Dots<N> sum;
    for (size_t b = 0; b < width / 256; ++b) {
        const auto* p = data + b * 210;
        const float d = qwen4::half_at(p + 208);
        for (int half = 0; half < 2; ++half) {
            const int lo0 = p[half * 64 + lane];
            const int lo1 = p[half * 64 + 32 + lane];
            const int hi = p[128 + half * 32 + lane];
            // Each pair of signed scales covers one group of 32 columns.
            // Block stride is 210 bytes, so use unaligned word loads.
            const auto* scales = p + 192 + 8 * half;
            uint32_t first, second;
            std::memcpy(&first, scales, 4);
            std::memcpy(&second, scales + 4, 4);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int group = half * 4 + g;
                const int low = ((g % 2 ? lo1 : lo0) >> (4 * (g / 2))) & 15;
                const int high = (hi >> (2 * g)) & 3;
                const int s = int8_t((g < 2 ? first : second) >> (16 * (g % 2) + 8 * (lane / 16)));
                sum.add(d * s * ((low | (high << 4)) - 32), x, width, b * 256 + group * 32 + lane);
            }
        }
    }
    return sum;
}

// XXS sign/scale words have only two-byte alignment. Two halfword
// loads avoid the cost of assembling four separate bytes on the B50.
uint32_t xxs_aux(const uint8_t* p) {
    uint16_t lo, hi;
    std::memcpy(&lo, p, sizeof(lo));
    std::memcpy(&hi, p + 2, sizeof(hi));
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

// Expand four sign bits to the low bit of each byte. The magnitudes
// are nonzero, so negating a byte this way cannot carry into its neighbour.
uint32_t signed_grid(uint32_t grid, uint32_t signs) {
    const uint32_t mask = ((signs & 15u) * 0x00204081u) & 0x01010101u;
    return (grid ^ (mask * 255u)) + mask;
}

uint32_t even_parity(uint32_t signs) {
    return signs | ((sycl::popcount(signs) & 1u) << 7);
}

// Each lane owns an eight-weight code. Read its scale, signs and grid
// indices once, then expand both packed words in channel order.
template<qwen4::Quant quant>
std::array<float, 8> iq_values(const uint8_t* p, unsigned lane) {
    using namespace qwen4::iq_lowbit;
    const unsigned group = lane / 4;
    const unsigned sub = lane % 4;
    std::array<float, 8> values;
    uint32_t lo, hi, signs = 0;
    float d, delta = 0;
    if constexpr (quant == qwen4::QUANT_IQ3_S) {
        const unsigned h = p[66 + group] >> (2 * sub);
        uint16_t codes;
        std::memcpy(&codes, p + 2 + 2 * lane, sizeof(codes));
        lo = h_iq3s_grid[(codes & 255) | ((h & 1) << 8)];
        hi = h_iq3s_grid[(codes >> 8) | ((h & 2) << 7)];
        signs = p[74 + lane];
        const unsigned sc = (p[106 + group / 2] >> (4 * (group % 2))) & 15;
        d = qwen4::half_at(p) * float(1 + 2 * sc);
    } else if constexpr (quant == qwen4::QUANT_IQ3_XXS) {
        const uint32_t aux = xxs_aux(p + 66 + group * 4);
        signs = even_parity((aux >> (7 * sub)) & 127);
        lo = qwen4::q4_iq3xxs_grid_at(p[2 + 2 * lane]);
        hi = qwen4::q4_iq3xxs_grid_at(p[3 + 2 * lane]);
        d = qwen4::half_at(p) * (0.5f + float(aux >> 28)) * 0.5f;
    } else {
        uint64_t grid;
        if constexpr (quant == qwen4::QUANT_IQ2_S) {
            const unsigned h = (p[66 + group] >> (2 * sub)) & 3;
            grid = h_iq2s_grid[p[2 + lane] | (h << 8)];
            signs = p[34 + lane];
            const unsigned sc = (p[74 + group] >> (4 * (sub / 2))) & 15;
            d = qwen4::half_at(p) * (0.5f + float(sc)) * 0.25f;
        } else if constexpr (quant == qwen4::QUANT_IQ2_XS) {
            const uint32_t code = u16_at(p + 2 + 2 * lane);
            grid = h_iq2xs_grid[code & 511];
            signs = even_parity(code >> 9);
            const unsigned sc = (p[66 + group] >> (4 * (sub / 2))) & 15;
            d = qwen4::half_at(p) * (0.5f + float(sc)) * 0.25f;
        } else if constexpr (quant == qwen4::QUANT_IQ2_XXS) {
            const auto* q = p + 2 + group * 8;
            const uint32_t aux = xxs_aux(q + 4);
            grid = h_iq2xxs_grid[q[sub]];
            signs = even_parity((aux >> (7 * sub)) & 127);
            d = qwen4::half_at(p) * (0.5f + float(aux >> 28)) * 0.25f;
        } else {
            static_assert(quant == qwen4::QUANT_IQ1_M);
            // IQ1_M stores the half scale in four high nibbles.
            const auto* sc = p + 48;
            const uint16_t bits = (sc[1] >> 4) | (sc[3] & 0xf0) |
                                  ((sc[5] & 0xf0) << 4) | ((sc[7] & 0xf0) << 8);
            const unsigned s = u16_at(sc + 2 * (group / 2));
            d = half_bits_to_float(bits) * float(1 + 2 * ((s >> (3 * ((lane / 2) % 4))) & 7));
            const unsigned h = p[32 + lane / 2] >> (4 * (lane % 2));
            grid = h_iq1s_grid[p[lane] | ((h & 7) << 8)];
            delta = (h & 8) ? -0.125f : 0.125f;
        }
        lo = uint32_t(grid);
        hi = uint32_t(grid >> 32);
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        uint32_t word = k ? hi : lo;
        if constexpr (quant != qwen4::QUANT_IQ1_M)
            word = signed_grid(word, signs >> (4 * k));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = float(int8_t(word >> (8 * j)));
            if constexpr (quant == qwen4::QUANT_IQ1_M) v += delta;
            values[4 * k + j] = d * v;
        }
    }
    return values;
}

// Reuse each activation across adjacent rows in tiled IQ projections.
// Keep separate accumulators so neither the dot order nor the subgroup
// reduction changes. Single-row projections also use this helper.
template<qwen4::Quant quant, size_t Rows, size_t N>
std::array<Dots<N>, Rows> iq_dot(const uint8_t* p, size_t stride,
                                 const std::array<const float*, N>& inputs,
                                 size_t width, unsigned lane) {
    constexpr int bytes = quant == qwen4::QUANT_IQ3_XXS ? 98 : qwen4::iq_lowbit::block_bytes(quant);
    std::array<Dots<N>, Rows> sums;
    for (unsigned base = 0; base < width; base += 256, p += bytes) {
        std::array<std::array<float, 8>, Rows> weights;
#pragma unroll
        for (size_t r = 0; r < Rows; ++r) weights[r] = iq_values<quant>(p + r * stride, lane);
#pragma unroll
        for (size_t t = 0; t < N; ++t) {
            // The eight contiguous channels owned by this lane are shared
            // by every row. Single-row callers can have unaligned inputs.
            const float* src = inputs[t] + base + lane * 8;
            sycl::float8 xs;
            if constexpr (Rows == 1) {
#pragma unroll
                for (size_t j = 0; j < 8; ++j) xs[j] = src[j];
            } else {
                // Tiled IQ inputs start on a float8 boundary. Blocks
                // contain 256 channels and each lane advances by eight.
                std::memcpy(&xs, std::assume_aligned<sizeof(xs)>(src), sizeof(xs));
            }
#pragma unroll
            for (size_t j = 0; j < 8; ++j) {
#pragma unroll
                for (size_t r = 0; r < Rows; ++r) sums[r].sums[t] += weights[r][j] * xs[j];
            }
        }
    }
    return sums;
}

// Each lane owns one channel in each of the eight 32-channel groups.
template<qwen4::Quant quant>
std::array<float, 8> k_values(const uint8_t* p, size_t lane) {
    std::array<float, 8> w;
    const float d = qwen4::half_at(p + (quant == qwen4::QUANT_Q6_K ? 208 : 0));
    if constexpr (quant == qwen4::QUANT_Q6_K) {
        // Each 128-channel half has four groups sharing the same high byte.
#pragma unroll
        for (size_t g = 0; g < 8; ++g) {
            const int lo = (p[(g / 4) * 64 + (g % 2) * 32 + lane] >> (4 * ((g / 2) % 2))) & 15;
            const int hi = (p[128 + (g / 4) * 32 + lane] >> (2 * (g % 4))) & 3;
            const int scale = int8_t(p[192 + 2 * g + lane / 16]);
            w[g] = d * scale * ((lo | (hi << 4)) - 32);
        }
    } else if constexpr (quant == qwen4::QUANT_IQ4_XS) {
        const int high = p[2] | (p[3] << 8);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int s = ((p[4 + g / 2] >> (4 * (g % 2))) & 15) | (((high >> (2 * g)) & 3) << 4);
            const int idx = (p[8 + 16 * g + lane % 16] >> (4 * (lane / 16))) & 15;
            constexpr int8_t values[] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                         1, 13, 25, 38, 53, 69, 89, 113};
            const int v = values[idx];
            w[g] = d * (s - 32) * v;
        }
    } else {
        constexpr bool q5 = quant == qwen4::QUANT_Q5_K;
        static_assert(q5 || quant == qwen4::QUANT_Q4_K);
        const float m = qwen4::half_at(p + 2);
        uint32_t scales[3];
        std::memcpy(scales, p + 4, sizeof(scales));
        const auto* low = p + (q5 ? 48 : 16);
        const int high = q5 ? p[16 + lane] : 0;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            // Q4_K and Q5_K share the same six-bit scales and minima.
            const int shift = 8 * (g % 4);
            const int a0 = (scales[0] >> shift) & 255;
            const int z0 = (scales[1] >> shift) & 255;
            const int az = (scales[2] >> shift) & 255;
            const int a = g < 4 ? a0 & 63 : (az & 15) | ((a0 >> 6) << 4);
            const int z = g < 4 ? z0 & 63 : (az >> 4) | ((z0 >> 6) << 4);
            int q = (low[(g / 2) * 32 + lane] >> (4 * (g % 2))) & 15;
            if constexpr (q5) q |= ((high >> g) & 1) << 4;
            w[g] = d * a * q - m * z;
        }
    }
    return w;
}

template<size_t N = 1>
Dots<N> iq4_dot(const uint8_t* data, const float* x, size_t width, size_t lane) {
    Dots<N> sum;
    for (size_t base = 0; base < width; base += 256) {
        const auto w = k_values<qwen4::QUANT_IQ4_XS>(data + (base / 256) * 136, lane);
#pragma unroll
        for (int g = 0; g < 8; ++g) sum.add(w[g], x, width, base + g * 32 + lane);
    }
    return sum;
}

template<qwen4::Quant quant, size_t lanes = 32, size_t N = 1>
Dots<N> block_dot(const uint8_t* data, const float* x, size_t width, size_t lane) {
    constexpr bool q8 = quant == qwen4::QUANT_Q8_0;
    constexpr bool q5 = quant == qwen4::QUANT_Q5_K;
    static_assert(q8 || ((q5 || quant == qwen4::QUANT_Q4_K) && lanes == 32));
    constexpr size_t block = q8 ? 32 : 256;
    constexpr size_t bytes = q8 ? 34 : (q5 ? 176 : 144);
    Dots<N> sum;
#pragma unroll 4
    for (size_t b = lane / 32; b < width / block; b += lanes / 32) {
        const auto* p = data + b * bytes;
        if constexpr (q8) {
            const float d = qwen4::half_at(p);
            sum.add(d * static_cast<int8_t>(p[2 + lane % 32]), x, width, b * block + lane % 32);
        } else {
            const auto w = k_values<quant>(p, lane);
#pragma unroll
            for (int g = 0; g < 8; ++g) sum.add(w[g], x, width, b * block + g * 32 + lane);
        }
    }
    return sum;
}

#ifdef SYCL_EXT_INTEL_GRF_SIZE
// Four adjacent rows share each activation. With eight prompt tokens the
// 32 FP32 accumulators and decoded weights fit in the large BMG register file.
template<qwen4::Quant quant>
sycl::event k_prompt(sycl::queue& queue, const uint8_t* data, const float* inputs, float* y,
                     size_t width, size_t rows, size_t stride, size_t tokens) {
    namespace ex = sycl::ext::oneapi::experimental;
    constexpr size_t height = 4, columns = 8;
    constexpr size_t bytes = quant == qwen4::QUANT_Q4_K ? 144 : quant == qwen4::QUANT_Q5_K ? 176 :
                             quant == qwen4::QUANT_Q6_K ? 210 : 136;
    return queue.parallel_for(sycl::nd_range<2>({tokens / columns, rows / height * 32}, {1, 32}),
                              ex::properties{sycl::ext::intel::experimental::grf_size<256>},
                              [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
        const size_t row = it.get_group(1) * height, lane = it.get_local_id(1), start = it.get_group(0) * columns;
        Dots<columns> acc[height];
        for (size_t base = 0; base < width; base += 256) {
            std::array<std::array<float, 8>, height> w;
#pragma unroll
            for (size_t r = 0; r < height; ++r)
                w[r] = k_values<quant>(data + (row + r) * stride + (base / 256) * bytes, lane);
#pragma unroll
            for (size_t g = 0; g < 8; ++g) {
#pragma unroll
                for (size_t t = 0; t < columns; ++t) {
                    const float x = inputs[(start + t) * width + base + g * 32 + lane];
#pragma unroll
                    for (size_t r = 0; r < height; ++r) acc[r].sums[t] += w[r][g] * x;
                }
            }
        }
#pragma unroll
        for (size_t t = 0; t < columns; ++t) {
            sycl::float4 values;
#pragma unroll
            for (size_t r = 0; r < height; ++r)
                values[r] = sycl::reduce_over_group(it.get_sub_group(), acc[r].sums[t], sycl::plus<float>());
            if (!lane) {
                auto dst = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                    sycl::access::decorated::no>(y + (start + t) * rows + row);
                values.store(0, dst);
            }
        }
    });
}
#endif

// Wide mixers, expert routers and recurrent controls split each dot
// across 256 lanes. Reuse each activation across four rows without
// changing channel order or the BMG G21 single-token reduction tree.
template<qwen4::Quant quant, size_t N>
sycl::event wide_prompt(sycl::queue& queue, const uint8_t* data, const float* inputs, float* y,
                        size_t width, size_t rows, size_t stride, size_t tiles) {
    constexpr size_t height = 4, lanes = 256;
    const sycl::nd_range<2> range({tiles, rows / height * lanes}, {1, lanes});
    constexpr size_t groups = lanes / 32;
    return queue.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> partials(height * N * groups, cgh);
        cgh.parallel_for(range, [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            const size_t row = it.get_group(1) * height, start = it.get_group(0) * N, lane = it.get_local_id(1);
            Dots<N> acc[height];
#pragma unroll 2
            for (size_t j = lane; j < width; j += lanes) {
                float w[height];
#pragma unroll
                for (size_t r = 0; r < height; ++r)
                    w[r] = qwen4::unpack<quant>(data + (row + r) * stride, int(j));
#pragma unroll
                for (size_t t = 0; t < N; ++t) {
                    const float x = inputs[(start + t) * width + j];
#pragma unroll
                    for (size_t r = 0; r < height; ++r) acc[r].sums[t] += w[r] * x;
                }
            }
            // Publish all the subgroup sums before a single work-group
            // barrier. Each of the first height * N lanes finishes one dot.
            const auto sg = it.get_sub_group();
#pragma unroll
            for (size_t r = 0; r < height; ++r) {
#pragma unroll
                for (size_t t = 0; t < N; ++t) {
                    const float v = sycl::reduce_over_group(sg, acc[r].sums[t], sycl::plus<float>());
                    if (sg.leader()) partials[(r * N + t) * groups + sg.get_group_linear_id()] = v;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
            if (lane < height * N) {
                // Match the eight-subgroup FP32 tree (distances 4, 2, 1).
                const size_t i = lane * groups;
                const float a = partials[i] + partials[i + 4];
                const float b = partials[i + 1] + partials[i + 5];
                const float c = partials[i + 2] + partials[i + 6];
                const float d = partials[i + 3] + partials[i + 7];
                y[(start + lane % N) * rows + row + lane / N] = (a + c) + (b + d);
            }
        });
    });
}

// Adjacent dense rows share the input channels. Each lane keeps
// the same channel order and subgroup reduction as the single-row path.
template<qwen4::Quant quant>
sycl::event dense_rows(sycl::queue& queue, const uint8_t* data, const float* x, float* y,
                       size_t width, size_t rows, size_t stride) {
    constexpr bool q8 = quant == qwen4::QUANT_Q8_0;
    constexpr size_t height = quant == qwen4::QUANT_IQ4_XS ? 4 : 2;
    constexpr size_t bytes = quant == qwen4::QUANT_Q4_K ? 144 : quant == qwen4::QUANT_Q5_K ? 176 : 136;
    return queue.parallel_for(sycl::nd_range<1>(rows / height * 32, 32),
                              [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const unsigned lane = it.get_local_id(0), row = it.get_group(0) * height;
        float sums[height] = {};
        if constexpr (q8) {
            // The rank-256 mixer has eight blocks per row.
#pragma unroll
            for (unsigned j = lane; j < 256; j += 32) {
                const float v = x[j];
#pragma unroll
                for (size_t r = 0; r < height; ++r)
                    sums[r] += qwen4::unpack<quant>(data + (row + r) * (8 * 34), j) * v;
            }
        } else {
#pragma unroll 1
            for (unsigned b = 0; b < width / 256; ++b) {
                float xs[8];
#pragma unroll
                for (size_t j = 0; j < 8; ++j) xs[j] = x[b * 256 + j * 32 + lane];
#pragma unroll
                for (size_t r = 0; r < height; ++r) {
                    const auto offset = static_cast<uint32_t>((row + r) * stride + b * bytes);
                    const auto w = k_values<quant>(data + offset, lane);
#pragma unroll
                    for (size_t j = 0; j < 8; ++j) sums[r] += w[j] * xs[j];
                }
            }
        }
#pragma unroll
        for (size_t r = 0; r < height; ++r) {
            const float v = sycl::reduce_over_group(it.get_sub_group(), sums[r], sycl::plus<float>());
            if (!lane) y[row + r] = v;
        }
    });
}

// The common single-token projections have fixed channel counts. Keep
// their packed GGUF rows and the lane order used by the general kernels.
template<qwen4::Quant quant, size_t width, size_t lanes>
sycl::event fixed_dot(sycl::queue& queue, const uint8_t* data, const float* x, float* y, size_t rows) {
    constexpr bool q8 = quant == qwen4::QUANT_Q8_0;
    constexpr bool q6 = quant == qwen4::QUANT_Q6_K;
    static_assert(q8 || q6 || quant == qwen4::QUANT_F32 || quant == qwen4::QUANT_BF16);
    constexpr size_t stride = q8 ? width / 32 * 34 : q6 ? width / 256 * 210 :
                              width * (quant == qwen4::QUANT_F32 ? 4 : 2);
    return queue.parallel_for(sycl::nd_range<1>(rows * lanes, lanes),
                              [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
        const size_t row = it.get_group(0);
        const unsigned lane = it.get_local_id(0);
        const auto* p = data + row * stride;
        float sum = 0;
        if constexpr (q6) {
            sum = q6_dot(p, x, width, lane).sums[0];
        } else {
#pragma unroll 8
            for (unsigned j = lane; j < width; j += lanes)
                sum += qwen4::unpack<quant>(p, int(j)) * x[j];
        }
        if constexpr (lanes == 32)
            sum = sycl::reduce_over_group(it.get_sub_group(), sum, sycl::plus<float>());
        else
            sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
        if (!lane) y[row] = sum;
    });
}

// The first work-group dimension covers independent column tiles in a prompt chunk.
template<qwen4::Quant quant, size_t n, bool mixer_up = false>
bool dense_prompt(sycl::queue& queue, const uint8_t* data, const float* inputs, float* y,
                  size_t input_width, size_t rows, size_t row_bytes, size_t tiles, sycl::event& done) {
    // The rank-256 Q8_0 mixer has exactly eight 34-byte blocks per row.
    static_assert(!mixer_up || quant == qwen4::QUANT_Q8_0);
    const size_t width = mixer_up ? 256 : input_width;
    const size_t stride = mixer_up ? 8 * 34 : row_bytes;
    constexpr bool q8 = quant == qwen4::QUANT_Q8_0;
    constexpr bool control = quant == qwen4::QUANT_F32 || quant == qwen4::QUANT_BF16;
    if constexpr (q8 || control) {
        const bool wide = q8 ? width >= 4096 && rows <= 512 : width >= 2048 && rows <= 256;
        if (wide && queue.get_device().get_info<sycl::info::device::max_work_group_size>() >= 256) {
#ifdef SYCL_EXT_INTEL_GRF_SIZE
            if constexpr (n <= 8) {
                namespace ex = sycl::ext::oneapi::experimental;
                if (rows % 4 == 0 &&
                    queue.get_device().ext_oneapi_architecture_is(ex::architecture::intel_gpu_bmg_g21)) {
                    done = wide_prompt<quant, n>(queue, data, inputs, y, width, rows, stride, tiles);
                    return true;
                }
            }
#endif
            done = queue.parallel_for(sycl::nd_range<2>({tiles, rows * 256}, {1, 256}), [=](sycl::nd_item<2> it) {
                const size_t row = it.get_group(1), lane = it.get_local_id(1), start = it.get_group(0) * n;
                const auto* p = data + row * stride;
                Dots<n> acc;
                if constexpr (q8) acc = block_dot<quant, 256, n>(p, inputs + start * width, width, lane);
                else for (size_t j = lane; j < width; j += 256)
                    acc.add(qwen4::unpack<quant>(p, int(j)), inputs + start * width, width, j);
#pragma unroll
                for (size_t t = 0; t < n; ++t) {
                    float v = sycl::reduce_over_group(it.get_group(), acc.sums[t], sycl::plus<float>());
                    if (!lane) y[(start + t) * rows + row] = v;
                }
            });
            return true;
        }
        // Reuse a column load across four adjacent output rows.
        // Odd shapes use the generic per-slot kernel below.
        constexpr size_t height = 4;
        if (rows % height) return false;
        const sycl::nd_range<2> range({tiles, rows / height * 32}, {1, 32});
        auto kernel = [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            const size_t row = it.get_group(1) * height, lane = it.get_local_id(1), start = it.get_group(0) * n;
            Dots<n> acc[height];
            for (size_t j = lane; j < width; j += 32) {
                float w[height];
#pragma unroll
                for (size_t r = 0; r < height; ++r)
                    w[r] = qwen4::unpack<quant>(data + (row + r) * stride, int(j));
#pragma unroll
                for (size_t t = 0; t < n; ++t) {
                    const float x = inputs[(start + t) * width + j];
#pragma unroll
                    for (size_t r = 0; r < height; ++r) acc[r].sums[t] += w[r] * x;
                }
            }
#pragma unroll
            for (size_t r = 0; r < height; ++r) {
#pragma unroll
                for (size_t t = 0; t < n; ++t) {
                    float v = sycl::reduce_over_group(it.get_sub_group(), acc[r].sums[t], sycl::plus<float>());
                    if (!lane) y[(start + t) * rows + row + r] = v;
                }
            }
        };
#ifdef SYCL_EXT_INTEL_GRF_SIZE
        if constexpr (q8 && n == 16) {
            namespace ex = sycl::ext::oneapi::experimental;
            done = queue.parallel_for(range, ex::properties{sycl::ext::intel::experimental::grf_size<256>}, kernel);
        } else
#endif
        {
            done = queue.parallel_for(range, kernel);
        }
        return true;
    }
    if constexpr (quant == qwen4::QUANT_Q4_K || quant == qwen4::QUANT_Q5_K ||
                  quant == qwen4::QUANT_Q6_K || quant == qwen4::QUANT_IQ4_XS) {
        done = queue.parallel_for(sycl::nd_range<2>({tiles, rows * 32}, {1, 32}),
                                  [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
            const size_t row = it.get_group(1), lane = it.get_local_id(1), start = it.get_group(0) * n;
            const auto* p = data + row * stride;
            Dots<n> acc;
            if constexpr (quant == qwen4::QUANT_Q6_K) acc = q6_dot<n>(p, inputs + start * width, width, lane);
            else if constexpr (quant == qwen4::QUANT_IQ4_XS) acc = iq4_dot<n>(p, inputs + start * width, width, lane);
            else acc = block_dot<quant, 32, n>(p, inputs + start * width, width, lane);
#pragma unroll
            for (size_t t = 0; t < n; ++t) {
                float v = sycl::reduce_over_group(it.get_sub_group(), acc.sums[t], sycl::plus<float>());
                if (!lane) y[(start + t) * rows + row] = v;
            }
        });
        return true;
    }
    return false;
}

} // namespace

sycl::event project(sycl::queue& queue, uint32_t type, size_t width,
                    std::span<const uint8_t> weights, const DeviceBuffer<float>& input,
                    std::span<float> output, size_t rows, const Routes& routes) {
    int block, bytes;
    if (!strata::block_geometry(type, block, bytes) || !rows || rows > INT32_MAX ||
        !width || width > INT32_MAX || width % block ||
        !routes.count || routes.count > routes.ids.size() ||
        !routes.tokens || routes.count % routes.tokens || routes.count / routes.tokens > Routes::max_active ||
        (routes.tokens > 1 && !routes.subgroup32) ||
        input.size() < width * (routes.separate_inputs ? routes.count : routes.tokens) ||
        output.size() < rows * routes.count || input.data() == output.data())
        throw std::invalid_argument("Invalid SYCL matrix format or dimensions");
    const size_t stride = width / block * bytes;
    if (weights.size() % stride || (weights.size() / stride) % rows)
        throw std::invalid_argument("Invalid SYCL matrix length");
    const size_t matrices = weights.size() / stride / rows;
    for (size_t i = 0; i < routes.count; ++i)
        if (routes.ids[i] < 0 || size_t(routes.ids[i]) >= matrices)
            throw std::invalid_argument("Invalid SYCL expert index");
    const auto* data = weights.data();
    const float* inputs = input.data();
    float* y = output.data();
    sycl::event done;
    qwen4::dispatch(type, [&](auto format) {
        constexpr auto quant = decltype(format)::value;
        if (routes.prompt) {
            const size_t n = routes.tokens;
            if (!routes.subgroup32 || !routes.separate_inputs || routes.count != n ||
                !qwen4::Weights::is_prompt_batch(n) || matrices != 1)
                throw std::invalid_argument("Invalid SYCL prompt projection");
#ifdef SYCL_EXT_INTEL_GRF_SIZE
            if constexpr (quant == qwen4::QUANT_Q4_K || quant == qwen4::QUANT_Q5_K ||
                          quant == qwen4::QUANT_Q6_K || quant == qwen4::QUANT_IQ4_XS) {
                namespace ex = sycl::ext::oneapi::experimental;
                if (n % 8 == 0 && rows % 4 == 0 &&
                    queue.get_device().ext_oneapi_architecture_is(ex::architecture::intel_gpu_bmg_g21)) {
                    done = k_prompt<quant>(queue, data, inputs, y, width, rows, stride, n);
                    return;
                }
            }
#endif
            auto submit = [&]<size_t columns>() {
                return dense_prompt<quant, columns>(queue, data, inputs, y, width, rows, stride, n / columns, done);
            };
#ifdef SYCL_EXT_INTEL_GRF_SIZE
            // A 4x16 Q8 tile requires 64 accumulators per lane. Keep
            // the 256-lane mixer reduction on its original small tiles.
            if constexpr (quant == qwen4::QUANT_Q8_0) {
                namespace ex = sycl::ext::oneapi::experimental;
                if (n >= 16 && rows % 4 == 0 && !(width >= 4096 && rows <= 512) &&
                    queue.get_device().ext_oneapi_architecture_is(ex::architecture::intel_gpu_bmg_g21)) {
                    if (width == 256) {
                        if (dense_prompt<quant, 16, true>(queue, data, inputs, y, width, rows, stride, n / 16, done))
                            return;
                    } else if (submit.template operator()<16>()) return;
                }
            }
#endif
            constexpr bool small_tile = quant == qwen4::QUANT_Q8_0 || quant == qwen4::QUANT_BF16 ||
                                        quant == qwen4::QUANT_F32;
            if (n == 4 ? submit.template operator()<4>() :
                (n == 8 || small_tile) ? submit.template operator()<8>() : submit.template operator()<16>()) return;
        }
        // Routers, recurrent controls and wide Q8 mixers have too few
        // rows for one subgroup per row. Split their columns across 256 lanes.
        constexpr bool q8 = quant == qwen4::QUANT_Q8_0;
        if constexpr (q8 || quant == qwen4::QUANT_F32 || quant == qwen4::QUANT_BF16) {
            const bool wide = q8 ? width >= 4096 && rows <= 512 : width >= 2048 && rows <= 256;
            if (routes.subgroup32 && wide && routes.count == 1 &&
                queue.get_device().get_info<sycl::info::device::max_work_group_size>() >= 256) {
                const auto* first = data + size_t(routes.ids[0]) * rows * stride;
                constexpr size_t channels = q8 ? 8192 : 2048;
                if (width == channels) {
                    done = fixed_dot<quant, channels, 256>(queue, first, inputs, y, rows);
                    return;
                }
                done = queue.parallel_for(sycl::nd_range<1>(rows * 256, 256), [=](sycl::nd_item<1> item) {
                    const size_t row = item.get_group(0);
                    const size_t lane = item.get_local_id(0);
                    const auto* p = first + row * stride;
                    float sum = 0;
                    if constexpr (q8) {
                        sum = block_dot<quant, 256>(p, inputs, width, lane).sums[0];
                    } else {
#pragma unroll 4
                        for (size_t j = lane; j < width; j += 256)
                            sum += qwen4::unpack<quant>(p, int(j)) * inputs[j];
                    }
                    const float dot = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>());
                    if (lane == 0) y[row] = dot;
                });
                return;
            }
        }
        constexpr size_t lanes = 32;
        auto dot = [=](const uint8_t* p, const float* x, size_t lane) {
            float sum = 0;
            if constexpr (quant == qwen4::QUANT_Q4_K || quant == qwen4::QUANT_Q5_K ||
                          quant == qwen4::QUANT_Q8_0) {
                sum = block_dot<quant>(p, x, width, lane).sums[0];
            } else if constexpr (quant == qwen4::QUANT_Q6_K) {
                sum = q6_dot(p, x, width, lane).sums[0];
            } else if constexpr (quant == qwen4::QUANT_IQ4_XS) {
                sum = iq4_dot(p, x, width, lane).sums[0];
            } else if constexpr (quant == qwen4::QUANT_IQ3_XXS || qwen4::iq_lowbit::is_type(quant)) {
                sum = iq_dot<quant, 1>(p, 0, std::array{x}, width, lane)[0].sums[0];
            } else {
                for (size_t i = lane; i < width; i += lanes)
                    sum += qwen4::unpack<quant>(p, int(i)) * x[i];
            }
            return sum;
        };
        // Resolve a single matrix on the host. Dense kernels need neither
        // the routing array nor a second work-group dimension.
        if (routes.subgroup32 && routes.count == 1) {
            const auto* first = data + size_t(routes.ids[0]) * rows * stride;
            if constexpr (quant == qwen4::QUANT_Q4_K || quant == qwen4::QUANT_Q5_K ||
                          quant == qwen4::QUANT_IQ4_XS) {
                constexpr size_t height = quant == qwen4::QUANT_IQ4_XS ? 4 : 2;
                // Block offsets within a chunk fit in a 32-bit register.
                if (rows % height == 0 && rows * stride <= UINT32_MAX) {
                    done = dense_rows<quant>(queue, first, inputs, y, width, rows, stride);
                    return;
                }
            }
            if constexpr (q8) {
                if (width == 256 && rows % 2 == 0) {
                    done = dense_rows<quant>(queue, first, inputs, y, width, rows, stride);
                    return;
                }
            }
            if constexpr (q8 || quant == qwen4::QUANT_Q6_K || quant == qwen4::QUANT_BF16) {
                constexpr size_t channels = q8 ? 256 : 2048;
                if (width == channels) {
                    done = fixed_dot<quant, channels, lanes>(queue, first, inputs, y, rows);
                    return;
                }
            }
            done = queue.parallel_for(sycl::nd_range<1>(rows * lanes, lanes),
                                      [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
                const size_t row = item.get_group(0);
                const size_t lane = item.get_local_id(0);
                const float sum = dot(first + row * stride, inputs, lane);
                const float value = sycl::reduce_over_group(item.get_sub_group(), sum, sycl::plus<float>());
                if (!lane) y[row] = value;
            });
            return;
        }
        const sycl::nd_range<2> range({rows * lanes, routes.count}, {lanes, 1});
        // Only a multi-token expert projection needs the full routing table.
        // Leave the common single-token kernel's argument footprint unchanged.
        if (routes.tokens > 1) {
            const size_t fanout = routes.separate_inputs ? 1 : routes.count / routes.tokens;
            if constexpr (quant == qwen4::QUANT_IQ3_XXS || qwen4::iq_lowbit::is_type(quant)) {
                if (!routes.grouped.empty() && rows % 2 == 0 && matrices <= 256 && std::has_single_bit(fanout) &&
                    width <= UINT32_MAX / Routes::capacity &&
                    reinterpret_cast<uintptr_t>(inputs) % sizeof(sycl::float8) == 0) {
                    const unsigned shift = std::countr_zero(fanout);
                    const auto* groups = routes.grouped.data();
                    const size_t jobs = routes.grouped.size();
                    auto submit = [&]<size_t height>(auto... properties) {
                        const sycl::nd_range<2> tasks({jobs, (rows / height) * lanes}, {1, lanes});
                        done = queue.parallel_for(tasks, properties..., [=](sycl::nd_item<2> it)
                                                      [[sycl::reqd_sub_group_size(32)]] {
                            const size_t row = height * it.get_group(1), lane = it.get_local_id(1);
                            const auto task = groups[it.get_group(0)];
                            const auto* p = data + (task.id * rows + row) * stride;
                            auto slot = [=](size_t i) { return size_t(task.slots[i]); };
                            auto evaluate = [&]<size_t count>() {
                                std::array<const float*, count> columns;
#pragma unroll
                                for (size_t i = 0; i < count; ++i)
                                    columns[i] = inputs + (unsigned(slot(i)) >> shift) * unsigned(width);
                                auto sums = iq_dot<quant, height>(p, stride, columns, width, lane);
#pragma unroll
                                for (size_t i = 0; i < count; ++i) {
                                    sycl::vec<float, height> results;
#pragma unroll
                                    for (size_t r = 0; r < height; ++r)
                                        results[r] = sycl::reduce_over_group(
                                            it.get_sub_group(), sums[r].sums[i], sycl::plus<float>());
                                    if (!lane) {
                                        auto dst = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                                            sycl::access::decorated::no>(
                                            y + slot(i) * rows + row);
                                        results.store(0, dst);
                                    }
                                }
                            };
                            // Specialize odd group sizes as well. Loading extra columns
                            // from slot zero wastes input bandwidth on sparse experts.
                            if (slot(7)) evaluate.template operator()<8>();
                            else if (slot(6)) evaluate.template operator()<7>();
                            else if (slot(5)) evaluate.template operator()<6>();
                            else if (slot(4)) evaluate.template operator()<5>();
                            else if (slot(3)) evaluate.template operator()<4>();
                            else if (slot(2)) evaluate.template operator()<3>();
                            else if (slot(1)) evaluate.template operator()<2>();
                            else evaluate.template operator()<1>();
                        });
                    };
#ifdef SYCL_EXT_INTEL_GRF_SIZE
                    // Four rows need up to 32 accumulators per lane plus
                    // decoded weights. Use the larger register file on BMG G21.
                    namespace ex = sycl::ext::oneapi::experimental;
                    if (rows % 4 == 0 && queue.get_device().ext_oneapi_architecture_is(
                            ex::architecture::intel_gpu_bmg_g21)) {
                        submit.template operator()<4>(ex::properties{sycl::ext::intel::experimental::grf_size<256>});
                        return;
                    }
#endif
                    submit.template operator()<2>();
                    return;
                }
            }
            // Keep each submission below the Level Zero parameter limit.
            constexpr size_t limit = 128;
            for (size_t first = 0; first < routes.count; first += limit) {
                std::array<int, limit> ids{};
                const size_t count = std::min(limit, routes.count - first);
                std::copy_n(routes.ids.begin() + first, count, ids.begin());
                const sycl::nd_range<2> part({rows * lanes, count}, {lanes, 1});
                done = queue.parallel_for(part, [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(32)]] {
                    const size_t row = item.get_group(0), slot = first + item.get_group(1);
                    const size_t lane = item.get_local_id(0);
                    const auto* p = data + (size_t(ids[item.get_group(1)]) * rows + row) * stride;
                    const float sum = dot(p, inputs + slot / fanout * width, lane);
                    float v = sycl::reduce_over_group(item.get_sub_group(), sum, sycl::plus<float>());
                    if (!lane) y[slot * rows + row] = v;
                });
            }
            return;
        }
        std::array<int, Routes::max_active> ids;
        std::copy_n(routes.ids.begin(), ids.size(), ids.begin());
        const bool separate = routes.separate_inputs;
        if constexpr (quant == qwen4::QUANT_IQ3_XXS || qwen4::iq_lowbit::is_type(quant)) {
            // A decode subgroup loads each activation once for two adjacent
            // rows. Consecutive groups traverse the same expert's weights.
            if (routes.subgroup32 && rows % 2 == 0 &&
                reinterpret_cast<uintptr_t>(inputs) % sizeof(sycl::float8) == 0) {
                const sycl::nd_range<2> tasks({routes.count, rows / 2 * lanes}, {1, lanes});
                done = queue.parallel_for(tasks, [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(32)]] {
                    const size_t slot = it.get_group(0), row = 2 * it.get_group(1);
                    const unsigned lane = it.get_local_id(1);
                    const auto* p = data + (size_t(ids[slot]) * rows + row) * stride;
                    const auto* x = inputs + (separate ? slot * width : 0);
                    const auto sums = iq_dot<quant, 2>(p, stride, std::array{x}, width, lane);
#pragma unroll
                    for (size_t r = 0; r < 2; ++r) {
                        const float v = sycl::reduce_over_group(it.get_sub_group(), sums[r].sums[0],
                                                                sycl::plus<float>());
                        if (!lane) y[slot * rows + row + r] = v;
                    }
                });
                return;
            }
        }
        auto project_row = [=](sycl::nd_item<2> item, auto group) {
            const size_t row = item.get_group(0);
            const size_t lane = item.get_local_id(0);
            const size_t slot = item.get_group(1);
            const auto* p = data + (size_t(ids[slot]) * rows + row) * stride;
            const auto* x = inputs + (separate ? slot * width : 0);
            const float sum = dot(p, x, lane);
            const float value = sycl::reduce_over_group(group, sum, sycl::plus<float>());
            if (lane == 0) y[slot * rows + row] = value;
        };
        // One subgroup per row avoids a work-group barrier on Battlemage.
        if constexpr (quant != qwen4::QUANT_Q8_0) {
            if (routes.subgroup32) {
                done = queue.parallel_for(range, [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(32)]] {
                    project_row(item, item.get_sub_group());
                });
                return;
            }
        }
        done = queue.parallel_for(range, [=](sycl::nd_item<2> item) {
            project_row(item, item.get_group());
        });
    });
    return done;
}

} // namespace tintero::intel

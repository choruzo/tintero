#include "intel_device.hpp"
#include "pool_scores.hpp"
#include "projection.hpp"
#include "recurrent.hpp"
#include "ik2/gguf_reader.hpp"
#include "qwen4/weight_codec.hpp"
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <string_view>

namespace {

void check_pool_scores() {
    using namespace tintero::intel;
    constexpr size_t dim = 128, heads = 4;
    std::mt19937 rng(457);
    std::uniform_real_distribution<float> random(-1, 1);
    std::vector<float> q(heads * dim), keys(8192 * dim);
    for (float& x : q) x = random(rng);
    for (float& x : keys) x = random(rng);
    for (size_t pools : {1, 15, 16, 17, 513, 4096, 8179, 8192}) {
        // Check the final masked store and values near the selection boundary.
        std::vector<float> ref(pools + 1), actual(pools + 1);
        ref.back() = actual.back() = -1;
        score_tiles(keys.data(), q.data(), ref.data(), pools, dim, heads);
        score_pools(keys.data(), q.data(), actual.data(), pools, dim, heads);
        if (actual != ref) throw std::runtime_error("Mismatched QSA pool scores");
    }
    for (size_t n : {512, 513, 1024, 8179, 8192}) {
        std::vector<float> scores(n, 0.0f);
        auto check_rank = [&] {
            for (size_t k : {size_t(1), n / 3, size_t(512), n - 1})
                if (top_pools(scores, k) != rank_pools(scores, k))
                    throw std::runtime_error("Mismatched QSA selection");
        };
        check_rank();
        for (auto& v : scores) v = float(rng() % 17);
        check_rank();
        for (auto& v : scores) v = std::max(0.0f, random(rng));
        check_rank();
        std::sort(scores.begin(), scores.end());
        check_rank();
        std::reverse(scores.begin(), scores.end());
        check_rank();
    }
    std::vector<float> tied(129, 1.0f);
    tied[64] = tied[128] = 3.0f;
    tied[63] = 2.0f;
    if (top_pools(tied, 5) != std::vector<int>{0, 1, 63, 64, 128})
        throw std::runtime_error("Mismatched QSA pool order or tie break");
    std::cout << "QSA pool scores PASS\n";
}

void check_recurrence(sycl::queue& queue) {
    using namespace tintero::intel;
    using State = qwen4::SyclDeltaState;
    if (!supports_subgroup32(queue.get_device()) ||
        queue.get_device().get_info<sycl::info::device::max_work_group_size>() < State::dim) return;
    constexpr size_t heads = 4, keys = 2, width = heads * State::dim;
    constexpr size_t channels = 2 * keys * State::dim + width;
    constexpr size_t stride = channels + width, cells = width * State::dim;
    // Prime the ring once, cross chunk boundaries, then resume one-token decode.
    constexpr size_t tokens = 1 + 64 + 32 + 16 + 8 + 4 + 1;
    std::mt19937 rng(934);
    std::uniform_real_distribution<float> random(-1, 1);
    std::vector<float> params(4 * channels + 2 * heads + State::dim);
    std::vector<float> raw(tokens * stride), controls(tokens * 2 * heads);
    for (auto* values : {&params, &raw, &controls})
        for (auto& v : *values) v = random(rng);
    for (size_t h = 0; h < heads; ++h)
        params[4 * channels + heads + h] = -std::abs(params[4 * channels + heads + h]);
    auto run = [&](bool batched) {
        State state(queue, cells, channels, params);
        State::Buffer x(queue, raw.size()), b(queue, controls.size()), y(queue, tokens * width);
        State::Buffer scratch(queue, 64 * channels);
        queue.copy(raw.data(), x.data(), raw.size());
        queue.copy(controls.data(), b.data(), controls.size());
        size_t pos = 0;
        for (size_t chunk : {1, 64, 32, 16, 8, 4, 1}) {
            if (batched && chunk > 1) {
                state.prefill(queue, keys, heads, 1e-6f, chunk, x.data() + pos * stride,
                              b.data() + pos * 2 * heads, scratch.data(), y.data() + pos * width);
                pos += chunk;
            } else {
                for (size_t i = 0; i < chunk; ++i, ++pos)
                    state.step(queue, keys, heads, 1e-6f, x.data() + pos * stride,
                               b.data() + pos * 2 * heads, y.data() + pos * width);
            }
        }
        std::vector<float> result(y.size() + cells + 4 * channels);
        queue.copy(y.data(), result.data(), y.size());
        queue.copy(state.memory.data(), result.data() + y.size(), cells);
        queue.copy(state.history->data(), result.data() + y.size() + cells, 4 * channels).wait_and_throw();
        return result;
    };
    if (run(false) != run(true)) throw std::runtime_error("Mismatched SYCL prompt recurrence");
    std::cout << "Batched recurrence PASS\n";
}

void check_half_scales(sycl::queue& queue) {
    constexpr size_t count = 1u << 16;
    tintero::intel::DeviceBuffer<float> buffer(queue, count);
    auto* out = buffer.data();
    queue.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) {
        out[i[0]] = qwen4::iq_lowbit::half_bits_to_float(uint16_t(i[0]));
    }).wait_and_throw();
    std::vector<float> actual(count);
    queue.copy(out, actual.data(), count).wait_and_throw();
    for (size_t i = 0; i < count; ++i) {
        const float ref = qwen4::iq_lowbit::half_bits_to_float(uint16_t(i));
        if (std::isnan(ref) && std::isnan(actual[i])) continue;
        if (std::bit_cast<uint32_t>(actual[i]) != std::bit_cast<uint32_t>(ref))
            throw std::runtime_error("Binary16 conversion mismatch at " + std::to_string(i));
    }
    std::cout << "Binary16 scales 65536 PASS\n";
}

float half_value(const uint8_t* p) {
    return static_cast<float>(std::bit_cast<sycl::half>(uint16_t(p[0] | p[1] << 8)));
}

// Scalar host reference. Expand the eight scale/min pairs before reading the nibbles.
double reference(uint32_t type, const uint8_t* p, const std::vector<float>& x) {
    double sum = 0;
    if (type == qwen4::QUANT_Q8_0) {
        for (size_t i = 0; i < x.size(); i += 32, p += 34)
            for (int j = 0; j < 32; ++j)
                sum += double(half_value(p)) * int8_t(p[2+j]) * x[i+j];
        return sum;
    }
    if (type != qwen4::QUANT_Q4_K) {
        qwen4::dispatch(type, [&](auto format) {
            for (size_t i = 0; i < x.size(); ++i)
                sum += double(qwen4::unpack<decltype(format)::value>(p, int(i))) * x[i];
        });
        return sum;
    }
    for (size_t i = 0; i < x.size(); i += 256, p += 144) {
        double d[8], m[8];
        for (int j = 0; j < 4; ++j) {
            d[j] = half_value(p) * (p[4+j] % 64);
            m[j] = half_value(p+2) * (p[8+j] % 64);
            d[j+4] = half_value(p) * (p[12+j] % 16 + 16 * (p[4+j] / 64));
            m[j+4] = half_value(p+2) * (p[12+j] / 16 + 16 * (p[8+j] / 64));
        }
        for (int j = 0; j < 128; ++j) {
            const int g = 2 * (j / 32);
            const size_t k = i + g * 32 + j % 32;
            sum += (d[g] * (p[16+j] % 16) - m[g]) * x[k];
            sum += (d[g+1] * (p[16+j] / 16) - m[g+1]) * x[k+32];
        }
    }
    return sum;
}

void check(sycl::queue& queue, uint32_t type, size_t width, size_t rows,
           const uint8_t* data, size_t stride) {
    std::vector<float> x(width);
    for (size_t i = 0; i < width; ++i) x[i] = std::sin(float(i+1) * 0.37f);
    using tintero::intel::DeviceBuffer;
    DeviceBuffer<uint8_t> weights(queue, rows * stride);
    DeviceBuffer<float> input(queue, width), result(queue, rows);
    queue.memcpy(weights.data(), data, rows * stride).wait_and_throw();
    queue.memcpy(input.data(), x.data(), width * sizeof(float)).wait_and_throw();
    tintero::intel::project(queue, type, width, {weights.data(), weights.size()}, input, result, rows,
                            {.subgroup32 = tintero::intel::supports_subgroup32(queue.get_device())}).wait_and_throw();
    std::vector<float> actual(rows);
    queue.memcpy(actual.data(), result.data(), rows * sizeof(float)).wait_and_throw();
    if (tintero::intel::supports_subgroup32(queue.get_device()) &&
        queue.get_device().has(sycl::aspect::usm_host_allocations)) {
        using Allocator = sycl::usm_allocator<float, sycl::usm::alloc::host>;
        std::vector<float, Allocator> host(rows, Allocator(queue));
        tintero::intel::project(queue, type, width, {weights.data(), weights.size()}, input,
                                host, rows, {.subgroup32 = true}).wait_and_throw();
        if (std::memcmp(host.data(), actual.data(), rows * sizeof(float)))
            throw std::runtime_error("Host USM projection differs from device result");
    }
    if (tintero::intel::supports_subgroup32(queue.get_device()) &&
        queue.get_device().get_info<sycl::info::device::max_work_group_size>() >= 256) {
        // Every column has a different input. Check against independent
        // projections, including the wide mixers and partial final strides.
        constexpr size_t n = qwen4::Weights::prompt_batch;
        DeviceBuffer<float> batch_input(queue, n * width), batch_result(queue, n * rows);
        std::vector<float> inputs(n * width), outputs(n * rows), single(rows);
        for (size_t i = 0; i < inputs.size(); ++i) inputs[i] = std::sin(float(i + 1) * 0.37f);
        queue.copy(inputs.data(), batch_input.data(), inputs.size()).wait_and_throw();
        for (size_t t = 0; t < n; ++t) {
            queue.copy(inputs.data() + t * width, input.data(), width).wait_and_throw();
            tintero::intel::project(queue, type, width, {weights.data(), weights.size()},
                                    input, result, rows, {.subgroup32 = true}).wait_and_throw();
            queue.copy(result.data(), outputs.data() + t * rows, rows).wait_and_throw();
        }
        for (size_t batch = 4; batch <= n; batch *= 2) {
            tintero::intel::project(queue, type, width, {weights.data(), weights.size()},
                                    batch_input, batch_result, rows,
                                    {.count = batch, .separate_inputs = true, .subgroup32 = true,
                                     .tokens = batch, .prompt = true}).wait_and_throw();
            std::vector<float> batched(batch * rows);
            queue.copy(batch_result.data(), batched.data(), batched.size()).wait_and_throw();
            for (size_t i = 0; i < batched.size(); ++i) {
                if (!std::isfinite(batched[i]) || std::abs(batched[i] - outputs[i]) > 1e-5f * (1 + std::abs(outputs[i])))
                    throw std::runtime_error("Prompt projection mismatch at token " + std::to_string(i / rows));
            }
        }
        if ((type == qwen4::QUANT_IQ3_XXS || qwen4::iq_lowbit::is_type(type)) && rows >= 8) {
            // Nonconsecutive experts, all group sizes and repeated full groups.
            // Test gate/up (two routes share each input) and down (distinct inputs).
            using namespace tintero::intel;
            constexpr size_t count = 44;
            const size_t height = rows / 8;
            const std::span<const uint8_t> matrices(weights.data(), height * 8 * stride);
            DeviceBuffer<float> xs(queue, count * width), ys(queue, count * height);
            inputs.resize(count * width);
            for (size_t i = 0; i < inputs.size(); ++i) inputs[i] = std::sin(float(i + 1) * 0.37f);
            queue.copy(inputs.data(), xs.data(), inputs.size()).wait_and_throw();
            Routes routes;
            routes.count = count;
            size_t k = 0;
            for (int i = 0; i < 8; ++i)
                for (int id = i; id < 8; ++id) routes.ids[k++] = id;
            while (k < count) routes.ids[k++] = 7;
            routes.subgroup32 = true;
            routes.tokens = count / 2;
            ExpertGroups groups;
            DeviceBuffer<ExpertGroup> table(queue, Routes::capacity);
            groups.upload(queue, routes, table);
            for (bool separate : {false, true}) {
                auto compare = [&](Routes& current) {
                    current.separate_inputs = separate;
                    project(queue, type, width, matrices, xs, ys, height, current).wait_and_throw();
                    queue.copy(ys.data(), outputs.data(), ys.size()).wait_and_throw();
                    for (size_t slot = 0; slot < current.count; ++slot) {
                        const size_t index = separate ? slot : slot / (current.count / current.tokens);
                        queue.copy(inputs.data() + index * width, input.data(), width).wait_and_throw();
                        project(queue, type, width, matrices, input, result, height,
                                {.ids = {current.ids[slot]}, .subgroup32 = true}).wait_and_throw();
                        queue.copy(result.data(), single.data(), height).wait_and_throw();
                        for (size_t r = 0; r < height; ++r)
                            if (outputs[slot * height + r] != single[r])
                                throw std::runtime_error("IQ expert mismatch at slot " + std::to_string(slot));
                    }
                };
                compare(routes);
                // One token, all eight routes, with a different expert order.
                Routes decode{.ids = {7, 0, 3, 5, 1, 6, 2, 4}, .count = 8, .subgroup32 = true};
                compare(decode);
            }
            // Compare all 2,048 route slots, including indices above 255, to
            // the generic projection split across several submissions.
            if (width <= 2048) {
                Routes full{.count = Routes::capacity, .subgroup32 = true, .tokens = n};
                for (size_t i = 0; i < full.count; ++i) full.ids[i] = int((i + i / 8) % 8);
                std::vector<float> generic(full.count * height), grouped(generic.size());
                DeviceBuffer<float> all(queue, generic.size());
                project(queue, type, width, matrices, batch_input, all, height, full).wait_and_throw();
                queue.copy(all.data(), generic.data(), generic.size()).wait_and_throw();
                queue.fill(all.data(), 0.0f, all.size()).wait_and_throw();
                groups.upload(queue, full, table);
                project(queue, type, width, matrices, batch_input, all, height, full).wait_and_throw();
                queue.copy(all.data(), grouped.data(), grouped.size()).wait_and_throw();
                if (generic != grouped) throw std::runtime_error("Mismatched full IQ routing table");
            }
        }
    }
    double max_error = 0;
    for (size_t r = 0; r < rows; ++r) {
        const double expected = reference(type, data + r * stride, x);
        const double error = std::abs(actual[r] - expected);
        if (!std::isfinite(error) || error > 1e-4 * (1 + std::abs(expected)))
            throw std::runtime_error("Projection mismatch at row " + std::to_string(r) +
                ": got " + std::to_string(actual[r]) + ", expected " + std::to_string(expected));
        max_error = std::max(max_error, error);
    }
    std::cout << strata::ggml_type_name(type) << " " << rows << "x" << width
              << " max_abs_error=" << max_error << " PASS\n";
}

void fixture(sycl::queue& queue, uint32_t type, size_t rows = 37, size_t blocks = 3) {
    int elems, bytes;
    if (!strata::block_geometry(type, elems, bytes)) throw std::logic_error("Unknown block");
    std::vector<uint8_t> data(rows * blocks * bytes);
    for (size_t i = 0; i < data.size(); ++i) data[i] = uint8_t(i * 83 + i / 13);
    for (size_t b = 0; b < rows * blocks; ++b) {
        auto* p = data.data() + b * bytes;
        if (type == qwen4::QUANT_F32 || type == qwen4::QUANT_BF16) {
            const float v = std::cos(float(b + 1) * 0.13f) * 0.125f;
            if (type == qwen4::QUANT_F32) std::memcpy(p, &v, sizeof(v));
            else {
                const auto bits = uint16_t(std::bit_cast<uint32_t>(v) >> 16);
                std::memcpy(p, &bits, sizeof(bits));
            }
            continue;
        }
        p[0] = 17;
        p[1] = b % 3 == 0 ? 0x00 : (b % 3 == 1 ? 0x9c : 0x1b);
        if (type == qwen4::QUANT_Q6_K) {
            p[208] = p[0];
            p[209] = p[1];
        }
        if (type == qwen4::QUANT_Q4_K || type == qwen4::QUANT_Q5_K) {
            p[2] = 51;
            p[3] = 0x24;
        }
    }
    check(queue, type, blocks * elems, rows, data.data(), blocks * bytes);
}

void check_routes(sycl::queue& queue) {
    using namespace tintero::intel;
    // Two rows per matrix, one column. Route in a different order than storage.
    const float matrices[] = {1, 2, 3, 4, 5, 6};
    const float x[] = {2, 3};
    DeviceBuffer<uint8_t> weights(queue, sizeof(matrices));
    DeviceBuffer<float> input(queue, 2), output(queue, 4);
    queue.memcpy(weights.data(), matrices, sizeof(matrices)).wait_and_throw();
    queue.memcpy(input.data(), x, sizeof(x)).wait_and_throw();
    Routes routes{{2, 0}, 2};
    routes.subgroup32 = supports_subgroup32(queue.get_device());
    auto run = [&] {
        project(queue, qwen4::QUANT_F32, 1, {weights.data(), weights.size()},
                input, output, 2, routes).wait_and_throw();
        std::array<float, 4> result;
        queue.memcpy(result.data(), output.data(), sizeof(result)).wait_and_throw();
        return result;
    };
    if (run() != std::array<float, 4>{10, 12, 2, 4})
        throw std::runtime_error("Incorrect broadcast expert input");
    routes.separate_inputs = true;
    if (run() != std::array<float, 4>{10, 12, 3, 6})
        throw std::runtime_error("Incorrect per-expert input");
    // A single route uses the dense kernel on a 32-wide GPU. Select
    // a nonzero matrix and leave the previous second output untouched.
    routes.count = 1;
    routes.ids[0] = 1;
    if (run() != std::array<float, 4>{6, 8, 3, 6})
        throw std::runtime_error("Incorrect single expert offset or output extent");
    if (routes.subgroup32) {
        DeviceBuffer<float> batch(queue, 8);
        Routes grouped{{2, 0, 1, 2}, 4, false, true, 2};
        project(queue, qwen4::QUANT_F32, 1, {weights.data(), weights.size()},
                input, batch, 2, grouped).wait_and_throw();
        std::array<float, 8> result;
        queue.copy(batch.data(), result.data(), result.size()).wait_and_throw();
        if (result != std::array<float, 8>{10, 12, 2, 4, 9, 12, 15, 18})
            throw std::runtime_error("Incorrect grouped expert inputs");
    }
    routes.count = 2;
    routes.ids[1] = 3;
    try {
        run();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Out-of-range expert accepted");
}

void check_file(sycl::queue& queue, const char* path, const char* name) {
    strata::GgufFile file(path);
    const auto* t = file.find(name);
    if (!t || t->shape.size() != 2 || !t->shape[0] || !t->shape[1])
        throw std::invalid_argument("Expected a named 2D tensor");
    int elems, bytes;
    if (!strata::block_geometry(t->type, elems, bytes) || t->shape[0] % elems ||
        t->shape[0] > (1u << 20))
        throw std::invalid_argument("Invalid or oversized projection width");
    const size_t stride = t->shape[0] / elems * bytes;
    const auto available = file.file_size() - file.data_start();
    if (t->offset > available || t->shape[1] > (available - t->offset) / stride)
        throw std::invalid_argument("Tensor extends past end of GGUF");
    check(queue, t->type, t->shape[0], std::min<uint64_t>(64, t->shape[1]), file.tensor_data(*t), stride);
}

} // namespace

int main(int argc, char** argv) try {
    const bool cpu = argc > 1 && std::string_view(argv[1]) == "--cpu";
    const int first = cpu ? 2 : 1;
    if (argc != first && argc != first + 2)
        throw std::invalid_argument("Usage: tintero-sycl-check [--cpu] [model.gguf tensor_name]");
    auto queue = tintero::intel::make_queue(cpu);
    const auto device = queue.get_device();
    std::cout << (cpu ? "CPU " : "Intel GPU ") << device.get_info<sycl::info::device::name>()
              << " memory_bytes=" << device.get_info<sycl::info::device::global_mem_size>() << '\n';
    if (argc == first) {
        check_pool_scores();
        check_recurrence(queue);
        check_half_scales(queue);
        check_routes(queue);
        fixture(queue, qwen4::QUANT_Q8_0);
        fixture(queue, qwen4::QUANT_Q8_0, 36);
        fixture(queue, qwen4::QUANT_Q8_0, 36, 8);
        fixture(queue, qwen4::QUANT_Q8_0, 37, 8);
        // Wide mixer tiles, an incomplete 256-lane stride and an odd row count.
        fixture(queue, qwen4::QUANT_Q8_0, 260, 256);
        fixture(queue, qwen4::QUANT_Q8_0, 12, 129);
        fixture(queue, qwen4::QUANT_Q8_0, 13, 129);
        fixture(queue, qwen4::QUANT_F32, 256, 2048);
        fixture(queue, qwen4::QUANT_BF16, 64, 2048);
        // Above 256 rows the BF16 projection uses a single subgroup per row.
        fixture(queue, qwen4::QUANT_BF16, 257, 2048);
        fixture(queue, qwen4::QUANT_Q4_K);
        // Exercise four-row prompt tiles as well as the odd-height fallback.
        fixture(queue, qwen4::QUANT_Q4_K, 36);
        fixture(queue, qwen4::QUANT_Q5_K, 36);
        fixture(queue, qwen4::QUANT_IQ4_XS, 36);
        // An even height outside the four-row tile selects paired K rows
        // and the single-row IQ4_XS fallback.
        fixture(queue, qwen4::QUANT_Q4_K, 34, 8);
        fixture(queue, qwen4::QUANT_Q5_K, 34, 8);
        fixture(queue, qwen4::QUANT_IQ4_XS, 34, 8);
        fixture(queue, qwen4::QUANT_Q6_K);
        fixture(queue, qwen4::QUANT_Q6_K, 36);
        fixture(queue, qwen4::QUANT_Q6_K, 37, 8);
        fixture(queue, qwen4::QUANT_IQ3_XXS);
    } else {
        check_file(queue, argv[first], argv[first+1]);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "SYCL check failed: " << e.what() << '\n';
    return 1;
}

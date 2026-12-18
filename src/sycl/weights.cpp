#include "attention_block.hpp"
#include "intel_device.hpp"
#include "projection.hpp"
#include "recurrent.hpp"
#include "qwen4/recurrent.hpp"
#include "qwen4/weight_file.hpp"

#include <cmath>
#ifdef __linux__
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <iostream>
#include <list>
#include <optional>
#include <type_traits>
#include <unordered_map>

namespace qwen4 {

using tintero::intel::DeviceBuffer;

struct Weights::Impl {
    Arch arch;
    std::vector<std::unique_ptr<strata::GgufFile>> files;
    std::unordered_map<std::string, Tensor> tensors;
    std::optional<sycl::queue> queue;
    using HostAllocator = sycl::usm_allocator<float, sycl::usm::alloc::host>;
    std::optional<std::vector<float, HostAllocator>> mixer_input;
    Vec mixer_fallback;
    std::optional<std::vector<float, HostAllocator>> decode_output;
    std::optional<DeviceBuffer<float>> shared_logit;
    bool subgroup32 = false;
    bool half_attention = false;
    bool xmx = false, xmx8 = false;
    std::optional<DeviceBuffer<sycl::half>> split_scores, sparse_values;
    size_t xmx_calls = 0, xmx_launches = 0;

    // Cache one matrix per entry, including only the selected slices of routed experts.
    // Copy directly from the file mapping. Keeping host mirrors would exhaust small systems.
    struct Entry {
        const uint8_t* key;
        DeviceBuffer<uint8_t> buffer;
    };
    std::optional<DeviceBuffer<tintero::intel::ExpertGroup>> expert_groups;
    std::optional<DeviceBuffer<float>> expert_scales;
    std::optional<DeviceBuffer<float>> input, output, gate, up, activated;
    struct Candidate { float score; int id; };
    std::optional<DeviceBuffer<Candidate>> maxima;
    std::optional<DeviceBuffer<uint8_t>> transient;
    std::unordered_map<const uint8_t*, DeviceBuffer<uint8_t>> resident;
    std::list<Entry> cache;
    std::unordered_map<const uint8_t*, std::list<Entry>::iterator> index;
    size_t budget = 0, cached = 0, chunk = 0;
    size_t hits = 0, misses = 0, staged_bytes = 0;

    Impl(const std::string& path, SyclOptions options) {
        files.push_back(std::make_unique<strata::GgufFile>(path));
        if (metadata("general.architecture").s != "qwen4exp")
            throw std::runtime_error("Expected a qwen4exp GGUF");
        arch.name = "qwen4exp";
        const auto listed = [&](const char* field) {
            const auto* value = files[0]->get(arch.key(field));
            return value && value->type == strata::MetaType::ARRAY && value->count > 0;
        };
        arch.hyper_connections = files[0]->get(arch.key("hyper_connection.count")) != nullptr;
        arch.moe = files[0]->get(arch.key("expert_count")) != nullptr;
        arch.ple = listed("ple.layers");
        arch.qsa = listed("attention.compress_ratios");
        if (files[0]->get("split.count")) {
            const auto count = as_integer(metadata("split.count"), "split.count");
            if (count < 1 || count > 99999) throw std::runtime_error("Invalid GGUF shard count");
        }
        for (const auto& shard : resolve_shard_paths(path, *files[0]))
            files.push_back(std::make_unique<strata::GgufFile>(shard));
        for (size_t i = 0; i < files.size(); ++i) {
            const auto& file = *files[i];
            const auto* part = file.get("split.no");
            const auto* count = file.get("split.count");
            if ((part && part->u != i) || (count && count->u != files.size()))
                throw std::runtime_error("Inconsistent GGUF shard metadata: " + file.path());
            for (const auto& t : file.tensors()) {
                int elems, bytes;
                const auto width = t.shape.front();
                if (!strata::block_geometry(t.type, elems, bytes) || !width ||
                    width > INT32_MAX || width % elems)
                    throw std::runtime_error("Unsupported tensor or row width: " + t.name);
                const size_t stride = product(width / elems, bytes, t.name);
                size_t rows = 1;
                for (size_t j = 1; j < t.shape.size(); ++j)
                    rows = product(rows, t.shape[j], t.name);
                const auto size = product(rows, stride, t.name);
                const auto available = file.file_size() - file.data_start();
                if (t.offset > available || size > available - t.offset)
                    throw std::runtime_error("Tensor extends past end of GGUF: " + t.name);
                if (!tensors.emplace(t.name, Tensor{&t, file.tensor_data(t), int(width), rows,
                                                    stride, 1, 1, size}).second)
                    throw std::runtime_error("Duplicate tensor: " + t.name);
            }
        }
        if (options.scalar_reference) return;
#ifdef __linux__
        // PLE probes unrelated rows of a large, file-backed hash table.
        // Avoid bringing unrelated pages into RAM on each cache miss.
        if (const auto it = tensors.find("per_layer_token_embd.weight"); it != tensors.end()) {
            const auto& table = it->second;
            const auto page = ::sysconf(_SC_PAGESIZE);
            if (page > 0) {
                const auto offset = reinterpret_cast<uintptr_t>(table.data) % size_t(page);
                ::madvise(const_cast<uint8_t*>(table.data) - offset, table.total_bytes + offset, MADV_RANDOM);
            }
        }
#endif
        queue.emplace(tintero::intel::make_queue(options.cpu));
        const auto device = queue->get_device();
        subgroup32 = tintero::intel::supports_subgroup32(device);
        if (subgroup32 && device.has(sycl::aspect::usm_host_allocations))
            decode_output.emplace(HostAllocator(*queue));
        half_attention = device.has(sycl::aspect::fp16) &&
            device.get_info<sycl::info::device::max_work_group_size>() >= SyclAttentionState::dim;
        if (options.xmx) {
            if (!half_attention || !tintero::intel::supports_xmx_attention(device))
                throw std::runtime_error("--xmx requires Intel GPU FP16 joint_matrix support for 4x16x16");
            xmx = true;
            xmx8 = tintero::intel::supports_xmx_attention(device, 8);
        }
        const size_t memory = device.get_info<sycl::info::device::global_mem_size>();
        const size_t max_alloc = device.get_info<sycl::info::device::max_mem_alloc_size>();
        constexpr size_t mib = 1u << 20;
        const size_t cap = options.preload_experts ? memory / 8 * 7 : memory / 4 * 3;
        budget = std::min(options.cache_mib, cap / mib) * mib;
        chunk = std::min(64 * mib, max_alloc);
        std::cerr << "SYCL " << (options.cpu ? "CPU " : "Intel GPU ")
                  << device.get_info<sycl::info::device::name>() << " cache_mib=" << budget / mib << '\n';
        if (options.preload_experts) preload(max_alloc);
    }

    // Read expert tensors in physical file order. A single device allocation per
    // tensor avoids thousands of small allocations and unaligned disk accesses.
    void preload(size_t max_alloc) {
        const auto blocks = as_integer(metadata("qwen4exp.block_count"), "qwen4exp.block_count");
        const auto* auxiliary = files.front()->get("qwen4exp.nextn_predict_layers");
        const auto drafts = auxiliary ? as_integer(*auxiliary, "qwen4exp.nextn_predict_layers") : 0;
        if (blocks < 1 || blocks > INT32_MAX || drafts < 0 || drafts >= blocks)
            throw std::runtime_error("Invalid Qwen4 block count");
        size_t required = 0;
        std::vector<const Tensor*> selected;
        for (const auto& file : files) {
            const size_t first = selected.size();
            for (const auto& info : file->tensors()) {
                if (info.shape.size() != 3 || !info.name.ends_with("_exps.weight")) continue;
                if (drafts && info.name.starts_with("blk.")) {
                    const auto end = info.name.find('.', 4);
                    if (std::stoi(info.name.substr(4, end - 4)) >= blocks - drafts) continue;
                }
                const auto& t = get(info.name);
                if (t.total_bytes > max_alloc || t.total_bytes > budget - required)
                    throw std::runtime_error("Experts exceed SYCL allocation or --cache-mib limit");
                required += t.total_bytes;
                selected.push_back(&t);
            }
            std::sort(selected.begin() + first, selected.end(), [](const Tensor* a, const Tensor* b) {
                return a->info->offset < b->info->offset;
            });
        }
        if (selected.empty()) throw std::runtime_error("No routed expert tensors found");
        for (const auto* t : selected) {
            auto& dst = resident.try_emplace(t->data, *queue, t->total_bytes).first->second;
            if (dst.size() != t->total_bytes) throw std::runtime_error("Conflicting expert lengths");
            for (size_t offset = 0; offset < t->total_bytes; offset += chunk) {
                queue->memcpy(dst.data() + offset, t->data + offset,
                              std::min(chunk, t->total_bytes - offset)).wait_and_throw();
            }
        }
        budget -= required;
        std::cerr << "SYCL resident_expert_bytes=" << required << " remaining_cache_bytes=" << budget << '\n';
    }

    const DeviceBuffer<uint8_t>& matrix(const uint8_t* data, size_t bytes) {
        if (auto hit = index.find(data); hit != index.end()) {
            if (hit->second->buffer.size() != bytes)
                throw std::runtime_error("Conflicting GGUF matrix lengths");
            ++hits;
            cache.splice(cache.begin(), cache, hit->second);
            return hit->second->buffer;
        }
        ++misses;
        staged_bytes += bytes;
        if (bytes > budget) {
            if (!transient || transient->size() != bytes) transient.emplace(*queue, bytes);
            queue->memcpy(transient->data(), data, bytes).wait_and_throw();
            return *transient;
        }
        while (cached > budget - bytes) {
            cached -= cache.back().buffer.size();
            index.erase(cache.back().key);
            cache.pop_back();
        }
        DeviceBuffer<uint8_t> buffer(*queue, bytes);
        queue->memcpy(buffer.data(), data, bytes).wait_and_throw();
        cache.push_front({data, std::move(buffer)});
        index.emplace(data, cache.begin());
        cached += bytes;
        return cache.front().buffer;
    }

    void reserve(std::optional<DeviceBuffer<float>>& buffer, size_t count) {
        if (!buffer || buffer->size() < count) buffer.emplace(*queue, count);
    }

    // Small single-token results can be written straight to host USM.
    // The in-order queue is drained before the host reads or reuses it.
    float* decode_target(size_t batch, size_t count) {
        if (batch != 1 || !decode_output) return nullptr;
        if (decode_output->size() < count) decode_output->resize(count);
        return decode_output->data();
    }

    void read_result(Vec& result, const float* src, bool on_host) {
        if (on_host) {
            queue->wait_and_throw();
            std::copy_n(src, result.size(), result.data());
        } else {
            queue->copy(src, result.data(), result.size()).wait_and_throw();
        }
    }

    void prepare_input(PromptInput x) {
        if (!x.resident) reserve(input, x.size());
        else if (!input || input->size() < x.size())
            throw std::logic_error("Invalid resident mixer input size");
    }

    // A chain must fit even on a cold cache. Touch every matrix in order
    // before submitting any work, so that later misses cannot evict its inputs.
    bool fits(std::initializer_list<const Tensor*> chain) const {
        size_t available = budget;
        for (auto* t : chain) {
            if (t->total_bytes > std::min(available, chunk)) return false;
            available -= t->total_bytes;
        }
        return true;
    }

    static void check_projection(const Tensor& t, size_t columns, size_t rows) {
        if (t.info->shape.size() != 2 || size_t(t.width) != columns || t.rows != rows)
            throw std::runtime_error("Invalid SYCL projection: " + t.info->name);
    }

    void project(const Tensor& t, const DeviceBuffer<uint8_t>& w,
                 const DeviceBuffer<float>& src, DeviceBuffer<float>& dst, size_t batch = 1) {
        tintero::intel::project(*queue, t.info->type, t.width, {w.data(), w.size()},
                                src, dst, t.rows, {.count = batch, .separate_inputs = batch > 1,
                                                   .subgroup32 = subgroup32, .tokens = batch,
                                                   .prompt = batch > 1});
    }

    void project_result(const Tensor& t, const DeviceBuffer<uint8_t>& w,
                        const DeviceBuffer<float>& src, Vec& result, size_t batch) {
        if (auto* host = decode_target(batch, result.size())) {
            tintero::intel::project(*queue, t.info->type, t.width, {w.data(), w.size()},
                                    src, {host, result.size()}, t.rows, {.subgroup32 = subgroup32});
            read_result(result, host, true);
        } else {
            project(t, w, src, *output, batch);
            read_result(result, output->data(), false);
        }
    }

    bool cached_matrix(const Tensor& t) const {
        auto hit = index.find(t.data);
        return hit != index.end() && hit->second->buffer.size() == t.total_bytes;
    }

    // Only use after checking every matrix in the chain. A miss could evict
    // a buffer still referenced by an earlier asynchronous projection.
    const DeviceBuffer<uint8_t>& cached_weights(const Tensor& t) {
        auto entry = index.at(t.data);
        ++hits;
        cache.splice(cache.begin(), cache, entry);
        return entry->buffer;
    }

    void project_cached(const Tensor& t, const DeviceBuffer<float>& src, DeviceBuffer<float>& dst, size_t batch = 1) {
        project(t, cached_weights(t), src, dst, batch);
    }

    // Append the shared expert gate to the router projection. Only the
    // routed scores cross PCIe. The extra row stays on the device until
    // the final mixture consumes it, with fixed_dot's exact reduction.
    void project_router(const uint8_t* weights, const uint8_t* shared, const float* x, float* scores) {
        auto* scalar = shared_logit->data();
        queue->parallel_for(sycl::nd_range<1>(257 * 256, 256),
                            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const unsigned lane = it.get_local_id(0), row = it.get_group(0);
            const auto* p = row == 256 ? shared : weights + row * 2048 * sizeof(float);
            float sum = 0;
#pragma unroll 8
            for (unsigned j = lane; j < 2048; j += 256) sum += unpack<QUANT_F32>(p, j) * x[j];
            const float dot = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
            if (!lane) {
                if (row == 256) *scalar = dot;
                else scores[row] = dot;
            }
        });
    }

    // One subgroup owns matching Q8 rows from both shared-expert matrices.
    // Reuse each input and write only the activated product.
    void shared_swiglu(const Tensor& gate_tensor, const Tensor& up_tensor) {
        const auto* wg = cached_weights(gate_tensor).data();
        const auto* wu = cached_weights(up_tensor).data();
        const auto* x = input->data();
        auto* y = activated->data();
        queue->parallel_for(sycl::nd_range<1>(512 * 32, 32),
                            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const unsigned lane = it.get_local_id(0), row = it.get_group(0);
            const auto* g = wg + row * (2048 / 32 * 34);
            const auto* u = wu + row * (2048 / 32 * 34);
            float gate_sum = 0, up_sum = 0;
#pragma unroll 8
            for (unsigned i = lane; i < 2048; i += 32) {
                gate_sum += unpack<QUANT_Q8_0>(g, i) * x[i];
                up_sum += unpack<QUANT_Q8_0>(u, i) * x[i];
            }
            gate_sum = sycl::reduce_over_group(it.get_sub_group(), gate_sum, sycl::plus<float>());
            up_sum = sycl::reduce_over_group(it.get_sub_group(), up_sum, sycl::plus<float>());
            if (!lane) y[row] = (gate_sum / (1.0f + sycl::exp(-gate_sum))) * up_sum;
        });
    }

    ~Impl() {
        if (xmx) std::cerr << "SYCL xmx_attention_calls=" << xmx_calls << " xmx_attention_launches=" << xmx_launches << '\n';
        if (queue)
            std::cerr << "SYCL weights cache_hits=" << hits << " misses=" << misses
                      << " cached_bytes=" << cached << " staged_bytes=" << staged_bytes << '\n';
    }

    const Tensor& get(const std::string& name) const {
        const auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }

    const strata::MetaValue& metadata(const std::string& key) const {
        const auto* value = files[0]->get(key);
        if (!value) throw std::runtime_error("Missing metadata: " + key);
        return *value;
    }
};

Weights::Weights(const std::string& path, SyclOptions options)
    : impl_(std::make_unique<Impl>(path, options)) {}
Weights::~Weights() = default;

#include "qwen4/weight_accessors.inc"

bool Weights::can_batch() const {
    return impl_->subgroup32 && impl_->half_attention && !impl_->resident.empty();
}

bool Weights::attention_block(const std::string& prefix, const Vec& x,
                              std::span<const std::vector<int>> selections, AttentionState& state, Vec& output,
                              const std::function<void()>& prepare_selections) {
    constexpr size_t dim = SyclAttentionState::dim;
    if (!impl_->half_attention || state.head_dim != dim) return false;
    const size_t batch = selections.size();
    if (batch != 1 && (!is_prompt_batch(batch) || !can_batch() || x.size() % batch)) return false;
    const auto& query = impl_->get(prefix + "attn_q.weight");
    const auto& key = impl_->get(prefix + "attn_k.weight");
    const auto& value = impl_->get(prefix + "attn_v.weight");
    const auto& out = impl_->get(prefix + "attn_output.weight");
    if (!impl_->fits({&query, &key, &value, &out})) return false;
    const size_t width = dim * state.heads, kv_width = dim * state.kv_heads;
    Impl::check_projection(query, x.size() / batch, 2 * width);
    Impl::check_projection(key, x.size() / batch, kv_width);
    Impl::check_projection(value, x.size() / batch, kv_width);
    Impl::check_projection(out, width, x.size() / batch);

    auto& q = *impl_->queue;
    if (!state.device) state.device = std::make_shared<SyclAttentionState>(q, state);
    const auto& wq = impl_->matrix(query.data, query.total_bytes);
    const auto& wk = impl_->matrix(key.data, key.total_bytes);
    const auto& wv = impl_->matrix(value.data, value.total_bytes);
    const auto& wo = impl_->matrix(out.data, out.total_bytes);
    impl_->reserve(impl_->input, std::max(x.size(), width * batch));
    impl_->reserve(impl_->gate, batch * 2 * width);
    impl_->reserve(impl_->up, batch * kv_width);
    impl_->reserve(impl_->activated, batch * kv_width);
    // Keep host selection rows alive through the final queue wait.
    std::vector<int> packed;
    output.resize(x.size());
    try {
        q.memcpy(impl_->input->data(), x.data(), x.size() * sizeof(float));
        impl_->project(query, wq, *impl_->input, *impl_->gate, batch);
        impl_->project(key, wk, *impl_->input, *impl_->up, batch);
        impl_->project(value, wv, *impl_->input, *impl_->activated, batch);

        // The CPU indexer can run while the in-order queue projects Q, K and V.
        if (prepare_selections) prepare_selections();
        size_t max_selected = 0, visible = 0;
        for (size_t t = 0; t < batch; ++t) {
            const size_t n = selections[t].size();
            max_selected = std::max(max_selected, n);
            visible = std::max(visible, n ? n : size_t(state.positions) + t + 1);
        }
        // All dense rows in a run address the original KV cache directly.
        if (max_selected && batch > 1) {
            packed.resize(batch * visible);
            for (size_t t = 0; t < batch; ++t)
                std::copy(selections[t].begin(), selections[t].end(), packed.data() + t * visible);
        }
        state.device->reserve(q, state, max_selected ? batch * visible : 0, batch);
        size_t full = 0;
        sycl::half* split = nullptr;
        sycl::half* gathered = nullptr;
        if (impl_->xmx && visible >= tintero::intel::xmx_tile &&
            (state.heads / state.kv_heads) % tintero::intel::xmx_heads == 0) {
            constexpr auto tile = tintero::intel::xmx_tile;
            full = visible / tile * tile;
            const size_t count = batch * 2 * full * state.heads;
            if (!impl_->split_scores || impl_->split_scores->size() < count)
                impl_->split_scores.emplace(q, 2 * count);
            split = impl_->split_scores->data();
            if (max_selected && batch == 1) {
                const size_t elements = full * kv_width;
                if (!impl_->sparse_values || impl_->sparse_values->size() < elements)
                    impl_->sparse_values.emplace(q, elements);
                gathered = impl_->sparse_values->data();
            }
        }
        impl_->reserve(impl_->output, std::max(x.size(), batch * visible * state.heads));

        // A run shares its dense/sparse layout and full matrix tile count.
        // Partial tails remain causal and keep the original summation order.
        constexpr size_t tile = tintero::intel::xmx_tile;
        auto length = [&](size_t t) {
            return selections[t].empty() ? size_t(state.positions) + t + 1 : selections[t].size();
        };
        for (size_t t = 0; t < batch;) {
            const bool sparse = !selections[t].empty();
            const size_t tiled = full ? length(t) / tile * tile : 0;
            size_t end = t + 1;
            while (end < batch && !selections[end].empty() == sparse &&
                   (!full || length(end) / tile * tile == tiled)) ++end;
            const int* ids = sparse ? (batch == 1 ? selections[t].data() : packed.data() + t * visible)
                                    : nullptr;
            state.device->attend(q, state, state.positions + t, end - t, visible, ids,
                                 impl_->gate->data() + t * 2 * width, impl_->up->data() + t * kv_width,
                                 impl_->activated->data() + t * kv_width, impl_->input->data() + t * width,
                                 impl_->output->data(), split, tiled, sparse ? gathered : nullptr,
                                 impl_->subgroup32, impl_->xmx8);
            if (tiled) {
                impl_->xmx_calls += end - t;
                ++impl_->xmx_launches;
            }
            t = end;
        }
        impl_->project_result(out, wo, *impl_->input, output, batch);
    } catch (...) {
        q.wait();
        throw;
    }
    return true;
}

bool Weights::recurrent_block(const std::string& prefix, PromptInput x,
                              size_t key_heads, size_t heads, float eps,
                              std::shared_ptr<SyclDeltaState>& state, Vec& output, size_t batch) {
    constexpr size_t dim = SyclDeltaState::dim;
    if (batch != 1 && (!is_prompt_batch(batch) || !can_batch() || x.size() % batch)) return false;
    if (!impl_->queue || !has(prefix + "attn_qkv_gate.weight") ||
        !has(prefix + "ssm_beta_alpha.weight")) return false;
    const auto& qkv = impl_->get(prefix + "attn_qkv_gate.weight");
    const auto& ba = impl_->get(prefix + "ssm_beta_alpha.weight");
    const auto& out = impl_->get(prefix + "ssm_out.weight");
    if (!impl_->fits({&qkv, &ba, &out})) return false;
    const size_t width = product(heads, dim, prefix);
    if (!key_heads || heads % key_heads || width > INT32_MAX) return false;
    const size_t channels = 2 * key_heads * dim + width;
    Impl::check_projection(qkv, x.size() / batch, channels + width);
    Impl::check_projection(ba, x.size() / batch, 2 * heads);
    Impl::check_projection(out, width, x.size() / batch);
    auto& q = *impl_->queue;
    if (!state) {
        Vec params;
        auto append = [&](const char* suffix, size_t n) {
            Vec v = tensor(prefix + suffix);
            if (v.size() != n) throw std::runtime_error("Invalid recurrent parameter: " + prefix + suffix);
            params.insert(params.end(), v.begin(), v.end());
        };
        append("ssm_conv1d.weight", 4 * channels);
        append("ssm_dt.bias", heads);
        append("ssm_a", heads);
        append("ssm_norm.weight", dim);
        state = std::make_shared<SyclDeltaState>(q, width * dim, channels, params);
    }
    if (state->memory.size() != width * dim || state->channels != channels)
        throw std::runtime_error("Inconsistent SYCL recurrent state");

    const auto& wq = impl_->matrix(qkv.data, qkv.total_bytes);
    const auto& wb = impl_->matrix(ba.data, ba.total_bytes);
    const auto& wo = impl_->matrix(out.data, out.total_bytes);
    impl_->prepare_input(x);
    impl_->reserve(impl_->gate, batch * qkv.rows);
    impl_->reserve(impl_->up, batch * ba.rows);
    impl_->reserve(impl_->activated, batch * width);
    impl_->reserve(impl_->output, batch > 1 ? std::max(x.size(), batch * channels) : x.size());
    output.resize(x.size());
    try {
        if (!x.resident) q.copy(x.host.data(), impl_->input->data(), x.size());
        impl_->project(qkv, wq, *impl_->input, *impl_->gate, batch);
        impl_->project(ba, wb, *impl_->input, *impl_->up, batch);
        if (batch > 1) {
            state->prefill(q, key_heads, heads, eps, batch, impl_->gate->data(), impl_->up->data(),
                           impl_->output->data(), impl_->activated->data());
        } else {
            state->step(q, key_heads, heads, eps, impl_->gate->data(), impl_->up->data(), impl_->activated->data());
        }
        impl_->project_result(out, wo, *impl_->activated, output, batch);
    } catch (...) {
        q.wait();
        throw;
    }
    return true;
}

bool Weights::delta_step(std::shared_ptr<SyclDeltaState>& state, const Vec& qkv,
                         size_t key_heads, const Vec& decay, const Vec& update,
                         Vec& output) {
    if (!impl_->queue) return false;
    constexpr size_t dim = SyclDeltaState::dim;
    const size_t heads = decay.size();
    if (!heads || !key_heads || update.size() != heads || heads % key_heads ||
        output.size() != product(heads, dim, "delta output") ||
        qkv.size() != 2 * key_heads * dim + output.size())
        throw std::runtime_error("Invalid SYCL delta dimensions");
    auto& q = *impl_->queue;
    const size_t cells = product(output.size(), dim, "delta state");
    if (!state) state = std::make_shared<SyclDeltaState>(q, cells);
    if (state->memory.size() != cells) throw std::runtime_error("Invalid SYCL delta state");
    auto& input = impl_->input;
    auto& result = impl_->output;
    const size_t n = qkv.size() + 2 * heads;
    if (!input || input->size() < n) input.emplace(q, n);
    if (!result || result->size() < output.size()) result.emplace(q, output.size());
    auto* x = input->data();
    auto* y = result->data();
    auto* d = x + qkv.size();
    auto* u = d + heads;
    try {
        q.memcpy(x, qkv.data(), qkv.size() * sizeof(float));
        q.memcpy(d, decay.data(), heads * sizeof(float));
        q.memcpy(u, update.data(), heads * sizeof(float));
        state->update(q, key_heads, output.size(), x, d, u, y);
        q.memcpy(output.data(), y, output.size() * sizeof(float)).wait_and_throw();
    } catch (...) {
        q.wait();
        throw;
    }
    return true;
}

// Host normalization writes directly into reusable transfer storage.
// Both prompt and decode wait for the upload before returning.
std::span<float> Weights::mixer_input(size_t count) {
    auto& buffer = impl_->mixer_input;
    if (impl_->queue && impl_->queue->get_device().has(sycl::aspect::usm_host_allocations)) {
        if (!buffer) buffer.emplace(Impl::HostAllocator(*impl_->queue));
        buffer->resize(count);
        return *buffer;
    }
    impl_->mixer_fallback.resize(count);
    return impl_->mixer_fallback;
}

// A cold or partially evicted mixer goes through mul(), which populates the
// cache. Once both matrices are present the entire chain can run in order.
bool Weights::mix_streams(const std::string& down, const std::string& up,
                          std::span<const float> x, size_t width, size_t batch, Vec& result, bool keep_hidden) {
    return mix(down, up, x, width, batch, result, keep_hidden, nullptr);
}

bool Weights::mix(const std::string& down, const std::string& up, std::span<const float> x,
                  size_t width, size_t batch, Vec& result, bool keep_hidden, Router* router,
                  float* deferred_factors) {
    if (batch != 1 && (!is_prompt_batch(batch) || !can_batch() || x.size() % batch)) return false;
    if (!impl_->queue || !width || x.empty() || x.size() % width) return false;
    const auto& a = impl_->get(down);
    const auto& b = impl_->get(up);
    const size_t channels = x.size() / batch;
    if (channels % width) return false;
    const size_t streams = channels / width;
    const size_t stride = width + streams;
    const size_t rank = b.width;
    if (a.info->shape.size() != 2 || b.info->shape.size() != 2 ||
        size_t(a.width) != channels || a.rows != rank + streams || b.rows != channels ||
        !impl_->cached_matrix(a) || !impl_->cached_matrix(b)) return false;
    auto& q = *impl_->queue;
    const Tensor* gate = nullptr;
    const Tensor* shared = nullptr;
    if (router) {
        gate = &impl_->get(router->name);
        if (!keep_hidden || batch != 1 || !impl_->decode_output || !impl_->cached_matrix(*gate) ||
            gate->info->shape.size() != 2 || size_t(gate->width) != width) return false;
        router->logits.resize(gate->rows);
        if (width == 2048 && gate->rows == 256 && gate->info->type == QUANT_F32 &&
            impl_->half_attention && has(router->shared_name)) {
            const auto& t = impl_->get(router->shared_name);
            if (t.info->type == QUANT_F32 && t.info->shape.size() <= 2 && t.width == 2048 &&
                t.rows == 1 && impl_->cached_matrix(t)) {
                if (!impl_->shared_logit) impl_->shared_logit.emplace(q, 1);
                shared = &t;
            }
        }
    }
    // Swap scratch roles for resident batches so the mixed hidden
    // vectors land directly in the next projection's input buffer.
    auto& input = keep_hidden ? impl_->output : impl_->input;
    auto& low = impl_->gate;
    auto& gates = impl_->up;
    auto& output = keep_hidden ? impl_->input : impl_->output;
    impl_->reserve(input, x.size());
    impl_->reserve(low, batch * a.rows);
    impl_->reserve(impl_->activated, batch * rank);
    impl_->reserve(gates, x.size());
    impl_->reserve(output, batch * stride);
    result.resize(batch * (keep_hidden ? streams : stride));
    const float mean = 1.0f / streams;
    const auto* src = input->data();
    auto* l = low->data();
    auto* active = impl_->activated->data();
    const auto* g = gates->data();
    auto* host = keep_hidden ? nullptr : impl_->decode_target(batch, batch * stride);
    auto* dst = host ? host : output->data();
    auto* logits = gate ? impl_->decode_target(1, gate->rows + streams) : nullptr;
    auto* factors = deferred_factors ? deferred_factors : gate ? logits + gate->rows : dst + batch * width;
    try {
        q.memcpy(input->data(), x.data(), x.size() * sizeof(float));
        impl_->project_cached(a, *input, *low, batch);
        q.parallel_for(sycl::range<1>(batch * a.rows), [=](sycl::id<1> id) {
            const size_t t = id[0] / (rank + streams), i = id[0] % (rank + streams);
            const float v = l[id[0]] * mean;
            const float s = 1.0f / (1.0f + sycl::exp(-v));
            if (i < rank) active[t * rank + i] = v * s;
            else factors[t * streams + i - rank] = 2.0f * s;
        });
        impl_->project_cached(b, *impl_->activated, *gates, batch);
        q.parallel_for(sycl::range<1>(batch * width), [=](sycl::id<1> id) {
            const size_t t = id[0] / width, col = id[0] % width;
            float sum = 0;
            for (size_t s = 0; s < streams; ++s) {
                const size_t i = t * channels + s * width + col;
                sum += src[i] * (1.0f / (1.0f + sycl::exp(-g[i])));
            }
            dst[t * width + col] = sum * mean;
        });
        if (deferred_factors) return true;
        if (gate) {
            const auto& w = impl_->cached_weights(*gate);
            if (shared) {
                impl_->project_router(w.data(), impl_->cached_weights(*shared).data(), dst, logits);
                router->shared_logit = impl_->shared_logit->data();
            } else {
                tintero::intel::project(q, gate->info->type, width, {w.data(), w.size()}, *output,
                                        {logits, gate->rows}, gate->rows, {.subgroup32 = true});
            }
            impl_->read_result(router->logits, logits, true);
            std::copy_n(factors, streams, result.data());
        } else {
            impl_->read_result(result, keep_hidden ? factors : dst, host != nullptr);
        }
    } catch (...) {
        q.wait();
        throw;
    }
    return true;
}

// Keep the mixed vector on the in-order queue. The recurrent output
// occupies the first width host floats, followed by the injection factors.
// The output readback synchronizes both writes.
Vec Weights::mix_recurrent(int layer, const std::string& down, const std::string& up,
                           std::span<const float> normalized, size_t width, RecurrentState& state, Vec& inject) {
    if (!state.device_memory || !impl_->decode_output || !width || normalized.size() % width) return {};
    const auto prefix = "blk." + std::to_string(layer) + ".";
    if (!has(prefix + "attn_qkv_gate.weight") || !has(prefix + "ssm_beta_alpha.weight")) return {};
    const auto& qkv = impl_->get(prefix + "attn_qkv_gate.weight");
    const auto& ba = impl_->get(prefix + "ssm_beta_alpha.weight");
    const auto& out = impl_->get(prefix + "ssm_out.weight");
    if (!impl_->cached_matrix(qkv) || !impl_->cached_matrix(ba) || !impl_->cached_matrix(out)) return {};

    // Size all shared scratch before the mixer borrows any of it.
    impl_->reserve(impl_->gate, qkv.rows);
    impl_->reserve(impl_->up, ba.rows);
    impl_->reserve(impl_->activated, out.width);
    const size_t streams = normalized.size() / width;
    auto* factors = impl_->decode_target(1, width + streams) + width;
    if (!mix(down, up, normalized, width, 1, inject, true, nullptr, factors)) return {};
    try {
        const Vec empty;
        Vec output = recurrent_batch(*this, layer, PromptInput(empty, width), state, 1);
        if (output.empty()) {
            impl_->queue->wait_and_throw();
            return {};
        }
        std::copy_n(factors, streams, inject.data());
        return output;
    } catch (...) {
        impl_->queue->wait();
        throw;
    }
}

void Weights::download_mixer(Vec& hidden, size_t count) {
    if (!impl_->input || count > impl_->input->size()) throw std::logic_error("Invalid mixer input size");
    hidden.resize(count);
    impl_->queue->copy(impl_->input->data(), hidden.data(), count).wait_and_throw();
}

bool Weights::mul_batch(const std::string& name, PromptInput x, Vec& result) {
    const auto& matrix = impl_->get(name);
    const size_t batch = x.size() / matrix.width;
    if (!is_prompt_batch(batch) || x.size() % matrix.width || !can_batch() || !impl_->fits({&matrix}))
        return false;
    // The indexer query is first needed at the dense-to-sparse boundary.
    // Stage it before submission so a cold miss does not serialize the chunk.
    const auto& weights = impl_->matrix(matrix.data, matrix.total_bytes);
    auto& q = *impl_->queue;
    result.resize(batch * matrix.rows);
    impl_->prepare_input(x);
    impl_->reserve(impl_->output, result.size());
    try {
        if (!x.resident) q.copy(x.host.data(), impl_->input->data(), x.size());
        impl_->project(matrix, weights, *impl_->input, *impl_->output, batch);
        q.copy(impl_->output->data(), result.data(), result.size()).wait_and_throw();
    } catch (...) {
        q.wait();
        throw;
    }
    return true;
}

Weights::ExpertBatch Weights::expert_batch(const std::string& prefix, PromptInput x,
                                           const std::vector<int>& ids, const Vec& scales, Vec& output,
                                           size_t batch, const float* shared_logit) {
    using tintero::intel::Routes;
    Routes routes;
    if (impl_->resident.empty() || ids.size() > routes.ids.size() || ids.empty() ||
        (batch != 1 && (!is_prompt_batch(batch) || !can_batch())) ||
        ids.size() % batch || ids.size() / batch > Routes::max_active || x.size() % batch) return ExpertBatch::none;
    const size_t width = x.size() / batch;
    routes.tokens = batch;
    routes.subgroup32 = impl_->subgroup32;
    routes.count = ids.size();
    std::copy(ids.begin(), ids.end(), routes.ids.begin());
    const bool fused = has(prefix + "gate_up_exps.weight");
    const auto& gate = impl_->get(prefix + (fused ? "gate_up_exps.weight" : "gate_exps.weight"));
    const auto& up = fused ? gate : impl_->get(prefix + "up_exps.weight");
    const auto& down = impl_->get(prefix + "down_exps.weight");
    const size_t hidden = down.width;
    const size_t gate_rows = hidden * (fused ? 2 : 1);
    auto validate = [&](const Tensor& t, size_t width, size_t rows) {
        const auto& shape = t.info->shape;
        if (shape.size() != 3 || shape[0] != width || shape[1] != rows ||
            !routes.count || rows > INT32_MAX)
            throw std::runtime_error("Invalid routed expert dimensions: " + t.info->name);
        for (int id : ids)
            if (id < 0 || size_t(id) >= shape[2])
                throw std::runtime_error("Invalid routed expert index: " + t.info->name);
    };
    validate(gate, width, gate_rows);
    validate(up, width, gate_rows);
    validate(down, hidden, width);

    auto& q = *impl_->queue;
    if (scales.size() != ids.size()) throw std::runtime_error("Invalid routing scales");
    const size_t count = hidden * routes.count;
    output.resize(x.size());
    impl_->prepare_input(x);
    impl_->reserve(impl_->output, width * routes.count);
    impl_->reserve(impl_->gate, gate_rows * routes.count);
    if (!fused) impl_->reserve(impl_->up, count);
    impl_->reserve(impl_->activated, count);
    // When all four shared-expert matrices are cached, reuse the routed
    // input and scratch space before returning a single combined vector.
    const auto& sg = impl_->get(prefix + "gate_shexp.weight");
    const auto& su = impl_->get(prefix + "up_shexp.weight");
    const auto& sd = impl_->get(prefix + "down_shexp.weight");
    const auto& ss = impl_->get(prefix + "gate_inp_shexp.weight");
    auto ready = [&](const Tensor& t, size_t columns, size_t rows) {
        return t.info->shape.size() <= 2 && size_t(t.width) == columns &&
               t.rows == rows && impl_->cached_matrix(t);
    };
    const size_t shared_width = sd.width;
    const bool shared = ready(sg, width, shared_width) && ready(su, width, shared_width) &&
                        ready(sd, shared_width, width) && ready(ss, width, 1);
    if ((batch > 1 || x.resident) && !shared) return ExpertBatch::none;
    if (shared) {
        impl_->reserve(impl_->gate, batch * std::max(width, shared_width));
        impl_->reserve(impl_->up, batch * shared_width);
        impl_->reserve(impl_->activated, batch * shared_width);
    }
    auto project = [&](const Tensor& t, const auto& input, auto& output) {
        const auto& w = impl_->resident.at(t.data);
        tintero::intel::project(q, t.info->type, t.width, {w.data(), w.size()},
                                *input, *output, t.info->shape[1], routes);
    };

    tintero::intel::ExpertGroups groups;
    // The in-order queue keeps intermediate activations on device until down is done.
    try {
        if (batch == 1 && !x.resident) q.memcpy(impl_->input->data(), x.host.data(), x.size() * sizeof(float));
        // Large prompt route tables and mixture weights exceed the B50's
        // kernel parameter limit. The queue orders both uploads before use.
        if (batch > 1) {
            if (!impl_->expert_scales) impl_->expert_scales.emplace(q, Routes::capacity);
            q.copy(scales.data(), impl_->expert_scales->data(), scales.size());
        }
        if (batch > 1 && gate.info->shape[2] <= 256 && up.info->shape[2] <= 256 &&
            down.info->shape[2] <= 256) {
            if (!impl_->expert_groups) impl_->expert_groups.emplace(q, Routes::capacity);
            groups.upload(q, routes, *impl_->expert_groups);
        }
        project(gate, impl_->input, impl_->gate);
        if (!fused) project(up, impl_->input, impl_->up);
        auto* g = impl_->gate->data();
        auto* a = impl_->activated->data();
        auto activate = [&](size_t n, size_t stride, bool packed) {
            const auto* u = packed ? g + stride : impl_->up->data();
            q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
                const size_t i = idx[0];
                const size_t j = packed ? i + (i / stride) * stride : i;
                a[i] = (g[j] / (1.0f + sycl::exp(-g[j]))) * u[j];
            });
        };
        activate(count, hidden, fused);
        routes.separate_inputs = true;
        project(down, impl_->activated, impl_->output);
        const float* logit = nullptr;
        if (shared) {
            if (batch == 1 && impl_->subgroup32 && width == 2048 && shared_width == 512 &&
                sg.info->type == QUANT_Q8_0 && su.info->type == QUANT_Q8_0) {
                impl_->shared_swiglu(sg, su);
            } else {
                impl_->project_cached(sg, *impl_->input, *impl_->gate, batch);
                impl_->project_cached(su, *impl_->input, *impl_->up, batch);
                activate(batch * shared_width, shared_width, false);
            }
            impl_->project_cached(sd, *impl_->activated, *impl_->gate, batch);
            if (shared_logit) {
                logit = shared_logit;
            } else {
                impl_->project_cached(ss, *impl_->input, *impl_->up, batch);
                logit = impl_->up->data();
            }
        }
        // Batched sums reuse the now-dead input. Decode can write to host USM.
        const auto* routed = impl_->output->data();
        auto* host = impl_->decode_target(batch, x.size());
        auto* sum = host ? host : impl_->input->data();
        const size_t active = routes.count / batch;
        auto accumulate = [&](auto factors) {
            if constexpr (!std::is_pointer_v<decltype(factors)>)
                std::copy(scales.begin(), scales.end(), factors.begin());
            q.parallel_for(sycl::range<1>(x.size()), [=](sycl::id<1> id) {
                constexpr bool single = !std::is_pointer_v<decltype(factors)>;
                const size_t token = single ? 0 : id[0] / width;
                const size_t col = single ? id[0] : id[0] % width;
                float value = 0;
                for (size_t i = 0; i < active; ++i) {
                    const size_t slot = token * active + i;
                    value += routed[slot * width + col] * factors[slot];
                }
                if (logit) value += g[id[0]] * (1.0f / (1.0f + sycl::exp(-logit[token])));
                sum[id[0]] = value;
            });
        };
        if (batch == 1) accumulate(std::array<float, Routes::max_active>{});
        else accumulate(impl_->expert_scales->data());
        impl_->read_result(output, sum, host != nullptr);
    } catch (...) {
        q.wait();
        throw;
    }
    return shared ? ExpertBatch::complete : ExpertBatch::routed;
}

// A cached vocabulary projection can reduce each tile on the GPU and
// return all partial maxima in one copy. Cold and streaming projections
// retain the regular chunked path so no in-flight weights can be evicted.
int Weights::greedy(const std::string& name, const Vec& x) {
    const auto& t = impl_->get(name);
    if (t.info->shape.size() != 2 || x.size() != size_t(t.width) || t.rows > INT32_MAX)
        throw std::runtime_error("Invalid vocabulary projection: " + name);
    const size_t batch = impl_->chunk / t.row_bytes;
    const auto cached = [&] {
        if (!impl_->queue || !batch) return false;
        for (size_t r = 0; r < t.rows; r += batch)
            if (!impl_->index.contains(t.data + r * t.row_bytes)) return false;
        return true;
    };
    if (!cached()) {
        const auto logits = mul(name, x);
        if (logits.empty() || !std::all_of(logits.begin(), logits.end(), [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("Invalid Qwen4 logits");
        return int(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }

    constexpr size_t lanes = 128, tile = lanes * 8;
    auto& q = *impl_->queue;
    impl_->reserve(impl_->input, x.size());
    impl_->reserve(impl_->output, std::min(batch, t.rows));
    const size_t capacity = t.rows / tile + t.rows / batch + 1;
    if (!impl_->maxima || impl_->maxima->size() < capacity) impl_->maxima.emplace(q, capacity);
    auto* partial = impl_->maxima->data();
    const auto* logits = impl_->output->data();
    std::vector<Impl::Candidate> best(capacity);
    size_t offset = 0;
    try {
        q.memcpy(impl_->input->data(), x.data(), x.size() * sizeof(float));
        for (size_t start = 0; start < t.rows; start += batch) {
            const size_t n = std::min(batch, t.rows - start);
            const auto& w = impl_->matrix(t.data + start * t.row_bytes, n * t.row_bytes);
            tintero::intel::project(q, t.info->type, x.size(), {w.data(), w.size()}, *impl_->input,
                                    *impl_->output, n, {.subgroup32 = impl_->subgroup32});
            const size_t groups = (n + tile - 1) / tile;
            q.parallel_for(sycl::nd_range<1>(groups * lanes, lanes), [=](sycl::nd_item<1> it) {
                const size_t group = it.get_group(0), lane = it.get_local_id(0);
                const float inf = std::numeric_limits<float>::infinity();
                float score = -inf;
                int id = INT32_MAX;
                for (size_t j = group * tile + lane; j < n && j < (group + 1) * tile; j += lanes) {
                    // Propagate any non-finite value to the host, even a losing logit.
                    const float value = sycl::isfinite(logits[j]) ? logits[j] : inf;
                    if (value > score) {
                        score = value;
                        id = int(start + j);
                    }
                }
                const float peak = sycl::reduce_over_group(it.get_group(), score, sycl::maximum<float>());
                const int winner = sycl::reduce_over_group(it.get_group(), score == peak ? id : INT32_MAX,
                                                           sycl::minimum<int>());
                if (!lane) partial[offset + group] = {peak, winner};
            });
            offset += groups;
        }
        q.memcpy(best.data(), partial, offset * sizeof(Impl::Candidate)).wait_and_throw();
    } catch (...) {
        q.wait();
        throw;
    }
    // Tiles are ordered by token ID. Keep the first maximum across ties.
    auto winner = best.front();
    for (size_t i = 0; i < offset; ++i) {
        if (!std::isfinite(best[i].score)) throw std::runtime_error("Invalid Qwen4 logits");
        if (best[i].score > winner.score) winner = best[i];
    }
    return winner.id;
}

Vec Weights::mul(const std::string& name, const Vec& x, int expert) {
    const auto& t = impl_->get(name);
    const auto& dims = t.info->shape;
    if (x.size() != size_t(t.width) ||
        (expert == -1 ? dims.size() > 2 : expert < 0 || dims.size() != 3 || size_t(expert) >= dims[2]))
        throw std::runtime_error("Invalid input or expert for " + name);
    const size_t rows = dims.size() > 1 ? dims[1] : 1;
    if (rows > INT32_MAX) throw std::runtime_error("Too many rows in " + name);
    const auto* data = t.data + size_t(std::max(0, expert)) * rows * t.row_bytes;
    Vec result(rows);
    if (!impl_->queue) {
        dispatch(t.info->type, [&](auto format) {
            for (size_t r = 0; r < rows; ++r) {
                double sum = 0;
                for (int i = 0; i < t.width; ++i)
                    sum += double(unpack<decltype(format)::value>(data + r * t.row_bytes, i)) * x[i];
                result[r] = float(sum);
            }
        });
        return result;
    }

    const size_t batch = impl_->chunk / t.row_bytes;
    if (!batch) throw std::runtime_error("Row exceeds SYCL chunk size: " + name);
    auto& queue = *impl_->queue;
    auto& input = impl_->input;
    auto& output = impl_->output;
    if (!input || input->size() < x.size()) input.emplace(queue, x.size());
    if (!output || output->size() < std::min(batch, rows)) output.emplace(queue, std::min(batch, rows));
    // Small single-chunk projections (including the sparse indexer)
    // can use the same host USM readback as the fused blocks.
    auto* host = rows <= 2048 && rows <= batch ? impl_->decode_target(1, rows) : nullptr;
    try {
        queue.memcpy(input->data(), x.data(), x.size() * sizeof(float));
        const auto fixed = impl_->resident.find(t.data);
        for (size_t start = 0; start < rows; start += batch) {
            const auto n = std::min(batch, rows - start);
            const auto bytes = n * t.row_bytes;
            const auto* src = data + start * t.row_bytes;
            const auto* device = fixed == impl_->resident.end()
                ? impl_->matrix(src, bytes).data()
                : fixed->second.data() + (src - t.data);
            tintero::intel::project(queue, t.info->type, x.size(), {device, bytes}, *input,
                                     {host ? host : output->data(), n}, n,
                                     {.subgroup32 = impl_->subgroup32});
            if (host) impl_->read_result(result, host, true);
            else queue.memcpy(result.data() + start, output->data(), n * sizeof(float)).wait_and_throw();
        }
    } catch (...) {
        // Drain pending copies before the caller can release x or result.
        queue.wait();
        throw;
    }
    return result;
}

} // namespace qwen4

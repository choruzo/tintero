#pragma once

#include "arch.hpp"

#include <cstddef>
#ifdef TINTERO_SYCL
#include <functional>
#include <span>
#endif
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace qwen4 {

using Vec = std::vector<float>;
struct LoraPair;
struct SyclDeltaState;
struct AttentionState;
class HadamardPlan;

// GGUF quant type IDs used by the Qwen4 weight decoders.
enum Quant : uint32_t {
    QUANT_F32     = 0,
    QUANT_F16     = 1,
    QUANT_Q5_0    = 6,
    QUANT_Q8_0    = 8,
    QUANT_Q2_K    = 10,
    QUANT_Q3_K    = 11,
    QUANT_Q4_K    = 12,
    QUANT_Q5_K    = 13,
    QUANT_Q6_K    = 14,
    QUANT_IQ2_XXS = 16,
    QUANT_IQ2_XS  = 17,
    QUANT_IQ3_XXS = 18,
    QUANT_IQ4_NL  = 20,
    QUANT_IQ3_S   = 21,
    QUANT_IQ2_S   = 22,
    QUANT_IQ4_XS  = 23,
    QUANT_IQ1_M   = 29,
    QUANT_BF16    = 30,
    QUANT_TQ1_0   = 34,
};

struct TensorView {
    const uint8_t* data = nullptr; // Device pointer if on_gpu == true, else host mmap pointer
    const uint8_t* host = nullptr; // Always valid host mmap pointer
    uint32_t type = 0;
    int width = 0;                 // shape[0] (columns / K)
    int rows = 0;                  // shape[1] (rows / N) or 1 for 1D
    int experts = 1;               // shape[2] (E) if 3D, else 1
    size_t row_bytes = 0;          // bytes per row
    size_t expert_bytes = 0;       // rows * row_bytes
    size_t total_bytes = 0;        // experts * expert_bytes
    int file_idx = -1;             // index into Weights::shard_paths()
    uint64_t file_offset = 0;      // absolute byte offset inside shard_paths()[file_idx]
    bool on_gpu = false;
    const std::vector<LoraPair>* lora = nullptr;
};

// GGUF dimensions are returned in file order. Dimension zero varies fastest.
class Weights {
public:
#ifdef TINTERO_SYCL
    struct SyclOptions {
        bool cpu = false;
        bool scalar_reference = false;
        bool preload_experts = false;
        size_t cache_mib = 512;
        bool xmx = false;
    };
    Weights(const std::string& path, SyclOptions options);
    static constexpr size_t prompt_batch = 256;
    static constexpr bool is_prompt_batch(size_t n) {
        return n == 4 || n == 8 || n == 16 || n == 32 || n == 64 || n == 128 || n == prompt_batch;
    }
    bool can_batch() const;
    int greedy(const std::string& name, const Vec& x);
    bool attention_block(const std::string& prefix, const Vec& x,
                         std::span<const std::vector<int>> selections, AttentionState& state, Vec& output,
                         const std::function<void()>& prepare_selections = {});
    // A resident prompt input borrows the mixer's device output until
    // the next projection. A scalar fallback can still download it.
    struct PromptInput {
        const Vec& host;
        size_t resident = 0;
        PromptInput(const Vec& v, size_t count = 0) : host(v), resident(count) {}
        size_t size() const { return resident ? resident : host.size(); }
    };
    Vec mix_recurrent(int layer, const std::string& down, const std::string& up,
                      std::span<const float> normalized, size_t width, struct RecurrentState& state, Vec& inject);
    void download_mixer(Vec& hidden, size_t count);
    bool recurrent_block(const std::string& prefix, PromptInput x,
                         size_t key_heads, size_t heads, float eps,
                         std::shared_ptr<SyclDeltaState>& state, Vec& output, size_t batch = 1);
    bool delta_step(std::shared_ptr<SyclDeltaState>& state, const Vec& qkv,
                    size_t key_heads, const Vec& decay, const Vec& update, Vec& output);
    std::span<float> mixer_input(size_t count);
    // With keep_hidden, result contains only the injection factors.
    // The following batched projection borrows the device input buffer.
    bool mix_streams(const std::string& down, const std::string& up,
                     std::span<const float> x, size_t width, size_t batch, Vec& result, bool keep_hidden = false);
    bool mul_batch(const std::string& name, PromptInput x, Vec& result);
    Vec moe_batch(int layer, PromptInput hidden, size_t n);
    Vec mix_moe(int layer, const std::string& down, const std::string& up,
                std::span<const float> normalized, size_t width, Vec& inject);
    enum class ExpertBatch { none, routed, complete };
    ExpertBatch expert_batch(const std::string& prefix, const Vec& x,
                             const std::vector<int>& ids, const Vec& scales, Vec& output) {
        return expert_batch(prefix, x, ids, scales, output, 1);
    }
#else
    // draft_path: the MTP head or DFlash2 drafter GGUF, or empty. An MTP head's block keeps its
    // name (blk.N after the main blocks) and its other tensors get the prefix "mtp.". A DFlash2
    // drafter's tensors all get the prefix "dflash.".
    explicit Weights(const std::string& path, const std::string& draft_path = "",
                     const std::vector<std::string>& lora_args = {});
#endif
    ~Weights();
    Weights(const Weights&) = delete;
    Weights& operator=(const Weights&) = delete;

    const Arch& arch() const;
    // The weights stored folded with a Hadamard rotation and the transform each expects of its input.
    const HadamardPlan& hadamard() const;
    // The model's metadata key for a field: its architecture name, a dot and the field.
    std::string key(const std::string& field) const { return arch().key(field); }

    bool has(const std::string& name) const;
    std::vector<int64_t> dims(const std::string& name) const;
    int64_t integer(const std::string& key) const;
    float number(const std::string& key) const;
    std::vector<int64_t> integers(const std::string& key) const;

    void check_draft_tokenizer() const;
    bool has_dflash() const;
    bool draft_has(const std::string& key) const;
    int64_t draft_integer(const std::string& key) const;
    float draft_number(const std::string& key) const;
    bool draft_bool(const std::string& key, bool fallback = false) const;
    std::vector<int64_t> draft_integers(const std::string& key) const;

    // Host reference accessors (kept for CPU reference verification & metadata).
    Vec row(const std::string& name, int64_t index);
    Vec tensor(const std::string& name);
    // W·x for the weight as trained: the input of a folded weight is transformed first.
    Vec mul(const std::string& name, const Vec& x, int expert = -1);

    // GPU-resident engine accessors.
    // Uploads model weights to VRAM in priority order, leaving at least `reserve_bytes` free.
    // `resident_extra`: memory that must stay free beside fully resident routed experts (the elastic KV growth up to
    // the context limit); when it does not fit, the experts go to the VRAM expert cache, which can give memory back.
    void prepare_gpu(size_t reserve_bytes, size_t resident_extra = 0, bool skip_mtp = false);
    // Returns descriptor for a tensor (data is a GPU pointer when on_gpu is true).
    TensorView view(const std::string& name) const;
    // Uploads a small tensor unpacked to FP32 on GPU (cached by name).
    const float* device_f32(const std::string& name);

    size_t gpu_bytes_used() const;
    void load_lora(uint64_t generation, const std::string& spec);
    void select_lora(uint64_t generation);
    size_t unload_lora(uint64_t generation);
    std::pair<int, int> lora_ranks(uint64_t generation) const;
    int dense_lora_rank() const;
    int expert_lora_rank() const;
    // Nonzero when the routed experts did not fit: the GPU memory left for a cache of them.
    size_t expert_cache_bytes() const;
    int gpu_expert_layers() const;
    int total_expert_layers() const;
    const std::vector<std::string>& shard_paths() const;

private:
#ifdef TINTERO_SYCL
    // A cached single-token router can consume the hidden vector before
    // the mixer synchronizes, returning its logits and the injection factors.
    struct Router {
        std::string name, shared_name;
        Vec logits;
        const float* shared_logit = nullptr;
    };
    bool mix(const std::string& down, const std::string& up, std::span<const float> x,
             size_t width, size_t batch, Vec& result, bool keep_hidden, Router* router,
             float* deferred_factors = nullptr);
    Vec routed(const std::string& prefix, PromptInput hidden, size_t n, const Vec& logits,
               const float* shared_logit = nullptr);
    // Batched or resident input has already been uploaded by the router.
    ExpertBatch expert_batch(const std::string& prefix, PromptInput x,
                             const std::vector<int>& ids, const Vec& scales, Vec& output, size_t batch,
                             const float* shared_logit = nullptr);
#endif
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qwen4

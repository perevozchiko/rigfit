// rigfit — know which local LLM your machine runs, and how to run it.
// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace rigfit {

constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
constexpr double kGB = 1e9;

enum class GpuBackend { None, Cuda, Metal, Rocm, Vulkan };

struct GpuInfo {
    std::string name;
    std::string vendor;            // "nvidia", "amd", "intel", "apple", "unknown"
    std::uint64_t vram_total = 0;  // bytes the GPU can use for weights + cache
    std::uint64_t vram_free = 0;   // bytes free right now (0 = unknown)
    double bandwidth_gbs = 0.0;    // memory bandwidth, GB/s (0 = unknown)
    std::string bandwidth_source;  // "driver", "table", "estimate"
    bool unified = false;          // shares system RAM (Apple Silicon, APUs)
    bool integrated = false;
    GpuBackend backend = GpuBackend::None;
};

struct CpuInfo {
    std::string name;
    int physical_cores = 0;
    int logical_threads = 0;
    int performance_cores = 0;  // Apple / hybrid CPUs, 0 = unknown
    std::vector<std::string> features;  // "avx2", "avx512f", "neon", ...
};

struct HardwareInfo {
    std::string os;
    std::string arch;
    CpuInfo cpu;
    std::uint64_t ram_total = 0;
    std::uint64_t ram_available = 0;
    std::vector<GpuInfo> gpus;
    double ram_bandwidth_gbs = 0.0;  // measured by rigfit (0 = not measured)
    std::string apple_chip;          // "Apple M3 Pro" etc, empty otherwise
    int apple_gpu_cores = 0;
};

// Everything the planner needs to know about a model, whether it comes
// from the built-in catalog or from a GGUF file on disk.
struct ModelSpec {
    std::string id;           // "qwen3:8b" or file path
    std::string name;         // display name
    std::string arch;         // gguf architecture string
    std::vector<std::string> tags;  // "chat", "code", "reasoning", "vision"
    int score = 0;            // editorial capability rank, higher is better

    double params_total = 0;   // parameters (count, not billions)
    double params_active = 0;  // parameters used per token (== total for dense)

    int n_layers = 0;
    int n_embd = 0;
    int n_head = 0;
    int n_head_kv = 0;       // average over layers that have attention
    int head_dim_k = 0;
    int head_dim_v = 0;
    int ctx_max = 0;
    int vocab = 0;

    int n_expert = 0;
    int n_expert_used = 0;

    // Attention layout: how many layers keep a full-length KV cache and how
    // many keep only a sliding window of `swa_window` tokens.
    int kv_layers_full = 0;
    int kv_layers_swa = 0;
    int swa_window = 0;

    // When the spec comes from a real file these are exact.
    bool from_file = false;
    std::string quant_label;      // "Q4_K_M" etc. for files
    double file_weight_bytes = 0;  // total tensor bytes
    double file_expert_bytes = 0;  // routed expert tensors
    double file_embd_bytes = 0;    // token embedding table (lookup only)
    bool file_has_output = true;   // false = tied embeddings

    // Catalog hints.
    std::string ollama_tag;   // "qwen3:8b"
    std::string hf_repo;      // GGUF repo for llama.cpp -hf, empty if unsure
    double fixed_size_gb = 0;    // models that ship in one native quant only
    double fixed_active_gb = 0;  // bytes read per token for those models
    std::string fixed_quant;     // e.g. "MXFP4"
};

}  // namespace rigfit

// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "types.h"

namespace rigfit {

enum class KvType { F16, Q8_0, Q4_0 };
const char* kv_name(KvType t);
double kv_bytes_per_elem(KvType t);

enum class Placement { FullGpu, Partial, CpuOnly, NoFit };
const char* placement_name(Placement p);

// Measured-vs-predicted correction from `rigfit verify`, per device class.
struct Calibration {
    double gpu = 1.0;
    double cpu = 1.0;
};

struct PlanOptions {
    int ctx = 0;                       // 0 = auto (min(model max, 16384))
    std::string quant;                 // empty = choose
    std::optional<KvType> kv;          // empty = choose (f16, then q8_0)
    double min_tps = 10.0;             // generation speed we aim for
    bool allow_low_quants = false;     // allow Q2_K
    bool cpu_only = false;             // ignore GPUs
    Calibration calib;
};

struct MemoryBreakdown {
    double weights = 0;   // bytes
    double kv = 0;
    double compute = 0;   // scratch buffers
    double total() const { return weights + kv + compute; }
};

struct Plan {
    std::string model_id;
    std::string model_name;
    std::string quant;           // weight quant used for the plan
    int quant_quality = 0;       // 0..100
    KvType kv = KvType::F16;
    int ctx = 0;
    Placement placement = Placement::NoFit;

    MemoryBreakdown mem;
    double gpu_bytes = 0;        // what ends up in GPU memory
    double cpu_bytes = 0;        // what ends up in system RAM

    int n_layers = 0;
    int gpu_layers = 0;          // -ngl (layers fully on GPU)
    int cpu_moe_layers = 0;      // --n-cpu-moe
    int threads = 0;

    double tps_start = 0;        // generation tokens/s with an empty context
    double tps_full = 0;         // generation tokens/s with the context full
    int max_ctx_on_gpu = 0;      // longest context that keeps everything on GPU
    double file_size_gb = 0;     // download size

    std::string gpu_name;        // device the plan targets
    std::vector<std::string> notes;
    std::vector<std::string> warnings;
};

// Bytes of KV cache for `ctx` tokens.
double kv_cache_bytes(const ModelSpec& m, int ctx, KvType kv);

// Weight bytes in a given quant, and bytes read per generated token.
double weight_bytes(const ModelSpec& m, const std::string& quant);
double bytes_read_per_token(const ModelSpec& m, const std::string& quant);

// The best plan for one model on this hardware.
Plan plan_model(const ModelSpec& m, const HardwareInfo& hw, const PlanOptions& opt);

// Plans for every catalog model, best first. Models that do not fit are
// kept at the end with placement NoFit.
std::vector<Plan> recommend(const std::vector<ModelSpec>& models, const HardwareInfo& hw,
                            const PlanOptions& opt, const std::string& use);

// Usable GPU memory for models on this machine (largest GPU, or Apple
// unified working set), in bytes; 0 if no usable GPU.
double gpu_capacity(const HardwareInfo& hw, const GpuInfo** which = nullptr);
double ram_capacity(const HardwareInfo& hw);

}  // namespace rigfit

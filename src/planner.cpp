// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#include "planner.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "catalog.h"

namespace rigfit {

namespace {

// Margins, in bytes.
constexpr double kGpuReserve = 1.25 * kGiB;   // desktop, driver, other apps
constexpr double kUbatch = 512;               // llama.cpp default micro-batch

// Share of peak bandwidth that decode reaches in practice. GPU numbers are
// conservative starting points; `rigfit verify` replaces them with measured
// values for the user's own machine.
constexpr double kGpuEfficiency = 0.70;
constexpr double kMetalEfficiency = 0.65;
constexpr double kCpuEfficiency = 0.92;       // of the bandwidth rigfit measured (llama-bench check: 0.95)
constexpr double kLayerOverheadS = 12e-6;     // kernel launch etc. per layer per token
constexpr double kCpuOpsPerCore = 23e9;       // Q4_K multiply-adds per core per second (llama-bench check)

// CPU matmul speed of a weight type relative to the K-quants. Q8_0 and F16
// kernels do less unpacking per weight; IQ types need table lookups.
double cpu_quant_speed(const std::string& q) {
    if (q == "Q8_0" || q == "Q4_0") return 1.5;
    if (q == "F16" || q == "BF16" || q == "F32") return 1.3;
    if (q.rfind("IQ", 0) == 0) return 0.6;
    return 1.0;
}

double compute_buffer_bytes(const ModelSpec& m) {
    // Scratch for one micro-batch: activations plus logits.
    const double vocab = m.vocab > 0 ? m.vocab : 32000;
    return 0.30 * kGiB + vocab * 4.0 * kUbatch;
}

std::string fmt_gb(double bytes) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.1f GB", bytes / kGB);
    return buf;
}

struct Device {
    double capacity = 0;   // bytes usable for model + cache
    double bandwidth = 0;  // bytes/s, effective
    bool unified = false;
    std::string name;
    int count = 0;
};

double cpu_effective_bandwidth(const HardwareInfo& hw) {
    double bw = hw.ram_bandwidth_gbs;
    if (bw <= 0) bw = 25.0;  // conservative dual-channel DDR4 if not measured
    return bw * kGB * kCpuEfficiency;
}

Device pick_gpu(const HardwareInfo& hw) {
    Device d;
    const GpuInfo* best = nullptr;
    for (const auto& g : hw.gpus) {
        if (g.vram_total == 0) continue;
        if (g.integrated && !g.unified) continue;  // shared-memory iGPU without useful VRAM
        if (!best || g.vram_total > best->vram_total) best = &g;
    }
    if (!best) return d;
    d.name = best->name;
    d.unified = best->unified;
    double bw = best->bandwidth_gbs > 0 ? best->bandwidth_gbs : 300.0;
    const double eff = best->backend == GpuBackend::Metal ? kMetalEfficiency : kGpuEfficiency;

    if (best->unified) {
        d.capacity = static_cast<double>(best->vram_total) - 1.0 * kGiB;
        d.count = 1;
    } else {
        // Same-model discrete GPUs are pooled: llama.cpp splits layers.
        for (const auto& g : hw.gpus) {
            if (g.unified || g.integrated || g.vram_total == 0) continue;
            if (g.name != best->name) continue;
            d.capacity += static_cast<double>(g.vram_total) - kGpuReserve;
            bw = std::min(bw, g.bandwidth_gbs > 0 ? g.bandwidth_gbs : bw);
            ++d.count;
        }
    }
    d.capacity = std::max(0.0, d.capacity);
    d.bandwidth = bw * kGB * eff;
    return d;
}

struct Fit {
    Placement placement = Placement::NoFit;
    double gpu_bytes = 0, cpu_bytes = 0;
    int gpu_layers = 0, cpu_moe = 0;
    double gpu_read = 0, cpu_read = 0;  // weight bytes read per token on each side
    double gpu_params = 0, cpu_params = 0;
    bool kv_on_gpu = false;
};

// Places weights, KV cache and scratch on GPU / CPU and works out how many
// bytes each side reads per generated token.
Fit place(const ModelSpec& m, const std::string& quant, double kv, const Device& gpu,
          double ram_cap, bool cpu_only) {
    Fit f;
    const double W = weight_bytes(m, quant);
    const double R = bytes_read_per_token(m, quant);
    const double C = compute_buffer_bytes(m);
    const int L = std::max(1, m.n_layers);
    const bool moe = m.n_expert > 0 && m.n_expert_used > 0;

    // Expert share of weights / reads.
    double E = 0, E_read = 0;
    if (moe) {
        if (m.from_file && m.file_expert_bytes > 0) {
            E = m.file_expert_bytes;
        } else {
            const double active_share = m.params_active / m.params_total;
            const double frac_routed = (1.0 - active_share) * m.n_expert / (m.n_expert - m.n_expert_used);
            E = W * std::clamp(frac_routed, 0.0, 0.98);
        }
        E_read = E * m.n_expert_used / m.n_expert;
    }
    const double dense = W - E;          // attention, norms, shared experts, embeddings
    const double dense_read = R - E_read;
    const double params_ratio = R > 0 ? m.params_active / R : 0;  // params per read byte

    if (!cpu_only && gpu.capacity > 0) {
        // 1. Everything on the GPU.
        if (W + kv + C <= gpu.capacity) {
            f.placement = Placement::FullGpu;
            f.gpu_bytes = W + kv + C;
            f.gpu_layers = L + 1;
            f.gpu_read = R;
            f.kv_on_gpu = true;
            if (gpu.unified) f.cpu_bytes = 0;
            return f;
        }
        if (gpu.unified) {
            // Unified memory: there is no second pool to spill into.
            return f;
        }
        // 2. MoE: keep attention + shared weights on GPU, move routed experts
        //    of some layers to system RAM (--n-cpu-moe).
        if (moe && dense + kv + C <= gpu.capacity) {
            const double per_layer_e = E / L;
            const int on_gpu = static_cast<int>(std::floor((gpu.capacity - dense - kv - C) / per_layer_e));
            const int gl = std::clamp(on_gpu, 0, L);
            f.cpu_moe = L - gl;
            f.gpu_layers = L + 1;
            f.gpu_bytes = dense + kv + C + per_layer_e * gl;
            f.cpu_bytes = per_layer_e * f.cpu_moe;
            f.gpu_read = dense_read + E_read * gl / L;
            f.cpu_read = E_read * f.cpu_moe / L;
            f.kv_on_gpu = true;
            f.placement = f.cpu_moe == 0 ? Placement::FullGpu : Placement::Partial;
            if (f.cpu_bytes > ram_cap) f.placement = Placement::NoFit;
            f.gpu_params = f.gpu_read * params_ratio;
            f.cpu_params = f.cpu_read * params_ratio;
            return f;
        }
        // 3. Dense split by layers (-ngl). The output layer stays on CPU.
        const double per_layer = (W * 0.97) / L;       // ~3% is embeddings/output
        const double per_layer_kv = kv / L;
        const double avail = gpu.capacity - C;
        const int gl = std::clamp(static_cast<int>(std::floor(avail / (per_layer + per_layer_kv))), 0, L);
        if (gl > 0) {
            f.placement = Placement::Partial;
            f.gpu_layers = gl;
            f.gpu_bytes = gl * (per_layer + per_layer_kv) + C;
            f.cpu_bytes = W - gl * per_layer + (L - gl) * per_layer_kv;
            f.gpu_read = R * 0.97 * gl / L;
            f.cpu_read = R - f.gpu_read;
            f.kv_on_gpu = false;
            if (f.cpu_bytes > ram_cap) f.placement = Placement::NoFit;
            f.gpu_params = f.gpu_read * params_ratio;
            f.cpu_params = f.cpu_read * params_ratio;
            return f;
        }
    }
    // 4. CPU only.
    if (W + kv + C <= ram_cap) {
        f.placement = Placement::CpuOnly;
        f.cpu_bytes = W + kv + C;
        f.cpu_read = R;
        f.cpu_params = m.params_active;
    }
    return f;
}

double tokens_per_second(const ModelSpec& m, const std::string& quant, const Fit& f, const Device& gpu,
                         const HardwareInfo& hw, double kv_read, const Calibration& cal) {
    if (f.placement == Placement::NoFit) return 0;
    const double cpu_bw = cpu_effective_bandwidth(hw);
    double t = 0;
    double gpu_read = f.gpu_read + (f.kv_on_gpu ? kv_read : 0);
    double cpu_read = f.cpu_read + (f.kv_on_gpu ? 0 : kv_read);
    if (gpu_read > 0 && gpu.bandwidth > 0) {
        t += gpu_read / (gpu.bandwidth * cal.gpu);
        t += kLayerOverheadS * m.n_layers;
    }
    if (cpu_read > 0) {
        const int cores = std::max(1, hw.cpu.performance_cores > 0 ? hw.cpu.performance_cores
                                                                   : hw.cpu.physical_cores);
        const double t_mem = cpu_read / cpu_bw;
        const double t_ops = 2.0 * f.cpu_params / (kCpuOpsPerCore * cpu_quant_speed(quant) * cores);
        t += std::max(t_mem, t_ops) / cal.cpu;
    }
    return t > 0 ? 1.0 / t : 0;
}

double kv_read_bytes(const ModelSpec& m, int filled, KvType kv) {
    // Every generated token reads the whole cache that is in use.
    return kv_cache_bytes(m, std::max(filled, 1), kv);
}

int default_ctx(const ModelSpec& m) {
    const int cap = m.ctx_max > 0 ? m.ctx_max : 8192;
    return std::min(cap, 16384);
}

}  // namespace

const char* kv_name(KvType t) {
    switch (t) {
        case KvType::F16: return "f16";
        case KvType::Q8_0: return "q8_0";
        case KvType::Q4_0: return "q4_0";
    }
    return "f16";
}

double kv_bytes_per_elem(KvType t) {
    switch (t) {
        case KvType::F16: return 2.0;
        case KvType::Q8_0: return 34.0 / 32.0;
        case KvType::Q4_0: return 18.0 / 32.0;
    }
    return 2.0;
}

const char* placement_name(Placement p) {
    switch (p) {
        case Placement::FullGpu: return "all on GPU";
        case Placement::Partial: return "GPU + system RAM";
        case Placement::CpuOnly: return "CPU only";
        case Placement::NoFit: return "does not fit";
    }
    return "";
}

double kv_cache_bytes(const ModelSpec& m, int ctx, KvType kv) {
    const double per_tok_layer = static_cast<double>(m.n_head_kv) * (m.head_dim_k + m.head_dim_v) *
                                 kv_bytes_per_elem(kv);
    const double swa_len = m.swa_window > 0 ? std::min<double>(ctx, m.swa_window + kUbatch) : ctx;
    return per_tok_layer * (m.kv_layers_full * static_cast<double>(ctx) + m.kv_layers_swa * swa_len);
}

double weight_bytes(const ModelSpec& m, const std::string& quant) {
    if (m.from_file) return m.file_weight_bytes;
    if (m.fixed_size_gb > 0) return m.fixed_size_gb * kGB;
    const Quant* q = find_quant(quant);
    const double bpw = q ? q->bpw : 4.89;
    return m.params_total * bpw / 8.0;
}

double bytes_read_per_token(const ModelSpec& m, const std::string& quant) {
    if (m.from_file) {
        double r = m.file_weight_bytes;
        // The embedding table is a lookup (one row per token) unless it is
        // tied and doubles as the output layer.
        if (m.file_has_output) r -= m.file_embd_bytes;
        if (m.n_expert > 0 && m.n_expert_used > 0 && m.file_expert_bytes > 0) {
            r -= m.file_expert_bytes * (1.0 - static_cast<double>(m.n_expert_used) / m.n_expert);
        }
        return std::max(r, 0.0);
    }
    if (m.fixed_active_gb > 0) return m.fixed_active_gb * kGB;
    const Quant* q = find_quant(quant);
    const double bpw = q ? q->bpw : 4.89;
    return m.params_active * bpw / 8.0;
}

double gpu_capacity(const HardwareInfo& hw, const GpuInfo** which) {
    const Device d = pick_gpu(hw);
    if (which) {
        *which = nullptr;
        for (const auto& g : hw.gpus) {
            if (g.name == d.name) { *which = &g; break; }
        }
    }
    return d.capacity;
}

double ram_capacity(const HardwareInfo& hw) {
    // OS, browser and the rest: 15% of RAM, at least 2.5 GiB, at most 6 GiB.
    const double total = static_cast<double>(hw.ram_total);
    const double reserve = std::clamp(0.15 * total, 2.5 * kGiB, 6.0 * kGiB);
    double cap = total - reserve;
    return std::max(0.0, cap);
}

Plan plan_model(const ModelSpec& m, const HardwareInfo& hw, const PlanOptions& opt) {
    Plan best;
    best.model_id = m.id;
    best.model_name = m.name;
    best.n_layers = m.n_layers;
    best.ctx = opt.ctx > 0 ? opt.ctx : default_ctx(m);
    if (m.ctx_max > 0 && best.ctx > m.ctx_max) {
        best.warnings.push_back("this model was trained for " + std::to_string(m.ctx_max) +
                                " tokens of context; longer contexts need rope scaling");
    }

    const Device gpu = opt.cpu_only ? Device{} : pick_gpu(hw);
    double ram_cap = ram_capacity(hw);
    if (gpu.unified) ram_cap = 0;  // unified: the GPU budget is the RAM budget
    best.gpu_name = gpu.name;

    // Candidate weight quants.
    std::vector<std::string> qs;
    if (m.from_file) {
        qs.push_back(m.quant_label.empty() ? "file" : m.quant_label);
    } else if (m.fixed_size_gb > 0) {
        qs.push_back(m.fixed_quant);
    } else if (!opt.quant.empty()) {
        qs.push_back(opt.quant);
    } else {
        for (const auto& q : quants()) {
            if (std::string(q.name) == "F16") continue;
            if (std::string(q.name) == "Q2_K" && !opt.allow_low_quants) continue;
            qs.push_back(q.name);
        }
    }
    std::vector<KvType> kvs;
    if (opt.kv) kvs.push_back(*opt.kv);
    else kvs = {KvType::F16, KvType::Q8_0};

    bool found = false;
    Plan fallback;  // best plan that fits but is below the speed target
    bool have_fallback = false;

    for (const auto& qn : qs) {
        for (KvType kv : kvs) {
            const double kvb = kv_cache_bytes(m, best.ctx, kv);
            Fit f = place(m, qn, kvb, gpu, ram_cap, opt.cpu_only);
            if (f.placement == Placement::NoFit) continue;

            Plan p = best;
            p.quant = qn;
            const Quant* q = find_quant(qn);
            p.quant_quality = q ? q->quality : (m.fixed_size_gb > 0 ? 95 : 90);
            p.kv = kv;
            p.placement = f.placement;
            p.mem.weights = weight_bytes(m, qn);
            p.mem.kv = kvb;
            p.mem.compute = compute_buffer_bytes(m);
            p.gpu_bytes = f.gpu_bytes;
            p.cpu_bytes = f.cpu_bytes;
            p.gpu_layers = f.gpu_layers;
            p.cpu_moe_layers = f.cpu_moe;
            p.file_size_gb = p.mem.weights / kGB;
            const int cores = hw.cpu.performance_cores > 0 ? hw.cpu.performance_cores : hw.cpu.physical_cores;
            p.threads = std::max(1, cores);
            p.tps_start = tokens_per_second(m, qn, f, gpu, hw, kv_read_bytes(m, 512, kv), opt.calib);
            p.tps_full = tokens_per_second(m, qn, f, gpu, hw, kv_read_bytes(m, best.ctx, kv), opt.calib);

            // Longest context that keeps everything on the GPU.
            if (gpu.capacity > 0) {
                const double room = gpu.capacity - p.mem.weights - p.mem.compute;
                if (room > 0) {
                    const double per_tok = kv_cache_bytes(m, 65536, kv) / 65536.0;
                    p.max_ctx_on_gpu = per_tok > 0 ? static_cast<int>(room / per_tok) : 0;
                    if (m.ctx_max > 0) p.max_ctx_on_gpu = std::min(p.max_ctx_on_gpu, m.ctx_max);
                    p.max_ctx_on_gpu = (p.max_ctx_on_gpu / 1024) * 1024;
                }
            }

            const double rated = (p.tps_start + p.tps_full) / 2.0;
            if (rated >= opt.min_tps) {
                best = p;
                found = true;
                break;
            }
            // Only trade quality or a smaller KV cache for a real gain (>3%).
            if (!have_fallback || rated > 1.03 * (fallback.tps_start + fallback.tps_full) / 2.0) {
                fallback = p;
                have_fallback = true;
            }
        }
        if (found) break;
    }

    if (!found) {
        if (have_fallback) {
            best = fallback;
            char buf[128];
            std::snprintf(buf, sizeof buf, "runs, but below your %.0f tokens/s target", opt.min_tps);
            best.warnings.push_back(buf);
        } else {
            best.placement = Placement::NoFit;
            const double need = weight_bytes(m, qs.empty() ? "Q4_K_M" : qs.back()) +
                                kv_cache_bytes(m, best.ctx, KvType::Q8_0) + compute_buffer_bytes(m);
            best.mem.weights = weight_bytes(m, qs.empty() ? "Q4_K_M" : qs.back());
            best.quant = qs.empty() ? "" : qs.back();
            best.warnings.push_back("needs about " + fmt_gb(need) + " at the smallest setting");
            return best;
        }
    }

    // Explain the choice.
    if (best.placement == Placement::Partial && best.cpu_moe_layers > 0) {
        best.notes.push_back("experts of " + std::to_string(best.cpu_moe_layers) + " of " +
                             std::to_string(m.n_layers) +
                             " layers stay in system RAM; attention and cache stay on the GPU");
    } else if (best.placement == Placement::Partial) {
        best.notes.push_back(std::to_string(best.gpu_layers) + " of " + std::to_string(m.n_layers) +
                             " layers on the GPU, the rest on the CPU");
    }
    if (best.kv != KvType::F16) {
        best.notes.push_back(std::string("KV cache in ") + kv_name(best.kv) +
                             " (needs flash attention): half the memory of f16, faster at long context");
    }
    if (const Quant* q = find_quant(best.quant); q && q->quality < 90) {
        best.warnings.push_back(std::string(best.quant) + ": " + q->note);
    }
    if (gpu.count > 1) {
        best.notes.push_back("split across " + std::to_string(gpu.count) + " GPUs");
    }
    // Current free memory check.
    if (best.placement != Placement::NoFit) {
        const double need_ram = gpu.unified ? best.gpu_bytes : best.cpu_bytes;
        if (hw.ram_available > 0 && need_ram > static_cast<double>(hw.ram_available)) {
            best.warnings.push_back("needs " + fmt_gb(need_ram) + " of RAM but only " +
                                    fmt_gb(static_cast<double>(hw.ram_available)) +
                                    " is free right now; close other apps first");
        }
    }
    return best;
}

std::vector<Plan> recommend(const std::vector<ModelSpec>& models, const HardwareInfo& hw,
                            const PlanOptions& opt, const std::string& use) {
    struct Scored {
        Plan plan;
        double score;
    };
    std::vector<Scored> out;
    for (const auto& m : models) {
        if (!use.empty() && use != "any") {
            const bool has = std::find(m.tags.begin(), m.tags.end(), use) != m.tags.end();
            if (!has) continue;
        }
        Plan p = plan_model(m, hw, opt);
        double s = m.score;
        if (p.placement == Placement::NoFit) s = -1000 + m.score;
        else {
            s -= std::max(0, 92 - p.quant_quality) * 0.4;     // prefer good quants
            const double rated = (p.tps_start + p.tps_full) / 2.0;
            // Below the speed target: after every model that meets it,
            // closest to the target first.
            if (rated < opt.min_tps) s = -500 + 100.0 * rated / opt.min_tps + m.score * 0.1;
        }
        out.push_back({std::move(p), s});
    }
    std::stable_sort(out.begin(), out.end(), [](const Scored& a, const Scored& b) {
        if (a.score != b.score) return a.score > b.score;
        return a.plan.tps_start > b.plan.tps_start;
    });
    std::vector<Plan> plans;
    plans.reserve(out.size());
    for (auto& s : out) plans.push_back(std::move(s.plan));
    return plans;
}

}  // namespace rigfit

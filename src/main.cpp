// rigfit — know which local LLM your machine runs, and how to run it.
// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "catalog.h"
#include "gguf.h"
#include "hw.h"
#include "json.h"
#include "license.h"
#include "planner.h"
#include "runtimes.h"
#include "scan.h"
#include "sys.h"
#include "verify.h"

#ifndef RIGFIT_VERSION
#define RIGFIT_VERSION "0.0.0-dev"
#endif

namespace fs = std::filesystem;
using namespace rigfit;

namespace {

constexpr int kFreeTop = 3;

struct Args {
    std::string command;
    std::vector<std::string> positional;
    PlanOptions opt;
    std::string use = "any";
    bool json = false;
    bool all = false;
    bool no_bench = false;   // skip RAM bandwidth test
    bool color = false;
    std::string llama_bench;
    std::string catalog_file;
    int repetitions = 3;
    int top = 10;
};

struct Style {
    bool on = false;
    std::string b(const std::string& s) const { return on ? "\033[1m" + s + "\033[0m" : s; }
    std::string dim(const std::string& s) const { return on ? "\033[2m" + s + "\033[0m" : s; }
    std::string green(const std::string& s) const { return on ? "\033[32m" + s + "\033[0m" : s; }
    std::string yellow(const std::string& s) const { return on ? "\033[33m" + s + "\033[0m" : s; }
    std::string red(const std::string& s) const { return on ? "\033[31m" + s + "\033[0m" : s; }
};

std::string gb(double bytes, int prec = 1) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.*f GB", prec, bytes / kGB);
    return buf;
}

std::string num(double v, int prec = 1) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.*f", prec, v);
    return buf;
}

std::string ctx_label(int ctx) {
    if (ctx >= 1024 && ctx % 1024 == 0) return std::to_string(ctx / 1024) + "K";
    return std::to_string(ctx);
}

void usage() {
    std::cout <<
        "rigfit " RIGFIT_VERSION " — which local LLM fits your machine, how fast it runs, and how to start it\n"
        "\n"
        "Usage:\n"
        "  rigfit                       best models for this machine (same as 'rigfit recommend')\n"
        "  rigfit hw                    hardware report: CPU, RAM, GPUs, memory bandwidth\n"
        "  rigfit recommend             ranked models with quant, context and speed\n"
        "  rigfit plan <model|file>     full plan and launch commands for one model     [Pro]\n"
        "  rigfit scan [dir...]         plans for the GGUF models already on this disk   [Pro]\n"
        "  rigfit verify <file.gguf>    measure real speed with llama-bench, calibrate   [Pro]\n"
        "  rigfit models                list the built-in catalog\n"
        "  rigfit activate <key>        unlock Pro with your license key\n"
        "  rigfit license               show license state\n"
        "\n"
        "Options:\n"
        "  --use chat|code|any          what the model is for (default any)\n"
        "  --ctx N                      context length in tokens (default: 16K or the model's max)\n"
        "  --quant Q4_K_M               force a weight quantization\n"
        "  --kv f16|q8_0|q4_0           force the KV cache type\n"
        "  --min-speed N                tokens/s you need (default 10)\n"
        "  --low-quants                 also consider Q2_K\n"
        "  --cpu-only                   ignore GPUs\n"
        "  --all                        show every model, not only the top ones      [Pro]\n"
        "  --json                       machine-readable output                      [Pro]\n"
        "  --catalog FILE               add models from a JSON file\n"
        "  --llama-bench PATH           llama-bench binary for 'verify'\n"
        "  --reps N                     llama-bench repetitions (default 3)\n"
        "  --no-bench                   skip the RAM bandwidth test\n"
        "  --no-color\n";
}

std::optional<Args> parse_args(int argc, char** argv, std::string& err) {
    Args a;
    a.color = sys::stdout_is_tty() && std::getenv("NO_COLOR") == nullptr;
    auto need = [&](int& i, const char* name) -> std::optional<std::string> {
        if (i + 1 >= argc) {
            err = std::string(name) + " needs a value";
            return std::nullopt;
        }
        return std::string(argv[++i]);
    };
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "-h" || s == "--help" || s == "help") {
            a.command = "help";
        } else if (s == "--version" || s == "-V") {
            a.command = "version";
        } else if (s == "--json") {
            a.json = true;
        } else if (s == "--all") {
            a.all = true;
        } else if (s == "--cpu-only") {
            a.opt.cpu_only = true;
        } else if (s == "--low-quants") {
            a.opt.allow_low_quants = true;
        } else if (s == "--no-bench") {
            a.no_bench = true;
        } else if (s == "--no-color") {
            a.color = false;
        } else if (s == "--use") {
            auto v = need(i, "--use");
            if (!v) return std::nullopt;
            if (*v != "chat" && *v != "code" && *v != "any") {
                err = "--use must be chat, code or any";
                return std::nullopt;
            }
            a.use = *v;
        } else if (s == "--ctx") {
            auto v = need(i, "--ctx");
            if (!v) return std::nullopt;
            std::string t = *v;
            int mult = 1;
            if (!t.empty() && (t.back() == 'k' || t.back() == 'K')) {
                mult = 1024;
                t.pop_back();
            }
            char* end = nullptr;
            long n = std::strtol(t.c_str(), &end, 10);
            if (!end || *end || n <= 0 || n > (1 << 24) / mult) {
                err = "--ctx must be a positive number like 8192 or 32k";
                return std::nullopt;
            }
            a.opt.ctx = static_cast<int>(n * mult);
        } else if (s == "--quant") {
            auto v = need(i, "--quant");
            if (!v) return std::nullopt;
            const Quant* q = find_quant(*v);
            if (!q) {
                err = "unknown quant '" + *v + "' (try Q8_0, Q6_K, Q5_K_M, Q4_K_M, IQ4_XS, Q3_K_M, Q2_K)";
                return std::nullopt;
            }
            a.opt.quant = q->name;
        } else if (s == "--kv") {
            auto v = need(i, "--kv");
            if (!v) return std::nullopt;
            if (*v == "f16") a.opt.kv = KvType::F16;
            else if (*v == "q8_0") a.opt.kv = KvType::Q8_0;
            else if (*v == "q4_0") a.opt.kv = KvType::Q4_0;
            else {
                err = "--kv must be f16, q8_0 or q4_0";
                return std::nullopt;
            }
        } else if (s == "--min-speed") {
            auto v = need(i, "--min-speed");
            if (!v) return std::nullopt;
            a.opt.min_tps = std::atof(v->c_str());
            if (!(a.opt.min_tps > 0)) {
                err = "--min-speed must be a positive number";
                return std::nullopt;
            }
        } else if (s == "--llama-bench") {
            auto v = need(i, "--llama-bench");
            if (!v) return std::nullopt;
            a.llama_bench = *v;
        } else if (s == "--catalog") {
            auto v = need(i, "--catalog");
            if (!v) return std::nullopt;
            a.catalog_file = *v;
        } else if (s == "--reps") {
            auto v = need(i, "--reps");
            if (!v) return std::nullopt;
            a.repetitions = std::clamp(std::atoi(v->c_str()), 1, 20);
        } else if (!s.empty() && s[0] == '-' && s.size() > 1) {
            err = "unknown option " + s;
            return std::nullopt;
        } else if (a.command.empty()) {
            a.command = s;
        } else {
            a.positional.push_back(s);
        }
    }
    if (a.command.empty()) a.command = "recommend";
    return a;
}

// ---------- JSON helpers ----------

json::Value hw_json(const HardwareInfo& hw) {
    json::Value o = json::Value::object();
    o.set("os", hw.os);
    o.set("arch", hw.arch);
    json::Value cpu = json::Value::object();
    cpu.set("name", hw.cpu.name);
    cpu.set("cores", hw.cpu.physical_cores);
    cpu.set("threads", hw.cpu.logical_threads);
    cpu.set("performance_cores", hw.cpu.performance_cores);
    json::Value feats = json::Value::array();
    for (const auto& f : hw.cpu.features) feats.push(f);
    cpu.set("features", feats);
    o.set("cpu", cpu);
    o.set("ram_total_bytes", static_cast<double>(hw.ram_total));
    o.set("ram_available_bytes", static_cast<double>(hw.ram_available));
    o.set("ram_bandwidth_gbs", hw.ram_bandwidth_gbs);
    if (!hw.apple_chip.empty()) {
        o.set("apple_chip", hw.apple_chip);
        o.set("apple_gpu_cores", hw.apple_gpu_cores);
    }
    json::Value gpus = json::Value::array();
    for (const auto& g : hw.gpus) {
        json::Value j = json::Value::object();
        j.set("name", g.name);
        j.set("vendor", g.vendor);
        j.set("backend", backend_name(g.backend));
        j.set("memory_bytes", static_cast<double>(g.vram_total));
        j.set("free_bytes", static_cast<double>(g.vram_free));
        j.set("bandwidth_gbs", g.bandwidth_gbs);
        j.set("bandwidth_source", g.bandwidth_source);
        j.set("unified", g.unified);
        j.set("integrated", g.integrated);
        gpus.push(j);
    }
    o.set("gpus", gpus);
    return o;
}

json::Value plan_json(const Plan& p, const std::vector<RuntimeRecipe>* rs) {
    json::Value o = json::Value::object();
    o.set("model", p.model_id);
    o.set("name", p.model_name);
    o.set("fits", p.placement != Placement::NoFit);
    o.set("placement", placement_name(p.placement));
    o.set("quant", p.quant);
    o.set("quality", p.quant_quality);
    o.set("kv_cache", kv_name(p.kv));
    o.set("context", p.ctx);
    o.set("tokens_per_second", p.tps_start);
    o.set("tokens_per_second_full_context", p.tps_full);
    o.set("weights_bytes", p.mem.weights);
    o.set("kv_bytes", p.mem.kv);
    o.set("compute_bytes", p.mem.compute);
    o.set("gpu_bytes", p.gpu_bytes);
    o.set("ram_bytes", p.cpu_bytes);
    o.set("gpu_layers", p.gpu_layers);
    o.set("layers", p.n_layers);
    o.set("cpu_moe_layers", p.cpu_moe_layers);
    o.set("threads", p.threads);
    o.set("max_context_on_gpu", p.max_ctx_on_gpu);
    o.set("download_gb", p.file_size_gb);
    o.set("gpu", p.gpu_name);
    json::Value notes = json::Value::array();
    for (const auto& n : p.notes) notes.push(n);
    o.set("notes", notes);
    json::Value warns = json::Value::array();
    for (const auto& n : p.warnings) warns.push(n);
    o.set("warnings", warns);
    if (rs) {
        json::Value runs = json::Value::array();
        for (const auto& r : *rs) {
            json::Value j = json::Value::object();
            j.set("runtime", r.runtime);
            json::Value lines = json::Value::array();
            for (const auto& l : r.lines) lines.push(l);
            j.set("lines", lines);
            json::Value rn = json::Value::array();
            for (const auto& l : r.notes) rn.push(l);
            j.set("notes", rn);
            runs.push(j);
        }
        o.set("run", runs);
    }
    return o;
}

// ---------- text output ----------

void print_hw(const HardwareInfo& hw, const Style& st) {
    std::cout << st.b("Machine") << "  " << hw.os << " " << hw.arch << "\n";
    std::cout << "  CPU    " << (hw.cpu.name.empty() ? "unknown" : hw.cpu.name) << " — "
              << hw.cpu.physical_cores << " cores / " << hw.cpu.logical_threads << " threads";
    if (hw.cpu.performance_cores > 0 && hw.cpu.performance_cores != hw.cpu.physical_cores)
        std::cout << " (" << hw.cpu.performance_cores << " performance)";
    if (!hw.cpu.features.empty()) {
        std::cout << "  [";
        for (std::size_t i = 0; i < hw.cpu.features.size(); ++i) std::cout << (i ? " " : "") << hw.cpu.features[i];
        std::cout << "]";
    }
    std::cout << "\n";
    std::cout << "  RAM    " << gb(static_cast<double>(hw.ram_total)) << " total, "
              << gb(static_cast<double>(hw.ram_available)) << " free now";
    if (hw.ram_bandwidth_gbs > 0) std::cout << ", " << st.b(num(hw.ram_bandwidth_gbs, 0) + " GB/s") << " measured";
    std::cout << "\n";
    if (hw.gpus.empty()) std::cout << "  GPU    none usable for LLMs found\n";
    for (const auto& g : hw.gpus) {
        std::cout << "  GPU    " << g.name << " — " << gb(static_cast<double>(g.vram_total))
                  << (g.unified ? " usable (shared with RAM)" : "");
        if (g.vram_free > 0 && !g.unified) std::cout << ", " << gb(static_cast<double>(g.vram_free)) << " free";
        if (g.bandwidth_gbs > 0)
            std::cout << ", " << num(g.bandwidth_gbs, 0) << " GB/s" << st.dim(" (" + g.bandwidth_source + ")");
        std::cout << ", " << backend_name(g.backend) << "\n";
    }
}

std::string placement_text(const Plan& p) {
    switch (p.placement) {
        case Placement::FullGpu: return "all on " + (p.gpu_name.empty() ? std::string("GPU") : p.gpu_name);
        case Placement::Partial:
            if (p.cpu_moe_layers > 0)
                return "GPU + experts of " + std::to_string(p.cpu_moe_layers) + " layers in RAM";
            return std::to_string(p.gpu_layers) + "/" + std::to_string(p.n_layers) + " layers on GPU";
        case Placement::CpuOnly: return "CPU + RAM";
        case Placement::NoFit: return "does not fit";
    }
    return "";
}

void print_table(const std::vector<Plan>& plans, const Style& st) {
    std::printf("  %-3s %-28s %-8s %-6s %-8s %10s  %s\n", "#", "model", "quant", "ctx", "memory", "speed", "where");
    int i = 0;
    for (const auto& p : plans) {
        ++i;
        std::string speed = p.placement == Placement::NoFit ? "—" : num(p.tps_start, p.tps_start < 10 ? 1 : 0) + " t/s";
        std::string mem = gb(p.mem.total());
        std::string name = p.model_id.size() > 28 ? p.model_id.substr(0, 27) + "…" : p.model_id;
        std::string line;
        char buf[256];
        std::snprintf(buf, sizeof buf, "  %-3d %-28s %-8s %-6s %-8s %10s  %s", i, name.c_str(), p.quant.c_str(),
                      ctx_label(p.ctx).c_str(), mem.c_str(), speed.c_str(), placement_text(p).c_str());
        line = buf;
        if (p.placement == Placement::NoFit) line = st.dim(line);
        else if (!p.warnings.empty()) line = st.yellow(line);
        std::cout << line << "\n";
    }
}

void print_plan(const ModelSpec& m, const Plan& p, const HardwareInfo& hw, const Style& st) {
    std::cout << st.b(p.model_name.empty() ? p.model_id : p.model_name);
    if (m.from_file) std::cout << st.dim("  " + m.id);
    std::cout << "\n";
    if (p.placement == Placement::NoFit) {
        std::cout << "  " << st.red("Does not fit on this machine") << ": needs about " << gb(p.mem.total())
                  << " even at " << p.quant << " with a " << p.ctx << "-token context; this machine has "
                  << gb(std::max(gpu_capacity(hw), ram_capacity(hw))) << " for models.\n";
        for (const auto& w : p.warnings) std::cout << "  ! " << w << "\n";
        return;
    }
    std::cout << "  Weights   " << p.quant << " (quality " << p.quant_quality << "/100), " << gb(p.mem.weights) << "\n";
    std::cout << "  Context   " << p.ctx << " tokens, KV cache " << kv_name(p.kv) << " " << gb(p.mem.kv, 2) << "\n";
    std::cout << "  Memory    " << gb(p.mem.total()) << " total: " << gb(p.gpu_bytes) << " GPU, " << gb(p.cpu_bytes)
              << " RAM\n";
    std::cout << "  Where     " << placement_text(p) << "\n";
    std::cout << "  Speed     " << st.green("~" + num(p.tps_start, p.tps_start < 10 ? 1 : 0) + " tokens/s")
              << " at the start, ~" << num(p.tps_full, p.tps_full < 10 ? 1 : 0) << " with a full context\n";
    if (p.max_ctx_on_gpu > 0 && p.placement == Placement::FullGpu)
        std::cout << "  Longest context that stays on the GPU: " << p.max_ctx_on_gpu << " tokens\n";
    if (p.file_size_gb > 0) std::cout << "  Download  " << num(p.file_size_gb) << " GB\n";
    for (const auto& n : p.notes) std::cout << "  - " << n << "\n";
    for (const auto& w : p.warnings) std::cout << "  " << st.yellow("! " + w) << "\n";
    for (const auto& r : recipes(m, p, hw)) {
        std::cout << "\n  " << st.b(r.runtime) << "\n";
        for (const auto& l : r.lines) std::cout << "    " << l << "\n";
        for (const auto& n : r.notes) std::cout << "    " << st.dim("# " + n) << "\n";
    }
}

void pro_hint(const Style& st, const std::string& what) {
    std::cout << "\n" << st.dim(what + " is part of rigfit Pro.");
    if (*buy_url()) std::cout << st.dim(std::string(" Get a key at ") + buy_url() + " and run 'rigfit activate <key>'.");
    else std::cout << st.dim(" Run 'rigfit activate <key>' with your license key.");
    std::cout << "\n";
}

// ---------- commands ----------

HardwareInfo get_hw(const Args& a, const Style& st) {
    HardwareInfo hw = detect_hardware();
    if (!a.no_bench) {
        if (!a.json && st.on) std::cerr << st.dim("measuring memory bandwidth…") << "\r" << std::flush;
        hw.ram_bandwidth_gbs = measure_ram_bandwidth_gbs(hw.ram_available);
        if (!a.json && st.on) std::cerr << "                            \r" << std::flush;
    }
    return hw;
}

int cmd_hw(const Args& a, const Style& st, bool pro) {
    HardwareInfo hw = get_hw(a, st);
    if (a.json && pro) {
        std::cout << hw_json(hw).dump() << "\n";
        return 0;
    }
    print_hw(hw, st);
    const GpuInfo* g = nullptr;
    double cap = a.opt.cpu_only ? 0 : gpu_capacity(hw, &g);
    std::cout << "\n  For models: " << gb(cap) << " fast GPU memory, " << gb(ram_capacity(hw)) << " RAM\n";
    if (a.json) pro_hint(st, "JSON output");
    return 0;
}

int cmd_recommend(Args a, const Style& st, bool pro) {
    HardwareInfo hw = get_hw(a, st);
    a.opt.calib = load_calibration();
    auto plans = recommend(catalog(), hw, a.opt, a.use);
    int show = a.all && pro ? static_cast<int>(plans.size()) : (pro ? a.top : kFreeTop);
    std::vector<Plan> top;
    for (const auto& p : plans) {
        if (static_cast<int>(top.size()) >= show) break;
        if (p.placement == Placement::NoFit && !(a.all && pro)) continue;
        top.push_back(p);
    }
    if (a.json && pro) {
        json::Value o = json::Value::object();
        o.set("hardware", hw_json(hw));
        json::Value arr = json::Value::array();
        for (const auto& p : top) {
            auto m = find_model(p.model_id);
            auto rs = m ? recipes(*m, p, hw) : std::vector<RuntimeRecipe>{};
            arr.push(plan_json(p, &rs));
        }
        o.set("models", arr);
        std::cout << o.dump() << "\n";
        return 0;
    }
    print_hw(hw, st);
    std::cout << "\n" << st.b("Best models for this machine") << st.dim("  (use: " + a.use + ", aiming for "
              + num(a.opt.min_tps, 0) + "+ tokens/s)") << "\n";
    if (top.empty()) {
        std::cout << "  Nothing in the catalog fits. Try --low-quants or a smaller --ctx.\n";
        return 0;
    }
    print_table(top, st);
    auto best = find_model(top.front().model_id);
    if (best) {
        std::cout << "\n";
        print_plan(*best, top.front(), hw, st);
    }
    if (!pro) pro_hint(st, "The full ranked list, plans for any model or GGUF file, scanning your downloaded models and speed calibration");
    else if (!a.all) std::cout << "\n" << st.dim("rigfit plan <model> shows the plan and commands for any of these; --all lists every model.") << "\n";
    if (a.json && !pro) pro_hint(st, "JSON output");
    return 0;
}

int cmd_plan(Args a, const Style& st) {
    if (a.positional.empty()) {
        std::cerr << "rigfit plan: give a model id (see 'rigfit models') or a .gguf file\n";
        return 2;
    }
    HardwareInfo hw = get_hw(a, st);
    a.opt.calib = load_calibration();
    json::Value out = json::Value::array();
    int rc = 0;
    for (const auto& target : a.positional) {
        ModelSpec m;
        std::error_code ec;
        if (fs::is_regular_file(target, ec)) {
            FoundModel f = load_gguf(target);
            if (!f.error.empty()) {
                std::cerr << target << ": " << f.error << "\n";
                rc = 1;
                continue;
            }
            m = f.spec;
        } else if (auto c = find_model(target)) {
            m = *c;
        } else {
            std::cerr << "unknown model '" << target << "'. Run 'rigfit models' for the list, or pass a .gguf file.\n";
            rc = 1;
            continue;
        }
        Plan p = plan_model(m, hw, a.opt);
        if (a.json) {
            auto rs = recipes(m, p, hw);
            out.push(plan_json(p, &rs));
        } else {
            print_plan(m, p, hw, st);
            std::cout << "\n";
        }
    }
    if (a.json) std::cout << (out.elements().size() == 1 ? out.elements()[0].dump() : out.dump()) << "\n";
    return rc;
}

int cmd_scan(Args a, const Style& st) {
    std::vector<std::string> dirs = a.positional.empty() ? default_model_dirs() : a.positional;
    HardwareInfo hw = get_hw(a, st);
    a.opt.calib = load_calibration();
    auto found = scan_models(dirs);
    if (a.json) {
        json::Value arr = json::Value::array();
        for (const auto& f : found) {
            json::Value j = json::Value::object();
            j.set("path", f.path);
            j.set("label", f.label);
            j.set("source", f.source);
            if (!f.error.empty()) {
                j.set("error", f.error);
            } else {
                PlanOptions o = a.opt;
                o.quant = f.spec.quant_label;
                Plan p = plan_model(f.spec, hw, o);
                auto rs = recipes(f.spec, p, hw);
                j.set("plan", plan_json(p, &rs));
            }
            arr.push(j);
        }
        std::cout << arr.dump() << "\n";
        return 0;
    }
    if (found.empty()) {
        std::cout << "No GGUF models found in:\n";
        for (const auto& d : dirs) std::cout << "  " << d << "\n";
        std::cout << "Pass a folder: rigfit scan /path/to/models\n";
        return 0;
    }
    std::cout << st.b("Models on this disk") << "\n";
    std::printf("  %-40s %-8s %-6s %-8s %10s  %s\n", "model", "quant", "ctx", "memory", "speed", "where");
    for (const auto& f : found) {
        std::string label = f.label.size() > 40 ? f.label.substr(0, 39) + "…" : f.label;
        if (!f.error.empty()) {
            std::cout << "  " << st.dim(label + "  (" + f.error + ")") << "\n";
            continue;
        }
        Plan p = plan_model(f.spec, hw, a.opt);
        std::string speed = p.placement == Placement::NoFit ? "—" : num(p.tps_start, p.tps_start < 10 ? 1 : 0) + " t/s";
        char buf[256];
        std::snprintf(buf, sizeof buf, "  %-40s %-8s %-6s %-8s %10s  %s", label.c_str(), p.quant.c_str(),
                      ctx_label(p.ctx).c_str(), gb(p.mem.total()).c_str(), speed.c_str(), placement_text(p).c_str());
        std::string line = buf;
        std::cout << (p.placement == Placement::NoFit ? st.dim(line) : line) << "\n";
    }
    std::cout << "\n" << st.dim("rigfit plan <file.gguf> prints the launch commands for one of them.") << "\n";
    return 0;
}

int cmd_verify(Args a, const Style& st) {
    if (a.positional.size() != 1) {
        std::cerr << "rigfit verify: give one .gguf file\n";
        return 2;
    }
    FoundModel f = load_gguf(a.positional[0]);
    if (!f.error.empty()) {
        std::cerr << a.positional[0] << ": " << f.error << "\n";
        return 1;
    }
    HardwareInfo hw = get_hw(a, st);
    // Predict without the old calibration so the new ratio is clean.
    PlanOptions o = a.opt;
    o.calib = Calibration{};
    Plan p = plan_model(f.spec, hw, o);
    if (p.placement == Placement::NoFit) {
        std::cerr << "This model does not fit on this machine, nothing to measure.\n";
        return 1;
    }
    if (!a.json) std::cout << "Running llama-bench (" << a.repetitions << " runs)…\n" << std::flush;
    VerifyResult r = verify_with_llama_bench(f.spec, p, a.llama_bench, a.repetitions);
    if (!r.ok) {
        std::cerr << "verify: " << r.error << "\n";
        return 1;
    }
    bool saved = save_calibration_point(r, hw);
    if (a.json) {
        json::Value o2 = json::Value::object();
        o2.set("model", f.spec.id);
        o2.set("device", r.device);
        o2.set("predicted_tps", r.predicted_tps);
        o2.set("measured_tps", r.measured_tps);
        o2.set("measured_prompt_tps", r.measured_prompt_tps);
        o2.set("ratio", r.ratio);
        o2.set("command", r.command);
        o2.set("calibration_saved", saved);
        std::cout << o2.dump() << "\n";
        return 0;
    }
    std::cout << "  " << r.command << "\n";
    std::cout << "  Predicted " << num(r.predicted_tps) << " tokens/s, measured " << st.b(num(r.measured_tps))
              << " tokens/s (prompt " << num(r.measured_prompt_tps, 0) << " tokens/s)\n";
    double err = std::fabs(r.ratio - 1.0) * 100;
    std::cout << "  Prediction was off by " << num(err, 0) << "%. ";
    std::cout << (saved ? "Saved: future " + r.device + " plans on this machine use this measurement.\n"
                        : "Could not save the calibration.\n");
    return 0;
}

int cmd_models(const Args& a, bool pro) {
    if (a.json && pro) {
        json::Value arr = json::Value::array();
        for (const auto& m : catalog()) {
            json::Value j = json::Value::object();
            j.set("id", m.id);
            j.set("name", m.name);
            j.set("arch", m.arch);
            json::Value tags = json::Value::array();
            for (const auto& t : m.tags) tags.push(t);
            j.set("tags", tags);
            j.set("params_b", m.params_total / 1e9);
            j.set("active_params_b", m.params_active / 1e9);
            j.set("context", m.ctx_max);
            j.set("ollama", m.ollama_tag);
            j.set("hf_repo", m.hf_repo);
            arr.push(j);
        }
        std::cout << arr.dump() << "\n";
        return 0;
    }
    std::printf("  %-24s %-28s %9s %9s  %s\n", "id", "name", "params", "context", "for");
    for (const auto& m : catalog()) {
        std::string params = num(m.params_total / 1e9, m.params_total < 1e10 ? 1 : 0) + "B";
        if (m.params_active < m.params_total * 0.9) params += "/" + num(m.params_active / 1e9, 1);
        std::string tags;
        for (const auto& t : m.tags) tags += (tags.empty() ? "" : ", ") + t;
        std::printf("  %-24s %-28s %9s %9s  %s\n", m.id.c_str(), m.name.c_str(), params.c_str(),
                    ctx_label(m.ctx_max).c_str(), tags.c_str());
    }
    return 0;
}

int cmd_activate(const Args& a) {
    if (a.positional.size() != 1) {
        std::cerr << "rigfit activate: give your license key\n";
        return 2;
    }
    LicenseState s = activate_license(a.positional[0]);
    std::cout << s.message << "\n";
    return s.pro ? 0 : 1;
}

int cmd_license() {
    LicenseState s = license_state();
    if (s.pro) {
        std::cout << "rigfit Pro" << (s.key_hint.empty() ? "" : ", key …" + s.key_hint)
                  << (s.email.empty() ? "" : ", " + s.email) << "\n";
        if (!s.message.empty()) std::cout << s.message << "\n";
    } else {
        std::cout << "rigfit Free" << (s.message.empty() ? "" : " (" + s.message + ")") << "\n";
        if (*buy_url()) std::cout << "Pro: " << buy_url() << "\n";
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::string err;
    auto parsed = parse_args(argc, argv, err);
    if (!parsed) {
        std::cerr << "rigfit: " << err << "\nRun 'rigfit --help' for usage.\n";
        return 2;
    }
    Args a = *parsed;
    Style st{a.color && !a.json};

    if (!a.catalog_file.empty()) {
        std::string cerr_msg;
        int n = load_user_catalog(a.catalog_file, &cerr_msg);
        if (n == 0) {
            std::cerr << "rigfit: could not load " << a.catalog_file << (cerr_msg.empty() ? "" : ": " + cerr_msg)
                      << "\n";
            return 2;
        }
    } else {
        // Optional per-user catalog.
        std::string auto_path = (fs::path(sys::config_dir()) / "models.json").string();
        std::error_code ec;
        if (fs::exists(auto_path, ec)) {
            std::string e;
            if (load_user_catalog(auto_path, &e) == 0 && !e.empty())
                std::cerr << "rigfit: ignoring " << auto_path << ": " << e << "\n";
        }
    }

    const bool pro = license_state().pro;
    const std::string& c = a.command;
    try {
        if (c == "help") {
            usage();
            return 0;
        }
        if (c == "version") {
            std::cout << "rigfit " RIGFIT_VERSION << (pro ? " Pro" : " Free") << "\n";
            return 0;
        }
        if (c == "hw") return cmd_hw(a, st, pro);
        if (c == "recommend") return cmd_recommend(a, st, pro);
        if (c == "models") return cmd_models(a, pro);
        if (c == "activate") return cmd_activate(a);
        if (c == "license") return cmd_license();
        if (c == "deactivate") {
            std::cout << (deactivate_license() ? "License removed from this machine.\n" : "No license stored.\n");
            return 0;
        }
        if (c == "plan" || c == "scan" || c == "verify") {
            if (!pro) {
                std::cout << "'rigfit " << c << "' needs rigfit Pro.";
                if (*buy_url()) std::cout << " Get a key at " << buy_url() << ",";
                std::cout << " then run 'rigfit activate <key>'.\nFree: 'rigfit' shows the best "
                          << kFreeTop << " models for this machine with launch commands.\n";
                return 3;
            }
            if (c == "plan") return cmd_plan(a, st);
            if (c == "scan") return cmd_scan(a, st);
            return cmd_verify(a, st);
        }
    } catch (const std::exception& e) {
        std::cerr << "rigfit: " << e.what() << "\n";
        return 1;
    }
    std::cerr << "rigfit: unknown command '" << c << "'. Run 'rigfit --help'.\n";
    return 2;
}

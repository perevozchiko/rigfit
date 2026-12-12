// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#include "verify.h"

#include <algorithm>
#include <cmath>
#include <ctime>
#include <filesystem>

#include "json.h"
#include "sys.h"

namespace rigfit {

namespace fs = std::filesystem;

namespace {

std::string calib_path() { return (fs::path(sys::config_dir()) / "calibration.json").string(); }

std::string hw_key(const HardwareInfo& hw) {
    std::string k = hw.cpu.name;
    for (const auto& g : hw.gpus) {
        if (!g.integrated || g.unified) k += " | " + g.name;
    }
    return k;
}

}  // namespace

VerifyResult verify_with_llama_bench(const ModelSpec& m, const Plan& p, const std::string& bench_override,
                                     int repetitions) {
    VerifyResult r;
    if (!m.from_file) {
        r.error = "verify needs a GGUF file on disk";
        return r;
    }
    if (p.placement == Placement::NoFit) {
        r.error = "the model does not fit, nothing to measure";
        return r;
    }
    auto bench = sys::which(bench_override.empty() ? "llama-bench" : bench_override);
    if (!bench) {
        r.error = "llama-bench not found. Install llama.cpp (it ships llama-bench) or pass --llama-bench PATH";
        return r;
    }
    r.bench_path = *bench;

    std::vector<std::string> argv = {*bench, "-m", m.id, "-p", "512", "-n", "64",
                                     "-r", std::to_string(std::max(1, repetitions)), "-o", "json"};
    switch (p.placement) {
        case Placement::FullGpu: argv.insert(argv.end(), {"-ngl", "999"}); break;
        case Placement::Partial:
            if (p.cpu_moe_layers > 0) argv.insert(argv.end(), {"-ngl", "999", "-ncmoe", std::to_string(p.cpu_moe_layers)});
            else argv.insert(argv.end(), {"-ngl", std::to_string(p.gpu_layers)});
            break;
        default: argv.insert(argv.end(), {"-ngl", "0"}); break;
    }
    if (p.placement != Placement::FullGpu) argv.insert(argv.end(), {"-t", std::to_string(p.threads)});
    for (const auto& a : argv) r.command += (r.command.empty() ? "" : " ") + a;

    const sys::ProcResult pr = sys::run(argv);
    if (!pr.started) {
        r.error = "could not start " + *bench;
        return r;
    }
    // llama-bench prints the JSON array on stdout; skip anything before '['.
    const auto start = pr.out.find('[');
    if (pr.exit_code != 0 || start == std::string::npos) {
        r.error = "llama-bench failed (exit code " + std::to_string(pr.exit_code) +
                  "). Try running the command yourself to see its error: " + r.command;
        return r;
    }
    std::string err;
    auto doc = json::parse(pr.out.substr(start), &err);
    if (!doc || !doc->is_array()) {
        r.error = "could not read llama-bench output: " + err;
        return r;
    }
    for (const auto& e : doc->elements()) {
        const double n_gen = e["n_gen"].as_number();
        const double n_prompt = e["n_prompt"].as_number();
        const double ts = e["avg_ts"].as_number();
        if (n_gen > 0 && n_prompt == 0) r.measured_tps = ts;
        if (n_prompt > 0 && n_gen == 0) r.measured_prompt_tps = ts;
    }
    if (r.measured_tps <= 0) {
        r.error = "llama-bench gave no generation result";
        return r;
    }
    r.predicted_tps = p.tps_start;
    r.ratio = r.predicted_tps > 0 ? r.measured_tps / r.predicted_tps : 0;
    r.device = p.placement == Placement::CpuOnly ? "cpu" : p.placement == Placement::FullGpu ? "gpu" : "mixed";
    r.ok = true;
    return r;
}

Calibration load_calibration() {
    Calibration c;
    auto text = sys::read_text(calib_path());
    if (!text) return c;
    auto doc = json::parse(*text);
    if (!doc) return c;
    c.gpu = std::clamp((*doc)["gpu"].as_number(1.0), 0.3, 3.0);
    c.cpu = std::clamp((*doc)["cpu"].as_number(1.0), 0.3, 3.0);
    return c;
}

bool save_calibration_point(const VerifyResult& r, const HardwareInfo& hw) {
    if (!r.ok || r.ratio <= 0 || r.device == "mixed") return false;
    json::Value doc = json::Value::object();
    if (auto text = sys::read_text(calib_path())) {
        if (auto d = json::parse(*text); d && d->is_object()) doc = *d;
    }
    // A different machine (e.g. a copied config) starts over.
    if (doc["hardware"].as_string() != hw_key(hw)) doc = json::Value::object();
    const Calibration old = {std::clamp(doc["gpu"].as_number(1.0), 0.3, 3.0),
                             std::clamp(doc["cpu"].as_number(1.0), 0.3, 3.0)};
    // The prediction already included the old factor; fold the new ratio in.
    const double prev = r.device == "gpu" ? old.gpu : old.cpu;
    const double next = std::clamp(prev * r.ratio, 0.3, 3.0);

    json::Value out = json::Value::object();
    out.set("hardware", hw_key(hw));
    out.set("gpu", r.device == "gpu" ? next : old.gpu);
    out.set("cpu", r.device == "cpu" ? next : old.cpu);
    json::Value hist = json::Value::array();
    for (const auto& h : doc["history"].elements()) hist.push(h);
    json::Value point = json::Value::object();
    point.set("time", static_cast<long long>(std::time(nullptr)));
    point.set("device", r.device);
    point.set("predicted_tps", r.predicted_tps);
    point.set("measured_tps", r.measured_tps);
    hist.push(point);
    out.set("history", hist);
    return sys::write_text(calib_path(), out.dump());
}

}  // namespace rigfit

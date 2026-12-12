// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#include "runtimes.h"

#include <algorithm>
#include <cctype>
#include <cstdio>

#include "catalog.h"

namespace rigfit {

std::string shell_quote(const std::string& s, bool windows) {
    const bool plain = !s.empty() && std::all_of(s.begin(), s.end(), [](char c) {
        return std::isalnum(static_cast<unsigned char>(c)) || c == '/' || c == '.' || c == '_' ||
               c == '-' || c == ':' || c == '=' || c == ',' || c == '+';
    });
    if (plain) return s;
    if (windows) {
        std::string out = "\"";
        for (char c : s) {
            if (c == '"') out += "\\\"";
            else out += c;
        }
        return out + "\"";
    }
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    return out + "'";
}

namespace {

std::string ollama_name(const ModelSpec& m) {
    std::string n = m.ollama_tag;
    if (n.empty()) {
        n = m.id;
        if (m.from_file) {  // file stem
            const auto slash = n.find_last_of("/\\");
            if (slash != std::string::npos) n = n.substr(slash + 1);
            if (n.size() > 5 && n.compare(n.size() - 5, 5, ".gguf") == 0) n.resize(n.size() - 5);
        }
    }
    std::string out;
    for (char c : n) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (std::isalnum(u)) out += static_cast<char>(std::tolower(u));
        else if (!out.empty() && out.back() != '-') out += '-';
    }
    while (!out.empty() && out.back() == '-') out.pop_back();
    if (out.size() > 48) out.resize(48);
    return (out.empty() ? std::string("model") : out) + "-rigfit";
}

std::string to_lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

}  // namespace

std::vector<RuntimeRecipe> recipes(const ModelSpec& m, const Plan& p, const HardwareInfo& hw) {
    std::vector<RuntimeRecipe> out;
    if (p.placement == Placement::NoFit) return out;
    const bool win = hw.os == "Windows";
    const bool apple = !hw.apple_chip.empty();
    const bool kvq = p.kv != KvType::F16;
    const bool fixed = m.fixed_size_gb > 0;

    // ---- llama.cpp -------------------------------------------------------
    {
        RuntimeRecipe r;
        r.runtime = "llama.cpp";
        std::string cmd = "llama-server ";
        if (m.from_file) {
            cmd += "-m " + shell_quote(m.id, win);
        } else if (!m.hf_repo.empty()) {
            cmd += "-hf " + m.hf_repo + (fixed ? "" : ":" + p.quant);
        } else {
            cmd += "-m " + shell_quote("<path to " + m.name + " " + p.quant + ".gguf>", win);
        }
        cmd += " -c " + std::to_string(p.ctx);
        switch (p.placement) {
            case Placement::FullGpu: cmd += " -ngl 999"; break;
            case Placement::Partial:
                if (p.cpu_moe_layers > 0) {
                    cmd += " -ngl 999 --n-cpu-moe " + std::to_string(p.cpu_moe_layers);
                } else {
                    cmd += " -ngl " + std::to_string(p.gpu_layers);
                }
                break;
            case Placement::CpuOnly: cmd += " -ngl 0"; break;
            default: break;
        }
        if (p.placement != Placement::FullGpu) cmd += " -t " + std::to_string(p.threads);
        cmd += " -fa on";
        if (kvq) cmd += std::string(" -ctk ") + kv_name(p.kv) + " -ctv " + kv_name(p.kv);
        cmd += " --jinja";
        r.lines.push_back(cmd);
        r.notes.push_back("Opens a chat page and an OpenAI-compatible API at http://127.0.0.1:8080");
        if (!m.from_file && m.hf_repo.empty()) {
            r.notes.push_back("Download the " + p.quant + " GGUF of " + m.name + " first and put its path after -m");
        }
        if (p.placement == Placement::Partial) {
            r.notes.push_back("Recent llama.cpp builds also fit layers automatically (--fit on); "
                              "these values are what rigfit expects that to pick");
        }
        out.push_back(r);
    }

    // ---- Ollama ----------------------------------------------------------
    {
        RuntimeRecipe r;
        r.runtime = "Ollama";
        std::string from;
        if (m.from_file && !m.ollama_tag.empty()) {
            from = m.ollama_tag;  // already in Ollama
        } else if (m.from_file) {
            from = shell_quote(m.id, win);
        } else if (!m.ollama_tag.empty() && (fixed || p.quant == "Q4_K_M")) {
            from = m.ollama_tag;  // the default tag on ollama.com is Q4_K_M (MXFP4 for gpt-oss)
        } else if (!m.hf_repo.empty()) {
            from = "hf.co/" + m.hf_repo + ":" + p.quant;
        } else {
            from = (m.ollama_tag.empty() ? m.id : m.ollama_tag);
            r.notes.push_back("Pick the " + to_lower(p.quant) + " tag on ollama.com for this model");
        }
        if (!m.from_file) r.lines.push_back("ollama pull " + from);
        r.lines.push_back("# Modelfile:");
        r.lines.push_back("FROM " + from);
        r.lines.push_back("PARAMETER num_ctx " + std::to_string(p.ctx));
        if (p.placement == Placement::Partial && p.cpu_moe_layers == 0) {
            r.lines.push_back("PARAMETER num_gpu " + std::to_string(p.gpu_layers));
        } else if (p.placement == Placement::CpuOnly) {
            r.lines.push_back("PARAMETER num_gpu 0");
        }
        r.lines.push_back("# then:");
        r.lines.push_back("ollama create " + ollama_name(m) + " -f Modelfile");
        r.lines.push_back("ollama run " + ollama_name(m));
        std::string env = "OLLAMA_FLASH_ATTENTION=1";
        if (kvq) env += std::string(" OLLAMA_KV_CACHE_TYPE=") + kv_name(p.kv);
        if (win) {
            r.notes.push_back("Set these for the Ollama server (System > Environment Variables), then restart Ollama: " + env);
        } else if (hw.os == "macOS") {
            r.notes.push_back("Set for the Ollama app with launchctl setenv, then restart it: " + env);
        } else {
            r.notes.push_back("Server settings (systemctl edit ollama, Environment=...): " + env);
        }
        if (p.placement == Placement::Partial && p.cpu_moe_layers > 0) {
            r.notes.push_back("Ollama cannot keep only the experts on the CPU, so it splits whole layers "
                              "and is slower here than llama.cpp or LM Studio");
        }
        out.push_back(r);
    }

    // ---- LM Studio -------------------------------------------------------
    {
        RuntimeRecipe r;
        r.runtime = "LM Studio";
        char buf[160];
        r.lines.push_back("Context Length: " + std::to_string(p.ctx));
        if (p.placement == Placement::FullGpu) {
            r.lines.push_back("GPU Offload: " + std::to_string(m.n_layers) + " / " + std::to_string(m.n_layers) + " (max)");
        } else if (p.placement == Placement::Partial && p.cpu_moe_layers > 0) {
            r.lines.push_back("GPU Offload: " + std::to_string(m.n_layers) + " / " + std::to_string(m.n_layers) + " (max)");
            r.lines.push_back("Force Model Expert Weights onto CPU: On");
            r.notes.push_back("If your LM Studio version has a per-layer setting for MoE weights on the CPU, set it to " +
                              std::to_string(p.cpu_moe_layers) + " layers; that is faster than all of them");
        } else if (p.placement == Placement::Partial) {
            r.lines.push_back("GPU Offload: " + std::to_string(p.gpu_layers) + " / " + std::to_string(m.n_layers));
        } else {
            r.lines.push_back("GPU Offload: 0");
        }
        r.lines.push_back("Flash Attention: On");
        if (kvq) {
            std::snprintf(buf, sizeof buf, "K Cache Quantization Type: %s, V Cache Quantization Type: %s",
                          kv_name(p.kv), kv_name(p.kv));
            r.lines.push_back(buf);
        }
        if (p.placement != Placement::FullGpu) r.lines.push_back("CPU Thread Pool Size: " + std::to_string(p.threads));
        out.push_back(r);
    }

    // ---- MLX (Apple Silicon) ---------------------------------------------
    if (apple && !m.from_file) {
        RuntimeRecipe r;
        r.runtime = "MLX";
        const Quant* q = find_quant(p.quant);
        const int bits = q && q->bpw >= 7.5 ? 8 : q && q->bpw >= 5.5 ? 6 : 4;
        r.lines.push_back("Look for an mlx-community build of " + m.name + " in " + std::to_string(bits) + "-bit");
        r.lines.push_back("mlx_lm.server --model mlx-community/<that model>");
        r.notes.push_back("MLX keeps its own copy of the model; memory use is close to the GGUF numbers above");
        out.push_back(r);
    }
    return out;
}

}  // namespace rigfit

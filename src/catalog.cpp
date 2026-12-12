// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#include "catalog.h"

#include <fstream>
#include <sstream>

#include "json.h"

namespace rigfit {

const std::vector<Quant>& quants() {
    // bpw = file size / parameter count for typical GGUF files (token
    // embeddings and output are kept at higher precision, so these are a
    // little above the nominal block rate).
    static const std::vector<Quant> q = {
        {"F16", 16.0, 100, "full precision", "fp16"},
        {"Q8_0", 8.5, 99, "practically lossless", "q8_0"},
        {"Q6_K", 6.56, 97, "near lossless", "q6_K"},
        {"Q5_K_M", 5.69, 95, "very small quality loss", "q5_K_M"},
        {"Q4_K_M", 4.89, 92, "small quality loss, the usual default", ""},
        {"IQ4_XS", 4.46, 90, "small quality loss, smaller file", "iq4_XS"},
        {"Q3_K_M", 3.91, 82, "noticeable quality loss", "q3_K_M"},
        {"Q2_K", 3.17, 65, "large quality loss, last resort", "q2_K"},
    };
    return q;
}

const Quant* find_quant(const std::string& name) {
    for (const auto& q : quants()) {
        std::string a = q.name, b = name;
        for (auto& c : a) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        for (auto& c : b) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        if (a == b) return &q;
    }
    return nullptr;
}

namespace {

struct Entry {
    const char* id;
    const char* name;
    const char* arch;
    const char* tags;
    int score;
    double total_b, active_b;
    int layers, embd, heads, kv_heads, head_dim, ctx, vocab;
    int experts, experts_used;
    int swa_window, swa_pattern;  // pattern N: one full-attention layer in N
    const char* hf_repo;
    double fixed_gb = 0, fixed_active_gb = 0;
    const char* fixed_quant = "";
};

// Architecture numbers are from each model's published config. `score` is
// rigfit's own editorial ranking of general usefulness (higher is better);
// it is a tie-breaker between models that fit, not a benchmark result.
const Entry kEntries[] = {
    {"llama3.2:1b", "Llama 3.2 1B Instruct", "llama", "chat", 18, 1.24, 1.24, 16, 2048, 32, 8, 64, 131072, 128256, 0, 0, 0, 0, "unsloth/Llama-3.2-1B-Instruct-GGUF"},
    {"llama3.2:3b", "Llama 3.2 3B Instruct", "llama", "chat", 30, 3.21, 3.21, 28, 3072, 24, 8, 128, 131072, 128256, 0, 0, 0, 0, "unsloth/Llama-3.2-3B-Instruct-GGUF"},
    {"llama3.1:8b", "Llama 3.1 8B Instruct", "llama", "chat", 40, 8.03, 8.03, 32, 4096, 32, 8, 128, 131072, 128256, 0, 0, 0, 0, "unsloth/Llama-3.1-8B-Instruct-GGUF"},
    {"llama3.3:70b", "Llama 3.3 70B Instruct", "llama", "chat", 70, 70.6, 70.6, 80, 8192, 64, 8, 128, 131072, 128256, 0, 0, 0, 0, "unsloth/Llama-3.3-70B-Instruct-GGUF"},
    {"mistral:7b", "Mistral 7B Instruct v0.3", "llama", "chat", 26, 7.25, 7.25, 32, 4096, 32, 8, 128, 32768, 32768, 0, 0, 0, 0, ""},
    {"qwen3:1.7b", "Qwen3 1.7B", "qwen3", "chat,reasoning", 27, 2.03, 2.03, 28, 2048, 16, 8, 128, 40960, 151936, 0, 0, 0, 0, "unsloth/Qwen3-1.7B-GGUF"},
    {"qwen3:4b", "Qwen3 4B", "qwen3", "chat,reasoning", 40, 4.02, 4.02, 36, 2560, 32, 8, 128, 40960, 151936, 0, 0, 0, 0, "unsloth/Qwen3-4B-GGUF"},
    {"qwen3:8b", "Qwen3 8B", "qwen3", "chat,reasoning", 50, 8.19, 8.19, 36, 4096, 32, 8, 128, 40960, 151936, 0, 0, 0, 0, "unsloth/Qwen3-8B-GGUF"},
    {"qwen3:14b", "Qwen3 14B", "qwen3", "chat,reasoning", 58, 14.8, 14.8, 40, 5120, 40, 8, 128, 40960, 151936, 0, 0, 0, 0, "unsloth/Qwen3-14B-GGUF"},
    {"qwen3:32b", "Qwen3 32B", "qwen3", "chat,reasoning", 68, 32.8, 32.8, 64, 5120, 64, 8, 128, 40960, 151936, 0, 0, 0, 0, "unsloth/Qwen3-32B-GGUF"},
    {"qwen3:30b", "Qwen3 30B-A3B (MoE)", "qwen3moe", "chat,reasoning", 63, 30.5, 3.3, 48, 2048, 32, 4, 128, 40960, 151936, 128, 8, 0, 0, "unsloth/Qwen3-30B-A3B-GGUF"},
    {"qwen3:235b", "Qwen3 235B-A22B (MoE)", "qwen3moe", "chat,reasoning", 82, 235.1, 22.2, 94, 4096, 64, 4, 128, 40960, 151936, 128, 8, 0, 0, "unsloth/Qwen3-235B-A22B-GGUF"},
    {"qwen3-coder:30b", "Qwen3 Coder 30B-A3B (MoE)", "qwen3moe", "code", 66, 30.5, 3.3, 48, 2048, 32, 4, 128, 262144, 151936, 128, 8, 0, 0, "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF"},
    {"qwen2.5-coder:7b", "Qwen2.5 Coder 7B Instruct", "qwen2", "code", 42, 7.62, 7.62, 28, 3584, 28, 4, 128, 32768, 152064, 0, 0, 0, 0, ""},
    {"qwen2.5-coder:14b", "Qwen2.5 Coder 14B Instruct", "qwen2", "code", 54, 14.8, 14.8, 48, 5120, 40, 8, 128, 32768, 152064, 0, 0, 0, 0, ""},
    {"qwen2.5-coder:32b", "Qwen2.5 Coder 32B Instruct", "qwen2", "code", 64, 32.8, 32.8, 64, 5120, 40, 8, 128, 32768, 152064, 0, 0, 0, 0, ""},
    {"gemma3:4b", "Gemma 3 4B", "gemma3", "chat,vision", 37, 3.88, 3.88, 34, 2560, 8, 4, 256, 131072, 262208, 0, 0, 1024, 6, "unsloth/gemma-3-4b-it-GGUF"},
    {"gemma3:12b", "Gemma 3 12B", "gemma3", "chat,vision", 55, 11.8, 11.8, 48, 3840, 16, 8, 256, 131072, 262208, 0, 0, 1024, 6, "unsloth/gemma-3-12b-it-GGUF"},
    {"gemma3:27b", "Gemma 3 27B", "gemma3", "chat,vision", 66, 27.0, 27.0, 62, 5376, 32, 16, 128, 131072, 262208, 0, 0, 1024, 6, "unsloth/gemma-3-27b-it-GGUF"},
    {"mistral-small3.2:24b", "Mistral Small 3.2 24B", "llama", "chat,vision", 62, 23.6, 23.6, 40, 5120, 32, 8, 128, 131072, 131072, 0, 0, 0, 0, "unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF"},
    {"devstral:24b", "Devstral Small 24B", "llama", "code", 63, 23.6, 23.6, 40, 5120, 32, 8, 128, 131072, 131072, 0, 0, 0, 0, ""},
    {"phi4:14b", "Phi-4 14B", "phi3", "chat,reasoning", 54, 14.7, 14.7, 40, 5120, 40, 10, 128, 16384, 100352, 0, 0, 0, 0, "unsloth/phi-4-GGUF"},
    {"gpt-oss:20b", "gpt-oss 20B (MoE)", "gpt-oss", "chat,reasoning,code", 64, 20.91, 3.61, 24, 2880, 64, 8, 64, 131072, 201088, 32, 4, 128, 2, "ggml-org/gpt-oss-20b-GGUF", 12.1, 2.6, "MXFP4"},
    {"gpt-oss:120b", "gpt-oss 120B (MoE)", "gpt-oss", "chat,reasoning,code", 78, 116.8, 5.13, 36, 2880, 64, 8, 64, 131072, 201088, 128, 4, 128, 2, "ggml-org/gpt-oss-120b-GGUF", 63.2, 3.55, "MXFP4"},
};

std::vector<std::string> split_tags(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string t;
    while (std::getline(ss, t, ',')) {
        if (!t.empty()) out.push_back(t);
    }
    return out;
}

ModelSpec from_entry(const Entry& e) {
    ModelSpec m;
    m.id = e.id;
    m.name = e.name;
    m.arch = e.arch;
    m.tags = split_tags(e.tags);
    m.score = e.score;
    m.params_total = e.total_b * 1e9;
    m.params_active = e.active_b * 1e9;
    m.n_layers = e.layers;
    m.n_embd = e.embd;
    m.n_head = e.heads;
    m.n_head_kv = e.kv_heads;
    m.head_dim_k = e.head_dim;
    m.head_dim_v = e.head_dim;
    m.ctx_max = e.ctx;
    m.vocab = e.vocab;
    m.n_expert = e.experts;
    m.n_expert_used = e.experts_used;
    m.swa_window = e.swa_window;
    if (e.swa_pattern > 1) {
        const int full = e.layers / e.swa_pattern;
        m.kv_layers_full = full;
        m.kv_layers_swa = e.layers - full;
    } else {
        m.kv_layers_full = e.layers;
    }
    m.ollama_tag = e.id;
    m.hf_repo = e.hf_repo;
    m.fixed_size_gb = e.fixed_gb;
    m.fixed_active_gb = e.fixed_active_gb;
    m.fixed_quant = e.fixed_quant;
    if (e.experts > 0) m.tags.push_back("moe");
    return m;
}

std::vector<ModelSpec>& mutable_catalog() {
    static std::vector<ModelSpec> c = [] {
        std::vector<ModelSpec> v;
        for (const auto& e : kEntries) v.push_back(from_entry(e));
        return v;
    }();
    return c;
}

int get_int(const json::Value& o, const char* k, int def = 0) {
    return static_cast<int>(o[k].as_number(def));
}

}  // namespace

const std::vector<ModelSpec>& catalog() { return mutable_catalog(); }

std::optional<ModelSpec> find_model(const std::string& id) {
    for (const auto& m : catalog()) {
        if (m.id == id) return m;
    }
    // Accept Ollama-style aliases: "qwen3:30b-a3b" etc.
    for (const auto& m : catalog()) {
        if (id.rfind(m.id, 0) == 0 && id.size() > m.id.size() && id[m.id.size()] == '-') return m;
    }
    return std::nullopt;
}

int load_user_catalog(const std::string& path, std::string* error) {
    std::ifstream in(path);
    if (!in) return 0;
    std::stringstream ss;
    ss << in.rdbuf();
    std::string err;
    auto doc = json::parse(ss.str(), &err);
    if (!doc || !doc->is_array()) {
        if (error) *error = path + ": " + (doc ? "expected a JSON array" : err);
        return 0;
    }
    int n = 0;
    for (const auto& o : doc->elements()) {
        if (!o.is_object() || o["id"].as_string().empty()) continue;
        ModelSpec m;
        m.id = o["id"].as_string();
        m.name = o["name"].as_string().empty() ? m.id : o["name"].as_string();
        m.arch = o["arch"].as_string();
        for (const auto& t : o["tags"].elements()) m.tags.push_back(t.as_string());
        m.score = get_int(o, "score", 50);
        m.params_total = o["params_b"].as_number() * 1e9;
        m.params_active = o["active_params_b"].as_number(o["params_b"].as_number()) * 1e9;
        m.n_layers = get_int(o, "layers");
        m.n_embd = get_int(o, "embedding");
        m.n_head = get_int(o, "heads");
        m.n_head_kv = get_int(o, "kv_heads", m.n_head);
        m.head_dim_k = get_int(o, "head_dim", m.n_head ? m.n_embd / m.n_head : 0);
        m.head_dim_v = m.head_dim_k;
        m.ctx_max = get_int(o, "context", 8192);
        m.vocab = get_int(o, "vocab", 32000);
        m.n_expert = get_int(o, "experts");
        m.n_expert_used = get_int(o, "experts_used");
        m.swa_window = get_int(o, "sliding_window");
        const int pattern = get_int(o, "sliding_window_pattern");
        const int attn_layers = get_int(o, "attention_layers", m.n_layers);
        if (m.swa_window > 0 && pattern > 1) {
            m.kv_layers_full = attn_layers / pattern;
            m.kv_layers_swa = attn_layers - m.kv_layers_full;
        } else {
            m.kv_layers_full = attn_layers;
        }
        m.ollama_tag = o["ollama"].as_string();
        m.hf_repo = o["hf_repo"].as_string();
        if (m.params_total <= 0 || m.n_layers <= 0 || m.n_head <= 0) {
            if (error) *error = path + ": model '" + m.id + "' needs params_b, layers and heads";
            continue;
        }
        if (m.n_expert > 0) m.tags.push_back("moe");
        auto& c = mutable_catalog();
        bool replaced = false;
        for (auto& existing : c) {
            if (existing.id == m.id) { existing = m; replaced = true; }
        }
        if (!replaced) c.push_back(m);
        ++n;
    }
    return n;
}

}  // namespace rigfit

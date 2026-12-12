// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#include "gguf.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

namespace rigfit::gguf {

namespace {

struct TypeInfo {
    std::uint32_t id;
    const char* name;
    std::uint32_t block;  // elements per block
    std::uint32_t size;   // bytes per block
};

// Exact values from ggml (ggml.c type_traits / ggml-common.h block structs).
constexpr std::array<TypeInfo, 37> kTypes{{
    {0, "F32", 1, 4},        {1, "F16", 1, 2},        {2, "Q4_0", 32, 18},
    {3, "Q4_1", 32, 20},     {6, "Q5_0", 32, 22},     {7, "Q5_1", 32, 24},
    {8, "Q8_0", 32, 34},     {9, "Q8_1", 32, 36},     {10, "Q2_K", 256, 84},
    {11, "Q3_K", 256, 110},  {12, "Q4_K", 256, 144},  {13, "Q5_K", 256, 176},
    {14, "Q6_K", 256, 210},  {15, "Q8_K", 256, 292},  {16, "IQ2_XXS", 256, 66},
    {17, "IQ2_XS", 256, 74}, {18, "IQ3_XXS", 256, 98}, {19, "IQ1_S", 256, 50},
    {20, "IQ4_NL", 32, 18},  {21, "IQ3_S", 256, 110}, {22, "IQ2_S", 256, 82},
    {23, "IQ4_XS", 256, 136}, {24, "I8", 1, 1},       {25, "I16", 1, 2},
    {26, "I32", 1, 4},       {27, "I64", 1, 8},       {28, "F64", 1, 8},
    {29, "IQ1_M", 256, 56},  {30, "BF16", 1, 2},      {34, "TQ1_0", 256, 54},
    {35, "TQ2_0", 256, 66},  {39, "MXFP4", 32, 17},   {40, "NVFP4", 64, 36},
    {41, "Q1_0", 128, 18},   {42, "Q2_0", 64, 18},    {43, "F8_E4M3", 1, 1},
    {44, "?", 0, 0},
}};

const TypeInfo* find_type(std::uint32_t id) {
    for (const auto& t : kTypes) {
        if (t.id == id && t.block != 0) return &t;
    }
    return nullptr;
}

enum : std::uint32_t {
    T_U8 = 0, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STRING, T_ARRAY,
    T_U64, T_I64, T_F64
};

constexpr std::uint64_t kMaxKv = 1u << 20;
constexpr std::uint64_t kMaxTensors = 1u << 22;
constexpr std::uint64_t kMaxNumericArray = 1u << 16;  // keep small arrays only
constexpr std::uint32_t kMaxDims = 8;

// Byte source over either a file or memory. Reads are bounded by `size`.
class Reader {
public:
    explicit Reader(std::ifstream* f, std::uint64_t size) : file_(f), size_(size) {}
    Reader(const std::uint8_t* data, std::uint64_t size) : mem_(data), size_(size) {}

    bool read(void* out, std::uint64_t n) {
        if (n > size_ - std::min(pos_, size_)) return false;
        if (file_) {
            file_->read(static_cast<char*>(out), static_cast<std::streamsize>(n));
            if (!*file_) return false;
        } else {
            std::memcpy(out, mem_ + pos_, n);
        }
        pos_ += n;
        return true;
    }

    bool skip(std::uint64_t n) {
        if (n > size_ - std::min(pos_, size_)) return false;
        if (file_) {
            file_->seekg(static_cast<std::streamoff>(n), std::ios::cur);
            if (!*file_) return false;
        }
        pos_ += n;
        return true;
    }

    template <class T>
    bool get(T& v) { return read(&v, sizeof(T)); }

    bool get_string(std::string& s) {
        std::uint64_t len = 0;
        if (!get(len)) return false;
        if (len > size_ - std::min(pos_, size_) || len > (1u << 24)) return false;
        s.resize(static_cast<std::size_t>(len));
        return len == 0 || read(s.data(), len);
    }

    bool skip_string() {
        std::uint64_t len = 0;
        return get(len) && skip(len);
    }

    std::uint64_t pos() const { return pos_; }
    std::uint64_t size() const { return size_; }

private:
    std::ifstream* file_ = nullptr;
    const std::uint8_t* mem_ = nullptr;
    std::uint64_t size_ = 0;
    std::uint64_t pos_ = 0;
};

std::uint64_t scalar_size(std::uint32_t t) {
    switch (t) {
        case T_U8: case T_I8: case T_BOOL: return 1;
        case T_U16: case T_I16: return 2;
        case T_U32: case T_I32: case T_F32: return 4;
        case T_U64: case T_I64: case T_F64: return 8;
        default: return 0;
    }
}

bool read_number(Reader& r, std::uint32_t t, double& out, Value* v) {
    switch (t) {
        case T_U8: { std::uint8_t x; if (!r.get(x)) return false; out = x; if (v) v->scalar = std::uint64_t{x}; return true; }
        case T_I8: { std::int8_t x; if (!r.get(x)) return false; out = x; if (v) v->scalar = std::int64_t{x}; return true; }
        case T_U16: { std::uint16_t x; if (!r.get(x)) return false; out = x; if (v) v->scalar = std::uint64_t{x}; return true; }
        case T_I16: { std::int16_t x; if (!r.get(x)) return false; out = x; if (v) v->scalar = std::int64_t{x}; return true; }
        case T_U32: { std::uint32_t x; if (!r.get(x)) return false; out = x; if (v) v->scalar = std::uint64_t{x}; return true; }
        case T_I32: { std::int32_t x; if (!r.get(x)) return false; out = x; if (v) v->scalar = std::int64_t{x}; return true; }
        case T_U64: { std::uint64_t x; if (!r.get(x)) return false; out = static_cast<double>(x); if (v) v->scalar = x; return true; }
        case T_I64: { std::int64_t x; if (!r.get(x)) return false; out = static_cast<double>(x); if (v) v->scalar = x; return true; }
        case T_F32: { float x; if (!r.get(x)) return false; out = x; if (v) v->scalar = static_cast<double>(x); return true; }
        case T_F64: { double x; if (!r.get(x)) return false; out = x; if (v) v->scalar = x; return true; }
        case T_BOOL: { std::uint8_t x; if (!r.get(x)) return false; out = x ? 1 : 0; if (v) v->scalar = x != 0; return true; }
        default: return false;
    }
}

bool read_value(Reader& r, std::uint32_t type, Value& v) {
    if (type == T_STRING) {
        std::string s;
        if (!r.get_string(s)) return false;
        v.scalar = std::move(s);
        return true;
    }
    if (type == T_ARRAY) {
        std::uint32_t et = 0;
        std::uint64_t n = 0;
        if (!r.get(et) || !r.get(n)) return false;
        v.is_array = true;
        v.array_len = n;
        if (et == T_STRING) {
            for (std::uint64_t i = 0; i < n; ++i) {
                if (!r.skip_string()) return false;
            }
            return true;
        }
        if (et == T_ARRAY) return false;  // nested arrays are not used by llama.cpp
        const std::uint64_t es = scalar_size(et);
        if (es == 0) return false;
        if (n > (r.size() - r.pos()) / es) return false;
        if (n <= kMaxNumericArray) {
            v.array_numbers.reserve(static_cast<std::size_t>(n));
            for (std::uint64_t i = 0; i < n; ++i) {
                double d = 0;
                if (!read_number(r, et, d, nullptr)) return false;
                v.array_numbers.push_back(d);
            }
            return true;
        }
        return r.skip(n * es);
    }
    double ignored = 0;
    return read_number(r, type, ignored, &v);
}

std::variant<File, ParseError> parse(Reader& r) {
    File f;
    f.file_size = r.size();
    char magic[4];
    if (!r.read(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0) {
        return ParseError{"not a GGUF file"};
    }
    if (!r.get(f.version)) return ParseError{"truncated header"};
    if (f.version < 2 || f.version > 3) {
        return ParseError{"unsupported GGUF version " + std::to_string(f.version)};
    }
    std::uint64_t n_tensors = 0, n_kv = 0;
    if (!r.get(n_tensors) || !r.get(n_kv)) return ParseError{"truncated header"};
    if (n_kv > kMaxKv || n_tensors > kMaxTensors) return ParseError{"implausible header counts"};

    for (std::uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        std::uint32_t type = 0;
        if (!r.get_string(key) || !r.get(type)) return ParseError{"truncated metadata"};
        Value v;
        if (!read_value(r, type, v)) return ParseError{"bad metadata value for key '" + key + "'"};
        f.kv[key] = std::move(v);
    }

    f.tensors.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(n_tensors, 65536)));
    for (std::uint64_t i = 0; i < n_tensors; ++i) {
        TensorInfo t;
        std::uint32_t n_dims = 0;
        if (!r.get_string(t.name) || !r.get(n_dims)) return ParseError{"truncated tensor table"};
        if (n_dims == 0 || n_dims > kMaxDims) return ParseError{"bad tensor rank in '" + t.name + "'"};
        std::uint64_t elements = 1;
        for (std::uint32_t d = 0; d < n_dims; ++d) {
            std::uint64_t dim = 0;
            if (!r.get(dim)) return ParseError{"truncated tensor table"};
            if (dim != 0 && elements > std::numeric_limits<std::uint64_t>::max() / dim) {
                return ParseError{"tensor too large: '" + t.name + "'"};
            }
            elements *= dim;
            t.dims.push_back(dim);
        }
        std::uint64_t offset = 0;
        if (!r.get(t.type) || !r.get(offset)) return ParseError{"truncated tensor table"};
        auto b = tensor_bytes(t.type, elements);
        if (!b) return ParseError{"unknown tensor type " + std::to_string(t.type) + " in '" + t.name + "'"};
        t.bytes = *b;
        f.tensors.push_back(std::move(t));
    }
    return f;
}

std::optional<double> num(const File& f, const std::string& key) {
    auto it = f.kv.find(key);
    if (it == f.kv.end()) return std::nullopt;
    const Value& v = it->second;
    if (v.is_array) {
        if (v.array_numbers.empty()) return std::nullopt;
        // Per-layer arrays: use the mean over non-zero entries (layers
        // without attention carry 0 in head_count_kv arrays).
        double sum = 0;
        int n = 0;
        for (double d : v.array_numbers) {
            if (d > 0) { sum += d; ++n; }
        }
        if (n == 0) return 0.0;
        return sum / n;
    }
    if (auto p = std::get_if<std::int64_t>(&v.scalar)) return static_cast<double>(*p);
    if (auto p = std::get_if<std::uint64_t>(&v.scalar)) return static_cast<double>(*p);
    if (auto p = std::get_if<double>(&v.scalar)) return *p;
    if (auto p = std::get_if<bool>(&v.scalar)) return *p ? 1.0 : 0.0;
    return std::nullopt;
}

std::string str(const File& f, const std::string& key) {
    auto it = f.kv.find(key);
    if (it == f.kv.end()) return {};
    return it->second.as_string().value_or("");
}

// Number of layers whose attention is sliding-window, for architectures where
// llama.cpp hard-codes the pattern (src/models/*.cpp: load_swa_pattern).
int default_swa_pattern(const std::string& arch, bool& dense_first) {
    dense_first = false;
    if (arch == "gemma2" || arch == "gpt-oss") return 2;
    if (arch == "gemma3" || arch == "gemma-embedding") return 6;
    if (arch == "gemma3n") return 5;
    if (arch == "cohere2" || arch == "llama4" || arch == "exaone4" || arch == "olmo2") return 4;
    return 0;
}

}  // namespace

std::optional<std::int64_t> Value::as_int() const {
    if (auto p = std::get_if<std::int64_t>(&scalar)) return *p;
    if (auto p = std::get_if<std::uint64_t>(&scalar)) {
        if (*p > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) return std::nullopt;
        return static_cast<std::int64_t>(*p);
    }
    return std::nullopt;
}

std::optional<std::string> Value::as_string() const {
    if (auto p = std::get_if<std::string>(&scalar)) return *p;
    return std::nullopt;
}

std::optional<std::uint64_t> tensor_bytes(std::uint32_t type, std::uint64_t elements) {
    const TypeInfo* t = find_type(type);
    if (!t) return std::nullopt;
    const std::uint64_t blocks = (elements + t->block - 1) / t->block;
    return blocks * t->size;
}

const char* type_name(std::uint32_t type) {
    const TypeInfo* t = find_type(type);
    return t ? t->name : "unknown";
}

const char* file_type_name(std::int64_t ft) {
    switch (ft) {
        case 0: return "F32";       case 1: return "F16";       case 2: return "Q4_0";
        case 3: return "Q4_1";      case 7: return "Q8_0";      case 8: return "Q5_0";
        case 9: return "Q5_1";      case 10: return "Q2_K";     case 11: return "Q3_K_S";
        case 12: return "Q3_K_M";   case 13: return "Q3_K_L";   case 14: return "Q4_K_S";
        case 15: return "Q4_K_M";   case 16: return "Q5_K_S";   case 17: return "Q5_K_M";
        case 18: return "Q6_K";     case 19: return "IQ2_XXS";  case 20: return "IQ2_XS";
        case 21: return "Q2_K_S";   case 22: return "IQ3_XS";   case 23: return "IQ3_XXS";
        case 24: return "IQ1_S";    case 25: return "IQ4_NL";   case 26: return "IQ3_S";
        case 27: return "IQ3_M";    case 28: return "IQ2_S";    case 29: return "IQ2_M";
        case 30: return "IQ4_XS";   case 31: return "IQ1_M";    case 32: return "BF16";
        case 36: return "TQ1_0";    case 37: return "TQ2_0";    case 38: return "MXFP4_MOE";
        case 39: return "NVFP4";    case 40: return "Q1_0";     case 41: return "Q2_0";
        case 42: return "F8_E4M3";
        default: return "";
    }
}

bool has_magic(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    char m[4] = {};
    in.read(m, 4);
    return in.gcount() == 4 && std::memcmp(m, "GGUF", 4) == 0;
}

std::variant<File, ParseError> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return ParseError{"cannot open file"};
    const auto end = in.tellg();
    if (end < 0) return ParseError{"cannot read file size"};
    in.seekg(0);
    Reader r(&in, static_cast<std::uint64_t>(end));
    return parse(r);
}

std::variant<File, ParseError> read_memory(const std::uint8_t* data, std::size_t size) {
    Reader r(data, size);
    return parse(r);
}

ModelSpec to_model_spec(const File& f, const std::string& path) {
    ModelSpec m;
    m.from_file = true;
    m.id = path;
    m.arch = str(f, "general.architecture");
    const std::string& a = m.arch;
    m.name = str(f, "general.name");
    if (m.name.empty()) {
        auto slash = path.find_last_of("/\\");
        m.name = slash == std::string::npos ? path : path.substr(slash + 1);
    }

    m.n_layers = static_cast<int>(num(f, a + ".block_count").value_or(0));
    m.n_embd = static_cast<int>(num(f, a + ".embedding_length").value_or(0));
    m.n_head = static_cast<int>(std::lround(num(f, a + ".attention.head_count").value_or(0)));
    m.n_head_kv = static_cast<int>(std::lround(num(f, a + ".attention.head_count_kv").value_or(m.n_head)));
    const int head_dim = m.n_head > 0 ? m.n_embd / m.n_head : 0;
    m.head_dim_k = static_cast<int>(num(f, a + ".attention.key_length").value_or(head_dim));
    m.head_dim_v = static_cast<int>(num(f, a + ".attention.value_length").value_or(m.head_dim_k));
    m.ctx_max = static_cast<int>(num(f, a + ".context_length").value_or(0));
    m.n_expert = static_cast<int>(num(f, a + ".expert_count").value_or(0));
    m.n_expert_used = static_cast<int>(num(f, a + ".expert_used_count").value_or(0));

    if (auto it = f.kv.find("tokenizer.ggml.tokens"); it != f.kv.end() && it->second.is_array) {
        m.vocab = static_cast<int>(it->second.array_len);
    } else {
        m.vocab = static_cast<int>(num(f, a + ".vocab_size").value_or(0));
    }
    // The embedding table is what sets the logits size; trust it over metadata.
    for (const auto& t : f.tensors) {
        if (t.name == "token_embd.weight" && t.dims.size() >= 2 && t.dims[1] > 0 && t.dims[1] < (1u << 24)) {
            m.vocab = static_cast<int>(t.dims[1]);
            break;
        }
    }

    // Which layers keep KV cache, and how long.
    int attn_layers = m.n_layers;
    if (auto interval = num(f, a + ".full_attention_interval"); interval && *interval >= 1) {
        // Hybrid models (e.g. Qwen3-Next / Qwen3.5): only every Nth layer has
        // softmax attention; the others are recurrent and keep a small fixed state.
        attn_layers = m.n_layers / static_cast<int>(*interval);
    } else if (auto it = f.kv.find(a + ".attention.head_count_kv");
               it != f.kv.end() && it->second.is_array && !it->second.array_numbers.empty()) {
        attn_layers = static_cast<int>(std::count_if(it->second.array_numbers.begin(),
                                                     it->second.array_numbers.end(),
                                                     [](double d) { return d > 0; }));
    }
    m.swa_window = static_cast<int>(num(f, a + ".attention.sliding_window").value_or(0));
    int swa_layers = 0;
    if (m.swa_window > 0) {
        auto pit = f.kv.find(a + ".attention.sliding_window_pattern");
        if (pit != f.kv.end() && pit->second.is_array && !pit->second.array_numbers.empty()) {
            swa_layers = static_cast<int>(std::count_if(pit->second.array_numbers.begin(),
                                                         pit->second.array_numbers.end(),
                                                         [](double d) { return d != 0; }));
        } else {
            bool dense_first = false;
            int pattern = static_cast<int>(num(f, a + ".attention.sliding_window_pattern").value_or(0));
            if (pattern == 0) pattern = default_swa_pattern(a, dense_first);
            if (pattern > 1) {
                const int full = dense_first ? (attn_layers + pattern - 1) / pattern : attn_layers / pattern;
                swa_layers = attn_layers - full;
            } else if (pattern == 0) {
                // Sliding window declared but no known pattern: llama.cpp
                // treats every layer as SWA only for a few archs (mistral v0.1
                // style). Stay conservative and assume full attention.
                swa_layers = 0;
            }
        }
    }
    swa_layers = std::clamp(swa_layers, 0, attn_layers);
    m.kv_layers_swa = swa_layers;
    m.kv_layers_full = attn_layers - swa_layers;

    // Tensor bytes.
    double total = 0, experts = 0, embd = 0;
    double params = 0, expert_params = 0;
    bool has_output = false;
    for (const auto& t : f.tensors) {
        double elems = 1;
        for (auto d : t.dims) elems *= static_cast<double>(d);
        total += static_cast<double>(t.bytes);
        params += elems;
        if (t.name.find("_exps") != std::string::npos) {
            experts += static_cast<double>(t.bytes);
            expert_params += elems;
        }
        if (t.name == "token_embd.weight") embd = static_cast<double>(t.bytes);
        if (t.name == "output.weight") has_output = true;
    }
    m.file_weight_bytes = total;
    m.file_expert_bytes = experts;
    m.file_embd_bytes = embd;
    m.file_has_output = has_output;
    m.params_total = params;
    if (m.n_expert > 0 && m.n_expert_used > 0 && expert_params > 0) {
        m.params_active = (params - expert_params) +
                          expert_params * static_cast<double>(m.n_expert_used) / m.n_expert;
    } else {
        m.params_active = params;
    }

    if (auto ft = num(f, "general.file_type")) {
        m.quant_label = file_type_name(static_cast<std::int64_t>(*ft));
    }
    if (m.quant_label.empty()) {
        // Pick the type that holds the most bytes.
        std::map<std::uint32_t, double> by_type;
        for (const auto& t : f.tensors) by_type[t.type] += static_cast<double>(t.bytes);
        auto best = std::max_element(by_type.begin(), by_type.end(),
                                     [](auto& x, auto& y) { return x.second < y.second; });
        if (best != by_type.end()) m.quant_label = type_name(best->first);
    }

    if (m.n_expert > 0) m.tags.push_back("moe");
    return m;
}

}  // namespace rigfit::gguf

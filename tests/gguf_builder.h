// Builds small GGUF files in memory for tests.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace testgguf {

enum : std::uint32_t { U32 = 4, I32 = 5, F32 = 6, BOOL = 7, STR = 8, ARR = 9, U64 = 10 };

class Builder {
public:
    void u32(const std::string& k, std::uint32_t v) { key(k, U32); put(v); ++n_kv_; }
    void f32(const std::string& k, float v) { key(k, F32); put(v); ++n_kv_; }
    void str(const std::string& k, const std::string& v) { key(k, STR); s(v); ++n_kv_; }
    void i32_array(const std::string& k, const std::vector<std::int32_t>& v) {
        key(k, ARR);
        put<std::uint32_t>(I32);
        put<std::uint64_t>(v.size());
        for (auto x : v) put(x);
        ++n_kv_;
    }
    void bool_array(const std::string& k, const std::vector<bool>& v) {
        key(k, ARR);
        put<std::uint32_t>(BOOL);
        put<std::uint64_t>(v.size());
        for (bool x : v) put<std::uint8_t>(x ? 1 : 0);
        ++n_kv_;
    }
    void str_array(const std::string& k, std::uint64_t n) {
        key(k, ARR);
        put<std::uint32_t>(STR);
        put<std::uint64_t>(n);
        for (std::uint64_t i = 0; i < n; ++i) s("t" + std::to_string(i));
        ++n_kv_;
    }
    void tensor(const std::string& name, std::vector<std::uint64_t> dims, std::uint32_t type) {
        Tensor t{name, std::move(dims), type};
        tensors_.push_back(t);
    }

    std::vector<std::uint8_t> bytes(std::uint32_t version = 3) const {
        std::vector<std::uint8_t> out;
        auto app = [&](const void* p, std::size_t n) {
            const auto* b = static_cast<const std::uint8_t*>(p);
            out.insert(out.end(), b, b + n);
        };
        app("GGUF", 4);
        app(&version, 4);
        std::uint64_t nt = tensors_.size(), nk = n_kv_;
        app(&nt, 8);
        app(&nk, 8);
        out.insert(out.end(), kv_.begin(), kv_.end());
        std::uint64_t off = 0;
        for (const auto& t : tensors_) {
            std::uint64_t len = t.name.size();
            app(&len, 8);
            app(t.name.data(), t.name.size());
            std::uint32_t nd = static_cast<std::uint32_t>(t.dims.size());
            app(&nd, 4);
            for (auto d : t.dims) app(&d, 8);
            app(&t.type, 4);
            app(&off, 8);
            off += 32;  // data is never read
        }
        return out;
    }

private:
    struct Tensor {
        std::string name;
        std::vector<std::uint64_t> dims;
        std::uint32_t type;
    };
    template <class T> void put(T v) {
        const auto* b = reinterpret_cast<const std::uint8_t*>(&v);
        kv_.insert(kv_.end(), b, b + sizeof(T));
    }
    void s(const std::string& v) {
        put<std::uint64_t>(v.size());
        kv_.insert(kv_.end(), v.begin(), v.end());
    }
    void key(const std::string& k, std::uint32_t type) {
        s(k);
        put(type);
    }
    std::vector<std::uint8_t> kv_;
    std::uint64_t n_kv_ = 0;
    std::vector<Tensor> tensors_;
};

// A llama-shaped model: L layers, E embedding, H heads, KV heads, FF, vocab V,
// weights of ggml type `wt` (12 = Q4_K), embeddings Q6_K (14).
inline Builder llama(int L, int E, int H, int KV, int FF, int V, std::uint32_t wt = 12, bool tied = false) {
    Builder b;
    b.str("general.architecture", "llama");
    b.str("general.name", "Test Llama");
    b.u32("general.file_type", 15);
    b.u32("llama.block_count", L);
    b.u32("llama.context_length", 131072);
    b.u32("llama.embedding_length", E);
    b.u32("llama.feed_forward_length", FF);
    b.u32("llama.attention.head_count", H);
    b.u32("llama.attention.head_count_kv", KV);
    b.u32("llama.vocab_size", V);
    b.str_array("tokenizer.ggml.tokens", 8);
    const std::uint64_t hd = E / H;
    b.tensor("token_embd.weight", {static_cast<std::uint64_t>(E), static_cast<std::uint64_t>(V)}, 14);
    for (int i = 0; i < L; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        b.tensor(p + "attn_norm.weight", {static_cast<std::uint64_t>(E)}, 0);
        b.tensor(p + "attn_q.weight", {static_cast<std::uint64_t>(E), H * hd}, wt);
        b.tensor(p + "attn_k.weight", {static_cast<std::uint64_t>(E), KV * hd}, wt);
        b.tensor(p + "attn_v.weight", {static_cast<std::uint64_t>(E), KV * hd}, wt);
        b.tensor(p + "attn_output.weight", {H * hd, static_cast<std::uint64_t>(E)}, wt);
        b.tensor(p + "ffn_norm.weight", {static_cast<std::uint64_t>(E)}, 0);
        b.tensor(p + "ffn_gate.weight", {static_cast<std::uint64_t>(E), static_cast<std::uint64_t>(FF)}, wt);
        b.tensor(p + "ffn_up.weight", {static_cast<std::uint64_t>(E), static_cast<std::uint64_t>(FF)}, wt);
        b.tensor(p + "ffn_down.weight", {static_cast<std::uint64_t>(FF), static_cast<std::uint64_t>(E)}, wt);
    }
    b.tensor("output_norm.weight", {static_cast<std::uint64_t>(E)}, 0);
    if (!tied) b.tensor("output.weight", {static_cast<std::uint64_t>(E), static_cast<std::uint64_t>(V)}, 14);
    return b;
}

}  // namespace testgguf

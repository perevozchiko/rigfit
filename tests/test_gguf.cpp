#include <doctest/doctest.h>

#include <cstdlib>
#include <variant>

#include "gguf.h"
#include "gguf_builder.h"
#include "scan.h"

using namespace rigfit;

namespace {
gguf::File parse_ok(const std::vector<std::uint8_t>& b) {
    auto r = gguf::read_memory(b.data(), b.size());
    REQUIRE(std::holds_alternative<gguf::File>(r));
    return std::get<gguf::File>(r);
}
}  // namespace

TEST_CASE("tensor sizes match ggml block layouts") {
    CHECK(gguf::tensor_bytes(0, 10).value() == 40);           // F32
    CHECK(gguf::tensor_bytes(1, 10).value() == 20);           // F16
    CHECK(gguf::tensor_bytes(8, 64).value() == 2 * 34);       // Q8_0
    CHECK(gguf::tensor_bytes(12, 512).value() == 2 * 144);    // Q4_K
    CHECK(gguf::tensor_bytes(14, 256).value() == 210);        // Q6_K
    CHECK(gguf::tensor_bytes(39, 32).value() == 17);          // MXFP4
    CHECK(gguf::tensor_bytes(23, 256).value() == 136);        // IQ4_XS
    CHECK_FALSE(gguf::tensor_bytes(4, 32).has_value());       // removed Q4_2
    CHECK_FALSE(gguf::tensor_bytes(9999, 32).has_value());
    CHECK(std::string(gguf::type_name(12)) == "Q4_K");
    CHECK(std::string(gguf::file_type_name(15)) == "Q4_K_M");
}

TEST_CASE("llama-shaped header becomes an exact ModelSpec") {
    // Llama 3.1 8B shape.
    auto f = parse_ok(testgguf::llama(32, 4096, 32, 8, 14336, 128256).bytes());
    CHECK(f.version == 3);
    CHECK(f.tensors.size() == 3 + 32 * 9);
    ModelSpec m = gguf::to_model_spec(f, "/models/x.gguf");
    CHECK(m.from_file);
    CHECK(m.arch == "llama");
    CHECK(m.name == "Test Llama");
    CHECK(m.n_layers == 32);
    CHECK(m.n_head_kv == 8);
    CHECK(m.head_dim_k == 128);
    CHECK(m.kv_layers_full == 32);
    CHECK(m.kv_layers_swa == 0);
    CHECK(m.quant_label == "Q4_K_M");
    CHECK(m.vocab == 128256);
    CHECK(m.file_has_output);
    // 8.03B parameters.
    CHECK(m.params_total == doctest::Approx(8.03e9).epsilon(0.01));
    CHECK(m.file_embd_bytes == doctest::Approx(128256.0 * 4096 / 256 * 210));
    CHECK(m.file_weight_bytes > 4.5e9);
    CHECK(m.file_weight_bytes < 5.2e9);
}

TEST_CASE("tied embeddings and vocab from token list") {
    auto b = testgguf::llama(2, 256, 4, 4, 512, 32000, 12, /*tied=*/true);
    ModelSpec m = gguf::to_model_spec(parse_ok(b.bytes()), "x.gguf");
    CHECK_FALSE(m.file_has_output);
}

TEST_CASE("sliding window pattern from a bool array") {
    testgguf::Builder b;
    b.str("general.architecture", "gemma3");
    b.u32("gemma3.block_count", 6);
    b.u32("gemma3.embedding_length", 256);
    b.u32("gemma3.attention.head_count", 4);
    b.u32("gemma3.attention.head_count_kv", 2);
    b.u32("gemma3.attention.key_length", 64);
    b.u32("gemma3.attention.value_length", 64);
    b.u32("gemma3.attention.sliding_window", 1024);
    b.bool_array("gemma3.attention.sliding_window_pattern", {true, true, true, true, true, false});
    b.tensor("token_embd.weight", {256, 1000}, 1);
    ModelSpec m = gguf::to_model_spec(parse_ok(b.bytes()), "g.gguf");
    CHECK(m.kv_layers_swa == 5);
    CHECK(m.kv_layers_full == 1);
    CHECK(m.swa_window == 1024);
    CHECK(m.head_dim_k == 64);
}

TEST_CASE("gemma3 without a pattern key uses llama.cpp's default of 6") {
    testgguf::Builder b;
    b.str("general.architecture", "gemma3");
    b.u32("gemma3.block_count", 12);
    b.u32("gemma3.embedding_length", 256);
    b.u32("gemma3.attention.head_count", 4);
    b.u32("gemma3.attention.head_count_kv", 2);
    b.u32("gemma3.attention.sliding_window", 512);
    b.tensor("token_embd.weight", {256, 1000}, 1);
    ModelSpec m = gguf::to_model_spec(parse_ok(b.bytes()), "g.gguf");
    CHECK(m.kv_layers_full == 2);
    CHECK(m.kv_layers_swa == 10);
}

TEST_CASE("per-layer KV head counts mark layers without attention") {
    testgguf::Builder b;
    b.str("general.architecture", "hybrid");
    b.u32("hybrid.block_count", 4);
    b.u32("hybrid.embedding_length", 512);
    b.u32("hybrid.attention.head_count", 8);
    b.i32_array("hybrid.attention.head_count_kv", {0, 4, 0, 4});
    b.tensor("token_embd.weight", {512, 100}, 1);
    ModelSpec m = gguf::to_model_spec(parse_ok(b.bytes()), "h.gguf");
    CHECK(m.n_head_kv == 4);
    CHECK(m.kv_layers_full == 2);
}

TEST_CASE("MoE experts are counted separately") {
    testgguf::Builder b;
    b.str("general.architecture", "qwen3moe");
    b.u32("qwen3moe.block_count", 2);
    b.u32("qwen3moe.embedding_length", 256);
    b.u32("qwen3moe.attention.head_count", 4);
    b.u32("qwen3moe.attention.head_count_kv", 2);
    b.u32("qwen3moe.expert_count", 8);
    b.u32("qwen3moe.expert_used_count", 2);
    b.tensor("token_embd.weight", {256, 1000}, 8);
    for (int i = 0; i < 2; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        b.tensor(p + "attn_q.weight", {256, 256}, 8);
        b.tensor(p + "ffn_gate_exps.weight", {256, 512, 8}, 12);
        b.tensor(p + "ffn_up_exps.weight", {256, 512, 8}, 12);
        b.tensor(p + "ffn_down_exps.weight", {512, 256, 8}, 12);
    }
    ModelSpec m = gguf::to_model_spec(parse_ok(b.bytes()), "moe.gguf");
    CHECK(m.n_expert == 8);
    CHECK(m.n_expert_used == 2);
    const double exps_params = 2.0 * 3 * 256 * 512 * 8;
    CHECK(m.file_expert_bytes == doctest::Approx(exps_params / 256 * 144));
    CHECK(m.params_active < m.params_total);
    CHECK(m.params_active == doctest::Approx(m.params_total - exps_params * 6 / 8));
}

TEST_CASE("every truncation of a valid file is rejected, never crashes") {
    auto bytes = testgguf::llama(2, 256, 4, 2, 512, 1000).bytes();
    for (std::size_t n = 0; n < bytes.size(); n += 1) {
        auto r = gguf::read_memory(bytes.data(), n);
        CHECK_MESSAGE(std::holds_alternative<gguf::ParseError>(r), "length " << n);
    }
}

TEST_CASE("corrupted headers are rejected") {
    auto good = testgguf::llama(2, 256, 4, 2, 512, 1000).bytes();
    SUBCASE("bad magic") {
        auto b = good;
        b[0] = 'X';
        CHECK(std::holds_alternative<gguf::ParseError>(gguf::read_memory(b.data(), b.size())));
    }
    SUBCASE("version 1") {
        auto b = testgguf::llama(2, 256, 4, 2, 512, 1000).bytes(1);
        CHECK(std::holds_alternative<gguf::ParseError>(gguf::read_memory(b.data(), b.size())));
    }
    SUBCASE("absurd counts") {
        auto b = good;
        for (int i = 8; i < 24; ++i) b[i] = 0xFF;
        CHECK(std::holds_alternative<gguf::ParseError>(gguf::read_memory(b.data(), b.size())));
    }
    SUBCASE("random byte flips do not crash") {
        std::uint32_t seed = 12345;
        for (int round = 0; round < 2000; ++round) {
            auto b = good;
            for (int k = 0; k < 4; ++k) {
                seed = seed * 1664525u + 1013904223u;
                b[seed % b.size()] = static_cast<std::uint8_t>(seed >> 24);
            }
            auto r = gguf::read_memory(b.data(), b.size());
            if (auto* f = std::get_if<gguf::File>(&r)) (void)gguf::to_model_spec(*f, "fuzz");
        }
        CHECK(true);
    }
}

TEST_CASE("a real GGUF from the environment, if given") {
    const char* path = std::getenv("RIGFIT_TEST_GGUF");
    if (!path) return;
    FoundModel f = load_gguf(path);
    CHECK(f.error.empty());
    CHECK(f.spec.n_layers > 0);
    CHECK(f.spec.file_weight_bytes > 0);
}

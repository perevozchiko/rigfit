#include <doctest/doctest.h>

#include "catalog.h"
#include "planner.h"
#include "runtimes.h"

using namespace rigfit;

namespace {

HardwareInfo machine(double ram_gb, double ram_bw = 60) {
    HardwareInfo hw;
    hw.os = "Linux";
    hw.arch = "x86_64";
    hw.cpu.name = "Test CPU";
    hw.cpu.physical_cores = 8;
    hw.cpu.logical_threads = 16;
    hw.ram_total = static_cast<std::uint64_t>(ram_gb * kGiB);
    hw.ram_available = hw.ram_total;
    hw.ram_bandwidth_gbs = ram_bw;
    return hw;
}

HardwareInfo with_gpu(HardwareInfo hw, const std::string& name, double vram_gb, double bw) {
    GpuInfo g;
    g.name = name;
    g.vendor = "nvidia";
    g.vram_total = static_cast<std::uint64_t>(vram_gb * kGiB);
    g.bandwidth_gbs = bw;
    g.backend = GpuBackend::Cuda;
    hw.gpus.push_back(g);
    return hw;
}

HardwareInfo apple(double mem_gb, double bw) {
    HardwareInfo hw;
    hw.os = "macOS";
    hw.arch = "arm64";
    hw.cpu.physical_cores = 12;
    hw.cpu.performance_cores = 8;
    hw.ram_total = static_cast<std::uint64_t>(mem_gb * kGiB);
    hw.ram_available = hw.ram_total;
    hw.ram_bandwidth_gbs = bw;
    hw.apple_chip = "Apple M4 Pro";
    GpuInfo g;
    g.name = "Apple M4 Pro";
    g.vendor = "apple";
    g.unified = true;
    g.vram_total = static_cast<std::uint64_t>(mem_gb * 0.75 * kGiB);
    g.bandwidth_gbs = bw;
    g.backend = GpuBackend::Metal;
    hw.gpus.push_back(g);
    return hw;
}

ModelSpec model(const std::string& id) {
    auto m = find_model(id);
    REQUIRE_MESSAGE(m.has_value(), id);
    return *m;
}

}  // namespace

TEST_CASE("catalog is consistent") {
    CHECK(catalog().size() >= 20);
    for (const auto& m : catalog()) {
        CAPTURE(m.id);
        CHECK(m.n_layers > 0);
        CHECK(m.params_total > 0);
        CHECK(m.params_active <= m.params_total);
        CHECK(m.kv_layers_full + m.kv_layers_swa > 0);
        CHECK(m.kv_layers_full + m.kv_layers_swa <= m.n_layers);
        CHECK(m.head_dim_k > 0);
        CHECK(m.ctx_max >= 8192);
        CHECK(!m.tags.empty());
        if (m.n_expert > 0) CHECK(m.n_expert_used > 0);
    }
    CHECK(find_model("qwen3:30b-a3b").has_value());  // alias
    CHECK_FALSE(find_model("nope:1b").has_value());
    CHECK(find_quant("q4_k_m") != nullptr);
}

TEST_CASE("KV cache size for Llama 3.1 8B is 128 KiB per token in f16") {
    ModelSpec m = model("llama3.1:8b");
    CHECK(kv_cache_bytes(m, 1, KvType::F16) == doctest::Approx(128.0 * 1024));
    CHECK(kv_cache_bytes(m, 8192, KvType::F16) == doctest::Approx(1.0 * kGiB));
    CHECK(kv_cache_bytes(m, 8192, KvType::Q8_0) == doctest::Approx(1.0 * kGiB * 34 / 64));
}

TEST_CASE("sliding window layers cap the cache for Gemma 3") {
    ModelSpec m = model("gemma3:27b");
    const double small = kv_cache_bytes(m, 2048, KvType::F16);
    const double big = kv_cache_bytes(m, 65536, KvType::F16);
    // Growth from 2K to 64K comes only from the 1-in-6 full layers.
    const double per_tok_full = (big - small) / (65536 - 2048);
    const double per_tok_all = small / 2048;
    CHECK(per_tok_full < per_tok_all * 0.25);
}

TEST_CASE("8B on a 24 GB GPU runs fully on the GPU at high quality") {
    auto hw = with_gpu(machine(32), "NVIDIA GeForce RTX 4090", 24, 1008);
    Plan p = plan_model(model("llama3.1:8b"), hw, PlanOptions{});
    CHECK(p.placement == Placement::FullGpu);
    CHECK(p.quant == "Q8_0");
    CHECK(p.gpu_layers >= p.n_layers);
    CHECK(p.tps_start > 50);
    CHECK(p.tps_start < 200);
    CHECK(p.tps_full <= p.tps_start);
}

TEST_CASE("a 32B dense model on an 8 GB GPU is split by layers") {
    auto hw = with_gpu(machine(64), "NVIDIA GeForce RTX 4060", 8, 272);
    PlanOptions o;
    o.quant = "Q4_K_M";
    o.ctx = 8192;
    Plan p = plan_model(model("qwen3:32b"), hw, o);
    CHECK(p.placement == Placement::Partial);
    CHECK(p.gpu_layers > 0);
    CHECK(p.gpu_layers < p.n_layers);
    CHECK(p.tps_start < 10);
    CHECK(p.gpu_bytes < 8 * kGiB);
}

TEST_CASE("MoE on a 12 GB GPU keeps attention on the GPU and experts in RAM") {
    auto hw = with_gpu(machine(64), "NVIDIA GeForce RTX 3060", 12, 360);
    PlanOptions o;
    o.quant = "Q4_K_M";
    o.ctx = 16384;
    Plan p = plan_model(model("qwen3:30b"), hw, o);
    CHECK(p.placement == Placement::Partial);
    CHECK(p.cpu_moe_layers > 0);
    CHECK(p.cpu_moe_layers < p.n_layers);
    // Only ~3B active parameters per token: still usable speed.
    CHECK(p.tps_start > 15);
    auto rs = recipes(model("qwen3:30b"), p, hw);
    REQUIRE(!rs.empty());
    CHECK(rs[0].runtime == "llama.cpp");
    CHECK(rs[0].lines[0].find("--n-cpu-moe " + std::to_string(p.cpu_moe_layers)) != std::string::npos);
}

TEST_CASE("Apple unified memory: no spill, Metal speed") {
    auto hw = apple(48, 273);
    Plan p = plan_model(model("qwen3:32b"), hw, PlanOptions{});
    CHECK(p.placement == Placement::FullGpu);
    CHECK(p.tps_start > 5);
    Plan big = plan_model(model("llama3.3:70b"), hw, PlanOptions{});
    CHECK(big.placement != Placement::FullGpu);
}

TEST_CASE("CPU only, and models that cannot fit") {
    auto hw = machine(16, 50);
    Plan small = plan_model(model("qwen3:4b"), hw, PlanOptions{});
    CHECK(small.placement == Placement::CpuOnly);
    CHECK(small.tps_start > 5);
    Plan huge = plan_model(model("qwen3:235b"), hw, PlanOptions{});
    CHECK(huge.placement == Placement::NoFit);
    CHECK(huge.mem.total() > 100 * kGB);
}

TEST_CASE("forced options are respected") {
    auto hw = with_gpu(machine(32), "NVIDIA GeForce RTX 4090", 24, 1008);
    PlanOptions o;
    o.quant = "Q5_K_M";
    o.kv = KvType::Q8_0;
    o.ctx = 32768;
    Plan p = plan_model(model("qwen3:14b"), hw, o);
    CHECK(p.quant == "Q5_K_M");
    CHECK(p.kv == KvType::Q8_0);
    CHECK(p.ctx == 32768);
    o.cpu_only = true;
    Plan c = plan_model(model("qwen3:14b"), hw, o);
    CHECK(c.placement == Placement::CpuOnly);
}

TEST_CASE("calibration scales predicted speed") {
    auto hw = with_gpu(machine(32), "NVIDIA GeForce RTX 4090", 24, 1008);
    PlanOptions o;
    o.quant = "Q4_K_M";
    Plan base = plan_model(model("llama3.1:8b"), hw, o);
    o.calib.gpu = 1.2;
    Plan cal = plan_model(model("llama3.1:8b"), hw, o);
    CHECK(cal.tps_start > base.tps_start * 1.1);
}

TEST_CASE("recommend ranks fitting models first and filters by use") {
    auto hw = with_gpu(machine(32), "NVIDIA GeForce RTX 4070", 12, 504);
    auto plans = recommend(catalog(), hw, PlanOptions{}, "code");
    REQUIRE(!plans.empty());
    CHECK(plans.front().placement != Placement::NoFit);
    for (const auto& p : plans) {
        auto m = find_model(p.model_id);
        REQUIRE(m);
        bool code = false;
        for (const auto& t : m->tags) code |= t == "code";
        CHECK_MESSAGE(code, p.model_id);
    }
    bool seen_nofit = false;
    for (const auto& p : plans) {
        if (p.placement == Placement::NoFit) seen_nofit = true;
        else CHECK_FALSE(seen_nofit);
    }
}

TEST_CASE("shell quoting") {
    CHECK(shell_quote("/models/a.gguf", false) == "/models/a.gguf");
    CHECK(shell_quote("/my models/a.gguf", false) == "'/my models/a.gguf'");
    CHECK(shell_quote("it's", false) == "'it'\\''s'");
    CHECK(shell_quote("C:\\My Models\\a.gguf", true) == "\"C:\\My Models\\a.gguf\"");
}

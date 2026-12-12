// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "hw.h"

#if defined(_WIN32)
#  define NOMINMAX
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

namespace rigfit {

std::string backend_name(GpuBackend b) {
    switch (b) {
        case GpuBackend::Cuda: return "CUDA";
        case GpuBackend::Metal: return "Metal";
        case GpuBackend::Rocm: return "ROCm";
        case GpuBackend::Vulkan: return "Vulkan";
        default: return "none";
    }
}

namespace {

std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

struct Bw { const char* key; double gbs; };

// Peak bandwidth from vendor specifications, for GPUs whose driver does not
// report it. Longer (more specific) keys are matched first.
const Bw kGpuTable[] = {
    // NVIDIA GeForce
    {"rtx 5090", 1792}, {"rtx 5080", 960}, {"rtx 5070 ti", 896}, {"rtx 5070", 672},
    {"rtx 5060 ti", 448}, {"rtx 5060", 448},
    {"rtx 4090", 1008}, {"rtx 4080 super", 736}, {"rtx 4080", 717},
    {"rtx 4070 ti super", 672}, {"rtx 4070 ti", 504}, {"rtx 4070 super", 504}, {"rtx 4070", 504},
    {"rtx 4060 ti", 288}, {"rtx 4060", 272},
    {"rtx 3090 ti", 1008}, {"rtx 3090", 936}, {"rtx 3080 ti", 912}, {"rtx 3080", 760},
    {"rtx 3070 ti", 608}, {"rtx 3070", 448}, {"rtx 3060 ti", 448}, {"rtx 3060", 360},
    {"rtx 2080 ti", 616}, {"rtx 2080", 448}, {"rtx 2070", 448}, {"rtx 2060", 336},
    // NVIDIA workstation / data center
    {"rtx 6000 ada", 960}, {"rtx a6000", 768}, {"rtx a5000", 768}, {"rtx a4000", 448},
    {"a100-sxm4-80gb", 2039}, {"a100 80gb", 1935}, {"a100", 1555}, {"h100", 2000},
    {"l40s", 864}, {"l4", 300}, {"tesla t4", 320}, {"tesla v100", 900},
    // AMD Radeon
    {"rx 9070 xt", 640}, {"rx 9070", 640}, {"rx 9060 xt", 320},
    {"rx 7900 xtx", 960}, {"rx 7900 xt", 800}, {"rx 7900 gre", 576}, {"rx 7800 xt", 624},
    {"rx 7700 xt", 432}, {"rx 7600", 288},
    {"rx 6950 xt", 576}, {"rx 6900 xt", 512}, {"rx 6800 xt", 512}, {"rx 6800", 512},
    {"rx 6700 xt", 384}, {"radeon pro w7900", 864}, {"mi300x", 5300}, {"mi250", 3277},
    {"radeon 8060s", 256}, {"radeon 8050s", 256},
    // Intel Arc
    {"arc a770", 560}, {"arc a750", 512}, {"arc b580", 456}, {"arc b570", 380},
};

}  // namespace

double known_gpu_bandwidth(const std::string& gpu_name) {
    const std::string n = lower(gpu_name);
    const Bw* best = nullptr;
    for (const auto& e : kGpuTable) {
        if (n.find(e.key) != std::string::npos) {
            if (!best || std::strlen(e.key) > std::strlen(best->key)) best = &e;
        }
    }
    return best ? best->gbs : 0.0;
}

double apple_chip_bandwidth(const std::string& chip, int gpu_cores) {
    const std::string c = lower(chip);
    auto has = [&](const char* s) { return c.find(s) != std::string::npos; };
    const bool pro = has(" pro"), max = has(" max"), ultra = has(" ultra");
    if (has("m1")) return ultra ? 800 : max ? 400 : pro ? 200 : 68.25;
    if (has("m2")) return ultra ? 800 : max ? 400 : pro ? 200 : 100;
    if (has("m3")) {
        if (ultra) return 819;
        if (max) return gpu_cores > 0 && gpu_cores <= 30 ? 300 : 400;
        return pro ? 150 : 100;
    }
    if (has("m4")) {
        if (max) return gpu_cores > 0 && gpu_cores <= 32 ? 410 : 546;
        return pro ? 273 : 120;
    }
    if (has("m5") && !pro && !max && !ultra) return 153;
    // Newer chips: assume at least the previous generation's numbers.
    if (ultra) return 819;
    if (max) return 546;
    if (pro) return 273;
    return 0;
}

// ---------------------------------------------------------------- NVML ----

namespace {

using nvmlReturn_t = int;
using nvmlDevice_t = void*;
struct NvmlMemory { unsigned long long total, free, used; };

struct Nvml {
    nvmlReturn_t (*init)() = nullptr;
    nvmlReturn_t (*shutdown)() = nullptr;
    nvmlReturn_t (*count)(unsigned int*) = nullptr;
    nvmlReturn_t (*handle)(unsigned int, nvmlDevice_t*) = nullptr;
    nvmlReturn_t (*name)(nvmlDevice_t, char*, unsigned int) = nullptr;
    nvmlReturn_t (*memory)(nvmlDevice_t, NvmlMemory*) = nullptr;
    nvmlReturn_t (*bus_width)(nvmlDevice_t, unsigned int*) = nullptr;
    nvmlReturn_t (*max_clock)(nvmlDevice_t, int, unsigned int*) = nullptr;
};

void* open_lib() {
#if defined(_WIN32)
    HMODULE h = LoadLibraryExA("nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!h) {
        char path[MAX_PATH];
        DWORD n = GetEnvironmentVariableA("ProgramW6432", path, MAX_PATH);
        if (n > 0 && n < MAX_PATH - 64) {
            std::strcat(path, "\\NVIDIA Corporation\\NVSMI\\nvml.dll");
            h = LoadLibraryExA(path, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        }
    }
    return reinterpret_cast<void*>(h);
#elif defined(__APPLE__)
    return nullptr;
#else
    void* h = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h) h = dlopen("libnvidia-ml.so", RTLD_NOW | RTLD_LOCAL);
    return h;
#endif
}

void* sym(void* lib, const char* s) {
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(lib), s));
#else
    return dlsym(lib, s);
#endif
}

template <class F>
bool bind(void* lib, F& fn, const char* s) {
    fn = reinterpret_cast<F>(sym(lib, s));
    return fn != nullptr;
}

}  // namespace

int detect_nvidia_nvml(HardwareInfo& hw) {
    void* lib = open_lib();
    if (!lib) return 0;
    Nvml n;
    if (!bind(lib, n.init, "nvmlInit_v2") || !bind(lib, n.shutdown, "nvmlShutdown") ||
        !bind(lib, n.count, "nvmlDeviceGetCount_v2") ||
        !bind(lib, n.handle, "nvmlDeviceGetHandleByIndex_v2") ||
        !bind(lib, n.name, "nvmlDeviceGetName") || !bind(lib, n.memory, "nvmlDeviceGetMemoryInfo")) {
        return 0;
    }
    bind(lib, n.bus_width, "nvmlDeviceGetMemoryBusWidth");
    bind(lib, n.max_clock, "nvmlDeviceGetMaxClockInfo");
    if (n.init() != 0) return 0;
    unsigned int count = 0;
    int found = 0;
    if (n.count(&count) == 0) {
        for (unsigned int i = 0; i < count && i < 16; ++i) {
            nvmlDevice_t dev = nullptr;
            if (n.handle(i, &dev) != 0) continue;
            GpuInfo g;
            char name[96] = {};
            if (n.name(dev, name, sizeof name) == 0) g.name = name;
            NvmlMemory mem{};
            if (n.memory(dev, &mem) == 0) {
                g.vram_total = mem.total;
                g.vram_free = mem.free;
            }
            g.vendor = "nvidia";
            g.backend = GpuBackend::Cuda;
            // Bandwidth = bus width (bytes) x memory clock x 2 (double data rate).
            // NVML reports the effective clock for GDDR6X/GDDR7 in a way that
            // makes this formula match the spec sheets.
            unsigned int bus = 0, clk = 0;
            if (n.bus_width && n.max_clock && n.bus_width(dev, &bus) == 0 &&
                n.max_clock(dev, 2 /*NVML_CLOCK_MEM*/, &clk) == 0 && bus > 0 && clk > 0) {
                g.bandwidth_gbs = static_cast<double>(bus) / 8.0 * clk * 2.0 / 1000.0;
                g.bandwidth_source = "driver";
            }
            const double table = known_gpu_bandwidth(g.name);
            if (table > 0 && (g.bandwidth_gbs <= 0 || g.bandwidth_gbs > table * 1.5 ||
                              g.bandwidth_gbs < table / 1.5)) {
                g.bandwidth_gbs = table;
                g.bandwidth_source = "table";
            }
            hw.gpus.push_back(g);
            ++found;
        }
    }
    n.shutdown();
    return found;
}

// ------------------------------------------------------ RAM bandwidth ----

double measure_ram_bandwidth_gbs(std::uint64_t ram_available) {
    using clock = std::chrono::steady_clock;
    std::uint64_t bytes = 512ull << 20;
    if (ram_available > 0) bytes = std::clamp<std::uint64_t>(ram_available / 8, 128ull << 20, 1024ull << 20);
    const std::size_t words = static_cast<std::size_t>(bytes / sizeof(std::uint64_t));
    std::unique_ptr<std::uint64_t[]> buf(new (std::nothrow) std::uint64_t[words]);
    if (!buf) return 0;

    unsigned threads = std::max(1u, std::thread::hardware_concurrency());
    threads = std::min(threads, 64u);
    const std::size_t chunk = words / threads;

    auto run = [&](auto&& body) {
        std::vector<std::thread> pool;
        pool.reserve(threads);
        for (unsigned t = 0; t < threads; ++t) {
            pool.emplace_back([&, t] {
                const std::size_t b = t * chunk;
                const std::size_t e = (t + 1 == threads) ? words : b + chunk;
                body(b, e);
            });
        }
        for (auto& th : pool) th.join();
    };

    // Touch every page from the thread that will read it (first-touch NUMA).
    run([&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) buf[i] = i;
    });

    std::atomic<std::uint64_t> sink{0};
    double best = 0;
    for (int pass = 0; pass < 5; ++pass) {
        const auto t0 = clock::now();
        run([&](std::size_t b, std::size_t e) {
            std::uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
            std::size_t i = b;
            for (; i + 4 <= e; i += 4) {
                a0 += buf[i];
                a1 += buf[i + 1];
                a2 += buf[i + 2];
                a3 += buf[i + 3];
            }
            for (; i < e; ++i) a0 += buf[i];
            sink.fetch_add(a0 + a1 + a2 + a3, std::memory_order_relaxed);
        });
        const double s = std::chrono::duration<double>(clock::now() - t0).count();
        if (s > 0) best = std::max(best, static_cast<double>(words * sizeof(std::uint64_t)) / s / 1e9);
    }
    if (sink.load() == 42) best += 0;  // keeps the reads observable
    return best;
}

HardwareInfo detect_hardware() {
    HardwareInfo hw;
#if defined(_WIN32)
    hw.os = "Windows";
#elif defined(__APPLE__)
    hw.os = "macOS";
#else
    hw.os = "Linux";
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
    hw.arch = "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
    hw.arch = "x86_64";
#else
    hw.arch = "other";
#endif
    if (hw.cpu.logical_threads == 0) {
        hw.cpu.logical_threads = static_cast<int>(std::thread::hardware_concurrency());
    }
    detect_platform(hw);
    {  // "AMD EPYC 9V74 80-Core Processor        " -> single spaces, trimmed
        std::string clean;
        for (char c : hw.cpu.name) {
            if (c == ' ' && (clean.empty() || clean.back() == ' ')) continue;
            clean += c;
        }
        while (!clean.empty() && clean.back() == ' ') clean.pop_back();
        hw.cpu.name = clean;
    }
    if (hw.cpu.physical_cores == 0) hw.cpu.physical_cores = std::max(1, hw.cpu.logical_threads / 2);
    return hw;
}

}  // namespace rigfit

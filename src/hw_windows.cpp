// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#if defined(_WIN32)

#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <dxgi1_4.h>
#include <intrin.h>

#include <string>
#include <vector>

#include "hw.h"

#pragma comment(lib, "dxgi.lib")

namespace rigfit {

namespace {

std::string narrow(const wchar_t* w) {
    if (!w) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string s(static_cast<size_t>(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
}

std::string cpu_brand() {
    int regs[4] = {};
    __cpuid(regs, 0x80000000);
    if (static_cast<unsigned>(regs[0]) < 0x80000004) return {};
    char brand[49] = {};
    for (int i = 0; i < 3; ++i) {
        __cpuid(regs, 0x80000002 + i);
        std::memcpy(brand + i * 16, regs, 16);
    }
    std::string s(brand);
    const auto b = s.find_first_not_of(' ');
    return b == std::string::npos ? s : s.substr(b);
}

void read_cpu(HardwareInfo& hw) {
#if defined(_M_X64) || defined(_M_IX86)
    hw.cpu.name = cpu_brand();
    int regs[4] = {};
    __cpuidex(regs, 7, 0);
    if (regs[1] & (1 << 5)) hw.cpu.features.push_back("avx2");
    if (regs[1] & (1 << 16)) hw.cpu.features.push_back("avx512f");
#endif
    if (hw.cpu.name.empty()) {
        HKEY key;
        if (RegOpenKeyExA(HKEY_LOCAL_MACHINE, "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", 0,
                          KEY_READ, &key) == ERROR_SUCCESS) {
            char buf[256];
            DWORD len = sizeof buf;
            if (RegQueryValueExA(key, "ProcessorNameString", nullptr, nullptr,
                                 reinterpret_cast<LPBYTE>(buf), &len) == ERROR_SUCCESS) {
                hw.cpu.name.assign(buf, strnlen(buf, sizeof buf));
            }
            RegCloseKey(key);
        }
    }

    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<char> buf(len);
    if (len && GetLogicalProcessorInformationEx(
                   RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()), &len)) {
        int cores = 0, perf = 0;
        BYTE max_class = 0;
        for (DWORD off = 0; off < len;) {
            auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
            if (info->Relationship == RelationProcessorCore) {
                ++cores;
                max_class = std::max(max_class, info->Processor.EfficiencyClass);
            }
            off += info->Size;
        }
        // Hybrid CPUs (Intel P/E cores): count the highest efficiency class.
        if (max_class > 0) {
            for (DWORD off = 0; off < len;) {
                auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data() + off);
                if (info->Relationship == RelationProcessorCore && info->Processor.EfficiencyClass == max_class) ++perf;
                off += info->Size;
            }
            hw.cpu.performance_cores = perf;
        }
        hw.cpu.physical_cores = cores;
    }
}

void read_dxgi(HardwareInfo& hw, bool have_nvidia) {
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) return;
    IDXGIAdapter1* adapter = nullptr;
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
        DXGI_ADAPTER_DESC1 d{};
        adapter->GetDesc1(&d);
        // Microsoft Basic Render Driver / Remote Display adapters are software.
        const bool software = (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0 || d.VendorId == 0x1414 ||
                              (d.DedicatedVideoMemory < (256ull << 20) && d.SharedSystemMemory == 0);
        if (!software && !(d.VendorId == 0x10DE && have_nvidia)) {
            GpuInfo g;
            g.name = narrow(d.Description);
            g.vram_total = d.DedicatedVideoMemory;
            switch (d.VendorId) {
                case 0x10DE: g.vendor = "nvidia"; g.backend = GpuBackend::Cuda; break;
                case 0x1002: g.vendor = "amd"; g.backend = GpuBackend::Vulkan; break;
                case 0x8086: g.vendor = "intel"; g.backend = GpuBackend::Vulkan; break;
                default: g.vendor = "unknown"; g.backend = GpuBackend::Vulkan; break;
            }
            IDXGIAdapter3* a3 = nullptr;
            if (SUCCEEDED(adapter->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&a3)))) {
                DXGI_QUERY_VIDEO_MEMORY_INFO info{};
                if (SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) {
                    g.vram_free = info.Budget > info.CurrentUsage ? info.Budget - info.CurrentUsage : 0;
                }
                a3->Release();
            }
            if (g.vram_total < (2ull << 30)) g.integrated = true;
            g.bandwidth_gbs = known_gpu_bandwidth(g.name);
            if (g.bandwidth_gbs > 0) g.bandwidth_source = "table";
            hw.gpus.push_back(g);
        }
        adapter->Release();
    }
    factory->Release();
}

}  // namespace

void detect_platform(HardwareInfo& hw) {
    read_cpu(hw);
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) {
        hw.ram_total = ms.ullTotalPhys;
        hw.ram_available = ms.ullAvailPhys;
    }
    const int nv = detect_nvidia_nvml(hw);
    read_dxgi(hw, nv > 0);
}

}  // namespace rigfit

#endif  // _WIN32

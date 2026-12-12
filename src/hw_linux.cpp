// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#if defined(__linux__)

#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <utility>

#include "hw.h"

namespace rigfit {

namespace fs = std::filesystem;

namespace {

std::string read_first_line(const fs::path& p) {
    std::ifstream in(p);
    std::string s;
    std::getline(in, s);
    return s;
}

std::uint64_t read_u64(const fs::path& p) {
    const std::string s = read_first_line(p);
    if (s.empty()) return 0;
    try {
        return std::stoull(s, nullptr, 0);
    } catch (...) {
        return 0;
    }
}

std::string trim(std::string s) {
    const auto b = s.find_first_not_of(" \t");
    const auto e = s.find_last_not_of(" \t\r\n");
    if (b == std::string::npos) return {};
    return s.substr(b, e - b + 1);
}

void read_cpu(HardwareInfo& hw) {
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    std::set<std::pair<std::string, std::string>> cores;  // (physical id, core id)
    std::string phys = "0";
    std::string flags;
    while (std::getline(in, line)) {
        const auto colon = line.find(':');
        if (colon == std::string::npos) continue;
        const std::string key = trim(line.substr(0, colon));
        const std::string val = trim(line.substr(colon + 1));
        if ((key == "model name" || key == "Model" || key == "Hardware") && hw.cpu.name.empty()) {
            hw.cpu.name = val;
        } else if (key == "physical id") {
            phys = val;
        } else if (key == "core id") {
            cores.insert({phys, val});
        } else if ((key == "flags" || key == "Features") && flags.empty()) {
            flags = " " + val + " ";
        }
    }
    if (!cores.empty()) hw.cpu.physical_cores = static_cast<int>(cores.size());
    const char* wanted[] = {"avx", "avx2", "fma", "f16c", "avx512f", "avx512_vnni", "avx512_bf16",
                            "amx_tile", "asimd", "asimddp", "sve", "i8mm"};
    for (const char* w : wanted) {
        if (flags.find(std::string(" ") + w + " ") != std::string::npos) hw.cpu.features.push_back(w);
    }
    if (hw.cpu.name.empty()) hw.cpu.name = "Unknown CPU";
}

void read_mem(HardwareInfo& hw) {
    std::ifstream in("/proc/meminfo");
    std::string key;
    std::uint64_t kb = 0;
    std::string unit;
    while (in >> key >> kb) {
        std::getline(in, unit);
        if (key == "MemTotal:") hw.ram_total = kb * 1024;
        else if (key == "MemAvailable:") hw.ram_available = kb * 1024;
    }
    // Respect a container memory limit (cgroup v2) if it is lower.
    const std::uint64_t limit = read_u64("/sys/fs/cgroup/memory.max");
    if (limit > 0 && limit < hw.ram_total) {
        hw.ram_total = limit;
        const std::uint64_t used = read_u64("/sys/fs/cgroup/memory.current");
        if (used < limit) hw.ram_available = std::min(hw.ram_available, limit - used);
    }
}

std::string pci_name(const std::string& vendor_hex, const std::string& device_hex) {
    // vendor_hex like "0x1002"; pci.ids uses lowercase hex without prefix.
    auto strip = [](std::string s) {
        if (s.rfind("0x", 0) == 0) s = s.substr(2);
        for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return s;
    };
    const std::string v = strip(vendor_hex), d = strip(device_hex);
    for (const char* path : {"/usr/share/hwdata/pci.ids", "/usr/share/misc/pci.ids", "/usr/share/pci.ids"}) {
        std::ifstream in(path);
        if (!in) continue;
        std::string line;
        bool in_vendor = false;
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') continue;
            if (line[0] != '\t') {
                in_vendor = line.rfind(v, 0) == 0;
                continue;
            }
            if (in_vendor && line.size() > 1 && line[1] != '\t' && line.compare(1, d.size(), d) == 0) {
                std::string name = trim(line.substr(1 + d.size()));
                // "Navi 31 [Radeon RX 7900 XT/7900 XTX]" -> keep the bracketed marketing name
                const auto lb = name.find('['), rb = name.rfind(']');
                if (lb != std::string::npos && rb != std::string::npos && rb > lb) {
                    name = name.substr(lb + 1, rb - lb - 1);
                }
                return name;
            }
        }
    }
    return {};
}

void read_drm_gpus(HardwareInfo& hw, bool have_nvidia) {
    std::error_code ec;
    if (!fs::exists("/sys/class/drm", ec)) return;
    std::set<std::string> seen;
    for (const auto& entry : fs::directory_iterator("/sys/class/drm", ec)) {
        const std::string n = entry.path().filename().string();
        if (n.rfind("card", 0) != 0 || n.find('-') != std::string::npos) continue;
        const fs::path dev = entry.path() / "device";
        const std::string vendor = read_first_line(dev / "vendor");
        const std::string device = read_first_line(dev / "device");
        const std::string bus = fs::canonical(dev, ec).string();
        if (ec || !seen.insert(bus).second) continue;
        if (vendor == "0x10de" && have_nvidia) continue;  // already from NVML

        GpuInfo g;
        if (vendor == "0x1002") { g.vendor = "amd"; g.backend = GpuBackend::Rocm; }
        else if (vendor == "0x8086") { g.vendor = "intel"; g.backend = GpuBackend::Vulkan; }
        else if (vendor == "0x10de") { g.vendor = "nvidia"; g.backend = GpuBackend::Cuda; }
        else continue;

        g.name = trim(read_first_line(dev / "product_name"));
        if (g.name.empty()) g.name = pci_name(vendor, device);
        if (g.name.empty()) g.name = g.vendor + " GPU " + device;

        g.vram_total = read_u64(dev / "mem_info_vram_total");
        const std::uint64_t used = read_u64(dev / "mem_info_vram_used");
        if (g.vram_total > used) g.vram_free = g.vram_total - used;
        if (g.vram_total < (2ull << 30)) {
            // Small carve-out: an integrated GPU sharing system RAM.
            g.integrated = true;
        }
        g.bandwidth_gbs = known_gpu_bandwidth(g.name);
        if (g.bandwidth_gbs > 0) g.bandwidth_source = "table";
        hw.gpus.push_back(g);
    }
}

}  // namespace

void detect_platform(HardwareInfo& hw) {
    read_cpu(hw);
    read_mem(hw);
    const int nv = detect_nvidia_nvml(hw);
    read_drm_gpus(hw, nv > 0);
}

}  // namespace rigfit

#endif  // __linux__

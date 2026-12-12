// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#if defined(__APPLE__)

#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <sys/sysctl.h>

#include <string>

#include "hw.h"

namespace rigfit {

namespace {

std::string sysctl_string(const char* name) {
    size_t len = 0;
    if (sysctlbyname(name, nullptr, &len, nullptr, 0) != 0 || len == 0) return {};
    std::string s(len, '\0');
    if (sysctlbyname(name, s.data(), &len, nullptr, 0) != 0) return {};
    while (!s.empty() && s.back() == '\0') s.pop_back();
    return s;
}

template <class T>
T sysctl_num(const char* name, T def = 0) {
    T v{};
    size_t len = sizeof v;
    if (sysctlbyname(name, &v, &len, nullptr, 0) != 0) return def;
    return v;
}

int apple_gpu_core_count() {
    int cores = 0;
    io_iterator_t it = 0;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &it) != KERN_SUCCESS) {
        return 0;
    }
    io_object_t obj;
    while ((obj = IOIteratorNext(it)) != 0) {
        CFTypeRef v = IORegistryEntryCreateCFProperty(obj, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
        if (v) {
            if (CFGetTypeID(v) == CFNumberGetTypeID()) CFNumberGetValue((CFNumberRef)v, kCFNumberIntType, &cores);
            CFRelease(v);
        }
        IOObjectRelease(obj);
        if (cores > 0) break;
    }
    IOObjectRelease(it);
    return cores;
}

std::uint64_t available_memory() {
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&vm), &count) != KERN_SUCCESS) {
        return 0;
    }
    vm_size_t page = 0;
    host_page_size(mach_host_self(), &page);
    const std::uint64_t pages = static_cast<std::uint64_t>(vm.free_count) + vm.inactive_count +
                                vm.purgeable_count + vm.speculative_count;
    return pages * page;
}

}  // namespace

void detect_platform(HardwareInfo& hw) {
    hw.cpu.name = sysctl_string("machdep.cpu.brand_string");
    hw.cpu.physical_cores = sysctl_num<int>("hw.physicalcpu");
    hw.cpu.logical_threads = sysctl_num<int>("hw.logicalcpu");
    hw.cpu.performance_cores = sysctl_num<int>("hw.perflevel0.physicalcpu");
    hw.ram_total = sysctl_num<std::uint64_t>("hw.memsize");
    hw.ram_available = available_memory();
    if (sysctl_num<int>("hw.optional.arm.FEAT_DotProd")) hw.cpu.features.push_back("dotprod");
    if (sysctl_num<int>("hw.optional.arm.FEAT_I8MM")) hw.cpu.features.push_back("i8mm");
    if (sysctl_num<int>("hw.optional.avx2_0")) hw.cpu.features.push_back("avx2");

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev) {
            GpuInfo g;
            g.name = [[dev name] UTF8String];
            g.backend = GpuBackend::Metal;
            g.unified = [dev hasUnifiedMemory];
            g.vendor = g.unified ? "apple" : "unknown";
            // The most memory Metal lets one process keep resident on the GPU.
            g.vram_total = [dev recommendedMaxWorkingSetSize];
            // A user-set limit (sudo sysctl iogpu.wired_limit_mb=...) overrides it.
            const int wired_mb = sysctl_num<int>("iogpu.wired_limit_mb");
            if (g.unified && wired_mb > 0) {
                g.vram_total = static_cast<std::uint64_t>(wired_mb) * 1024 * 1024;
            }
            if (g.unified) {
                hw.apple_chip = hw.cpu.name;  // "Apple M3 Pro"
                hw.apple_gpu_cores = apple_gpu_core_count();
                // Virtual machines report "Apple Paravirtual device"; name the chip instead.
                if (g.name.find("Paravirtual") != std::string::npos && !hw.apple_chip.empty())
                    g.name = hw.apple_chip + " GPU";
                g.bandwidth_gbs = apple_chip_bandwidth(hw.apple_chip, hw.apple_gpu_cores);
                g.bandwidth_source = "table";
            } else {
                g.bandwidth_gbs = known_gpu_bandwidth(g.name);
                if (g.bandwidth_gbs > 0) g.bandwidth_source = "table";
            }
            hw.gpus.push_back(g);
            [dev release];
        }
    }
}

}  // namespace rigfit

#endif  // __APPLE__

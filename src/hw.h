// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#pragma once

#include <string>

#include "types.h"

namespace rigfit {

// Detects CPU, RAM and GPUs. Does not run the bandwidth test.
HardwareInfo detect_hardware();

// Platform parts (one implementation per OS).
void detect_platform(HardwareInfo& hw);

// NVIDIA GPUs through the driver's NVML library, loaded at run time so the
// binary has no CUDA dependency. Appends to hw.gpus; returns count found.
int detect_nvidia_nvml(HardwareInfo& hw);

// Peak memory bandwidth (GB/s) for well-known GPUs and Apple chips;
// 0 if unknown.
double known_gpu_bandwidth(const std::string& gpu_name);
double apple_chip_bandwidth(const std::string& chip, int gpu_cores);

// Measures sustained read bandwidth of system RAM using all threads.
// Takes about half a second.
double measure_ram_bandwidth_gbs(std::uint64_t ram_available);

std::string backend_name(GpuBackend b);

}  // namespace rigfit

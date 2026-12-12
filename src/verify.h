// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#pragma once

#include <optional>
#include <string>

#include "planner.h"
#include "types.h"

namespace rigfit {

struct VerifyResult {
    bool ok = false;
    std::string error;
    std::string bench_path;
    double predicted_tps = 0;
    double measured_tps = 0;      // generation, empty context
    double measured_prompt_tps = 0;
    double ratio = 0;             // measured / predicted
    std::string device;           // "gpu" or "cpu"
    std::string command;          // the llama-bench command that ran
};

// Runs llama-bench on a GGUF file with the plan's settings and compares the
// measured generation speed with rigfit's prediction.
VerifyResult verify_with_llama_bench(const ModelSpec& m, const Plan& p, const std::string& bench_override,
                                     int repetitions);

// Calibration storage (config_dir/calibration.json).
Calibration load_calibration();
bool save_calibration_point(const VerifyResult& r, const HardwareInfo& hw);

}  // namespace rigfit

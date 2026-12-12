// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#pragma once

#include <string>
#include <vector>

#include "planner.h"
#include "types.h"

namespace rigfit {

struct RuntimeRecipe {
    std::string runtime;              // "llama.cpp", "Ollama", "LM Studio", "MLX"
    std::vector<std::string> lines;   // commands or settings, one per line
    std::vector<std::string> notes;
};

// Launch commands / settings for a plan. `model_path` is used for files.
std::vector<RuntimeRecipe> recipes(const ModelSpec& m, const Plan& p, const HardwareInfo& hw);

// Quotes an argument for a POSIX shell or for cmd.exe/PowerShell.
std::string shell_quote(const std::string& s, bool windows);

}  // namespace rigfit

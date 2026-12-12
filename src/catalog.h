// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#pragma once

#include <optional>
#include <string>
#include <vector>

#include "types.h"

namespace rigfit {

struct Quant {
    const char* name;      // llama.cpp name, e.g. "Q4_K_M"
    double bpw;            // effective bits per weight of a typical GGUF file
    int quality;           // 0..100, how close to full precision
    const char* note;      // short human description
    const char* ollama_suffix;  // tag suffix on ollama.com, "" if default tag
};

// Ordered best quality first.
const std::vector<Quant>& quants();
const Quant* find_quant(const std::string& name);

// Built-in catalog plus any models from the user's models.json.
const std::vector<ModelSpec>& catalog();
std::optional<ModelSpec> find_model(const std::string& id);

// Loads extra entries from a JSON file (array of model objects, same field
// names as `rigfit models --json`). Returns number of models loaded.
int load_user_catalog(const std::string& path, std::string* error);

}  // namespace rigfit

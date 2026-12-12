// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#pragma once

#include <string>
#include <vector>

#include "types.h"

namespace rigfit {

struct FoundModel {
    std::string path;     // first file (shard 1 for split models)
    std::string label;    // "ollama: qwen3:8b" or file name
    std::string source;   // "Ollama", "LM Studio", "llama.cpp cache", "Hugging Face cache", "folder"
    ModelSpec spec;
    std::string error;    // non-empty if the file could not be read
};

// Default places where llama.cpp, Ollama, LM Studio and Hugging Face keep models.
std::vector<std::string> default_model_dirs();

// Finds GGUF files (by content, not extension) under `dirs`.
std::vector<FoundModel> scan_models(const std::vector<std::string>& dirs);

// Reads one GGUF file, merging split shards (-00001-of-0000N) if present.
FoundModel load_gguf(const std::string& path);

}  // namespace rigfit

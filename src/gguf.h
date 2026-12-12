// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "types.h"

namespace rigfit::gguf {

// A metadata value. Arrays of numbers are kept; arrays of strings are kept
// only as a count (tokenizer vocabularies are large and not needed).
struct Value {
    std::variant<std::monostate, std::int64_t, std::uint64_t, double, bool, std::string> scalar;
    bool is_array = false;
    std::uint64_t array_len = 0;
    std::vector<double> array_numbers;  // filled for numeric/bool arrays only

    std::optional<std::int64_t> as_int() const;
    std::optional<std::string> as_string() const;
};

struct TensorInfo {
    std::string name;
    std::uint32_t type = 0;
    std::vector<std::uint64_t> dims;
    std::uint64_t bytes = 0;
};

struct File {
    std::uint32_t version = 0;
    std::map<std::string, Value> kv;
    std::vector<TensorInfo> tensors;
    std::uint64_t file_size = 0;
};

struct ParseError {
    std::string message;
};

// Reads only the header (metadata + tensor table), never the weights.
// Safe on untrusted input: every length is checked against the file size.
std::variant<File, ParseError> read_file(const std::string& path);
std::variant<File, ParseError> read_memory(const std::uint8_t* data, std::size_t size);

// True if the first four bytes are "GGUF".
bool has_magic(const std::string& path);

// Bytes for a tensor of `elements` elements of ggml type `type`;
// nullopt for unknown types.
std::optional<std::uint64_t> tensor_bytes(std::uint32_t type, std::uint64_t elements);
const char* type_name(std::uint32_t type);
const char* file_type_name(std::int64_t llama_ftype);

// Turns the parsed header into a planner ModelSpec.
ModelSpec to_model_spec(const File& f, const std::string& path);

}  // namespace rigfit::gguf

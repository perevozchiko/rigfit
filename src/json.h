// SPDX-License-Identifier: LicenseRef-rigfit-commercial
// Minimal JSON value, parser and writer. Enough for rigfit's own files,
// llama-bench output and license server replies; not a general library.
#pragma once

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace rigfit::json {

class Value {
public:
    enum class Kind { Null, Bool, Number, String, Array, Object };

    Value() = default;
    Value(std::nullptr_t) {}
    Value(bool b) : kind_(Kind::Bool), b_(b) {}
    Value(double d) : kind_(Kind::Number), n_(d) {}
    Value(int i) : kind_(Kind::Number), n_(i) {}
    Value(long long i) : kind_(Kind::Number), n_(static_cast<double>(i)) {}
    Value(const char* s) : kind_(Kind::String), s_(s) {}
    Value(std::string s) : kind_(Kind::String), s_(std::move(s)) {}

    static Value array() { Value v; v.kind_ = Kind::Array; return v; }
    static Value object() { Value v; v.kind_ = Kind::Object; return v; }

    Kind kind() const { return kind_; }
    bool is_null() const { return kind_ == Kind::Null; }
    bool is_object() const { return kind_ == Kind::Object; }
    bool is_array() const { return kind_ == Kind::Array; }

    bool as_bool(bool def = false) const { return kind_ == Kind::Bool ? b_ : def; }
    double as_number(double def = 0) const { return kind_ == Kind::Number ? n_ : def; }
    const std::string& as_string() const { static const std::string e; return kind_ == Kind::String ? s_ : e; }

    // Object access. Missing keys give a shared null value.
    const Value& operator[](const std::string& key) const;
    Value& set(const std::string& key, Value v);
    bool has(const std::string& key) const { return kind_ == Kind::Object && obj_.count(key) > 0; }
    const std::map<std::string, Value>& items() const { return obj_; }

    // Array access.
    const std::vector<Value>& elements() const { return arr_; }
    Value& push(Value v) { kind_ = Kind::Array; arr_.push_back(std::move(v)); return arr_.back(); }

    std::string dump(int indent = 2) const;

private:
    void dump_to(std::string& out, int indent, int depth) const;

    Kind kind_ = Kind::Null;
    bool b_ = false;
    double n_ = 0;
    std::string s_;
    std::vector<Value> arr_;
    std::map<std::string, Value> obj_;
    std::vector<std::string> order_;  // keeps object keys in insertion order for output
};

// Returns nullopt on malformed input. `error` receives a short reason.
std::optional<Value> parse(const std::string& text, std::string* error = nullptr);

}  // namespace rigfit::json

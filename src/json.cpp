// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#include "json.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace rigfit::json {

const Value& Value::operator[](const std::string& key) const {
    static const Value null_value;
    if (kind_ != Kind::Object) return null_value;
    auto it = obj_.find(key);
    return it == obj_.end() ? null_value : it->second;
}

Value& Value::set(const std::string& key, Value v) {
    kind_ = Kind::Object;
    auto it = obj_.find(key);
    if (it == obj_.end()) order_.push_back(key);
    return obj_[key] = std::move(v);
}

namespace {

void escape(std::string& out, const std::string& s) {
    out += '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    out += '"';
}

void newline(std::string& out, int indent, int depth) {
    if (indent <= 0) return;
    out += '\n';
    out.append(static_cast<std::size_t>(indent * depth), ' ');
}

}  // namespace

void Value::dump_to(std::string& out, int indent, int depth) const {
    switch (kind_) {
        case Kind::Null: out += "null"; break;
        case Kind::Bool: out += b_ ? "true" : "false"; break;
        case Kind::Number: {
            if (!std::isfinite(n_)) { out += "null"; break; }
            char buf[32];
            if (n_ == std::floor(n_) && std::fabs(n_) < 1e15) {
                std::snprintf(buf, sizeof buf, "%.0f", n_);
            } else {
                std::snprintf(buf, sizeof buf, "%.6g", n_);
            }
            out += buf;
            break;
        }
        case Kind::String: escape(out, s_); break;
        case Kind::Array: {
            out += '[';
            for (std::size_t i = 0; i < arr_.size(); ++i) {
                if (i) out += ',';
                newline(out, indent, depth + 1);
                arr_[i].dump_to(out, indent, depth + 1);
            }
            if (!arr_.empty()) newline(out, indent, depth);
            out += ']';
            break;
        }
        case Kind::Object: {
            out += '{';
            bool first = true;
            for (const auto& k : order_) {
                if (!first) out += ',';
                first = false;
                newline(out, indent, depth + 1);
                escape(out, k);
                out += indent > 0 ? ": " : ":";
                obj_.at(k).dump_to(out, indent, depth + 1);
            }
            if (!order_.empty()) newline(out, indent, depth);
            out += '}';
            break;
        }
    }
}

std::string Value::dump(int indent) const {
    std::string out;
    dump_to(out, indent, 0);
    return out;
}

namespace {

class Parser {
public:
    explicit Parser(const std::string& t) : t_(t) {}

    std::optional<Value> run(std::string* err) {
        auto v = value(0);
        ws();
        if (!v || p_ != t_.size()) {
            if (err) *err = error_.empty() ? "trailing characters" : error_;
            return std::nullopt;
        }
        return v;
    }

private:
    void ws() {
        while (p_ < t_.size() && (t_[p_] == ' ' || t_[p_] == '\n' || t_[p_] == '\r' || t_[p_] == '\t')) ++p_;
    }

    bool fail(const char* what) {
        if (error_.empty()) error_ = std::string(what) + " at offset " + std::to_string(p_);
        return false;
    }

    std::optional<Value> value(int depth) {
        if (depth > 64) { fail("nesting too deep"); return std::nullopt; }
        ws();
        if (p_ >= t_.size()) { fail("unexpected end"); return std::nullopt; }
        char c = t_[p_];
        if (c == '{') return object(depth);
        if (c == '[') return array(depth);
        if (c == '"') {
            std::string s;
            if (!string(s)) return std::nullopt;
            return Value(std::move(s));
        }
        if (t_.compare(p_, 4, "true") == 0) { p_ += 4; return Value(true); }
        if (t_.compare(p_, 5, "false") == 0) { p_ += 5; return Value(false); }
        if (t_.compare(p_, 4, "null") == 0) { p_ += 4; return Value(nullptr); }
        return number();
    }

    std::optional<Value> number() {
        const char* start = t_.c_str() + p_;
        char* end = nullptr;
        double d = std::strtod(start, &end);
        if (end == start) { fail("bad value"); return std::nullopt; }
        p_ += static_cast<std::size_t>(end - start);
        return Value(d);
    }

    static void utf8(std::string& out, unsigned cp) {
        if (cp < 0x80) out += static_cast<char>(cp);
        else if (cp < 0x800) { out += static_cast<char>(0xC0 | (cp >> 6)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
        else if (cp < 0x10000) { out += static_cast<char>(0xE0 | (cp >> 12)); out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
        else { out += static_cast<char>(0xF0 | (cp >> 18)); out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F)); out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
    }

    bool hex4(unsigned& cp) {
        if (p_ + 4 > t_.size()) return fail("bad escape");
        cp = 0;
        for (int i = 0; i < 4; ++i) {
            char h = t_[p_++];
            cp <<= 4;
            if (h >= '0' && h <= '9') cp |= static_cast<unsigned>(h - '0');
            else if (h >= 'a' && h <= 'f') cp |= static_cast<unsigned>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') cp |= static_cast<unsigned>(h - 'A' + 10);
            else return fail("bad escape");
        }
        return true;
    }

    bool string(std::string& out) {
        ++p_;  // opening quote
        while (p_ < t_.size()) {
            char c = t_[p_++];
            if (c == '"') return true;
            if (c != '\\') { out += c; continue; }
            if (p_ >= t_.size()) break;
            char e = t_[p_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    unsigned cp = 0;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp < 0xDC00 && p_ + 6 <= t_.size() && t_[p_] == '\\' && t_[p_ + 1] == 'u') {
                        p_ += 2;
                        unsigned lo = 0;
                        if (!hex4(lo)) return false;
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    utf8(out, cp);
                    break;
                }
                default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }

    std::optional<Value> array(int depth) {
        ++p_;
        Value v = Value::array();
        ws();
        if (p_ < t_.size() && t_[p_] == ']') { ++p_; return v; }
        while (true) {
            auto e = value(depth + 1);
            if (!e) return std::nullopt;
            v.push(std::move(*e));
            ws();
            if (p_ < t_.size() && t_[p_] == ',') { ++p_; continue; }
            if (p_ < t_.size() && t_[p_] == ']') { ++p_; return v; }
            fail("expected , or ]");
            return std::nullopt;
        }
    }

    std::optional<Value> object(int depth) {
        ++p_;
        Value v = Value::object();
        ws();
        if (p_ < t_.size() && t_[p_] == '}') { ++p_; return v; }
        while (true) {
            ws();
            if (p_ >= t_.size() || t_[p_] != '"') { fail("expected key"); return std::nullopt; }
            std::string key;
            if (!string(key)) return std::nullopt;
            ws();
            if (p_ >= t_.size() || t_[p_] != ':') { fail("expected :"); return std::nullopt; }
            ++p_;
            auto e = value(depth + 1);
            if (!e) return std::nullopt;
            v.set(key, std::move(*e));
            ws();
            if (p_ < t_.size() && t_[p_] == ',') { ++p_; continue; }
            if (p_ < t_.size() && t_[p_] == '}') { ++p_; return v; }
            fail("expected , or }");
            return std::nullopt;
        }
    }

    const std::string& t_;
    std::size_t p_ = 0;
    std::string error_;
};

}  // namespace

std::optional<Value> parse(const std::string& text, std::string* error) {
    return Parser(text).run(error);
}

}  // namespace rigfit::json

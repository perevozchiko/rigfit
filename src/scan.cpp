// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#include "scan.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <regex>
#include <set>

#include "gguf.h"
#include "json.h"
#include "sys.h"

namespace rigfit {

namespace fs = std::filesystem;

namespace {

constexpr std::uintmax_t kMinModelBytes = 20ull << 20;  // skip tiny files (vocab-only etc.)
constexpr int kMaxDepth = 8;
constexpr std::size_t kMaxFiles = 400;

std::string ollama_root() {
    if (const char* e = std::getenv("OLLAMA_MODELS"); e && *e) return e;
    return (fs::path(sys::home_dir()) / ".ollama" / "models").string();
}

// blob file name -> "name:tag" from Ollama manifests.
std::map<std::string, std::string> ollama_names() {
    std::map<std::string, std::string> out;
    const fs::path root = fs::path(ollama_root()) / "manifests";
    std::error_code ec;
    if (!fs::exists(root, ec)) return out;
    for (auto it = fs::recursive_directory_iterator(root, fs::directory_options::skip_permission_denied, ec);
         it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (ec) break;
        if (!it->is_regular_file(ec) || it->file_size(ec) > (1u << 20)) continue;
        auto text = sys::read_text(it->path().string());
        if (!text) continue;
        auto doc = json::parse(*text);
        if (!doc) continue;
        for (const auto& layer : (*doc)["layers"].elements()) {
            if (layer["mediaType"].as_string() != "application/vnd.ollama.image.model") continue;
            std::string digest = layer["digest"].as_string();  // "sha256:abcd..."
            const auto colon = digest.find(':');
            if (colon != std::string::npos) digest[colon] = '-';
            // .../manifests/registry.ollama.ai/library/qwen3/8b -> qwen3:8b
            const fs::path rel = fs::relative(it->path(), root, ec);
            std::vector<std::string> parts;
            for (const auto& p : rel) parts.push_back(p.string());
            std::string name;
            if (parts.size() >= 2) {
                const std::string& model = parts[parts.size() - 2];
                const std::string& tag = parts.back();
                const bool library = parts.size() >= 3 && parts[parts.size() - 3] == "library";
                name = (library || parts.size() < 3 ? model : parts[parts.size() - 3] + "/" + model) + ":" + tag;
            }
            if (!name.empty()) out[digest] = name;
        }
    }
    return out;
}

std::string source_for(const std::string& path) {
    if (path.find(".ollama") != std::string::npos || path.find(ollama_root()) == 0) return "Ollama";
    if (path.find("lmstudio") != std::string::npos || path.find("lm-studio") != std::string::npos) return "LM Studio";
    if (path.find("llama.cpp") != std::string::npos) return "llama.cpp cache";
    if (path.find("huggingface") != std::string::npos) return "Hugging Face cache";
    return "folder";
}

}  // namespace

std::vector<std::string> default_model_dirs() {
    const fs::path home = sys::home_dir();
    std::vector<fs::path> dirs = {
        fs::path(ollama_root()) / "blobs",
        home / ".lmstudio" / "models",
        home / ".cache" / "lm-studio" / "models",
        home / ".cache" / "llama.cpp",
        home / ".cache" / "huggingface" / "hub",
        home / "models",
    };
#if defined(__APPLE__)
    dirs.push_back(home / "Library" / "Caches" / "llama.cpp");
#endif
#if defined(_WIN32)
    if (const char* la = std::getenv("LOCALAPPDATA")) dirs.push_back(fs::path(la) / "llama.cpp");
#endif
    if (const char* hf = std::getenv("HF_HOME")) dirs.push_back(fs::path(hf) / "hub");
    if (const char* lc = std::getenv("LLAMA_CACHE")) dirs.push_back(lc);
    std::vector<std::string> out;
    std::error_code ec;
    for (const auto& d : dirs) {
        if (fs::is_directory(d, ec)) out.push_back(d.string());
    }
    return out;
}

FoundModel load_gguf(const std::string& path) {
    FoundModel fm;
    fm.path = path;
    fm.label = fs::path(path).filename().string();
    fm.source = source_for(path);
    auto r = gguf::read_file(path);
    if (auto* err = std::get_if<gguf::ParseError>(&r)) {
        fm.error = err->message;
        return fm;
    }
    gguf::File f = std::get<gguf::File>(std::move(r));

    // Split models: name-00001-of-00003.gguf. Merge the tensor tables.
    static const std::regex split(R"((.*)-(\d{5})-of-(\d{5})\.gguf$)");
    std::smatch m;
    const std::string fname = fs::path(path).filename().string();
    if (std::regex_match(fname, m, split) && m[2] == "00001") {
        const int n = std::stoi(m[3]);
        for (int i = 2; i <= n && i <= 99; ++i) {
            char shard[16];
            std::snprintf(shard, sizeof shard, "%05d", i);
            const fs::path p = fs::path(path).parent_path() / (m[1].str() + "-" + shard + "-of-" + m[3].str() + ".gguf");
            auto rs = gguf::read_file(p.string());
            if (auto* sf = std::get_if<gguf::File>(&rs)) {
                for (auto& t : sf->tensors) f.tensors.push_back(std::move(t));
            } else {
                fm.error = "missing shard " + p.filename().string();
                return fm;
            }
        }
    }
    fm.spec = gguf::to_model_spec(f, path);
    // Ollama blob: find its name:tag in the manifests.
    if (fname.rfind("sha256-", 0) == 0) {
        const auto names = ollama_names();
        if (auto it = names.find(fname); it != names.end()) {
            fm.label = it->second;
            fm.source = "Ollama";
            fm.spec.ollama_tag = it->second;
        }
    }
    return fm;
}

std::vector<FoundModel> scan_models(const std::vector<std::string>& dirs) {
    std::vector<FoundModel> out;
    std::set<std::string> seen;
    static const std::regex later_shard(R"(-(\d{5})-of-\d{5}\.gguf$)");

    for (const auto& dir : dirs) {
        std::error_code ec;
        for (auto it = fs::recursive_directory_iterator(dir, fs::directory_options::skip_permission_denied, ec);
             it != fs::recursive_directory_iterator(); it.increment(ec)) {
            if (ec) break;
            if (it.depth() > kMaxDepth) { it.disable_recursion_pending(); continue; }
            if (out.size() >= kMaxFiles) break;
            if (!it->is_regular_file(ec)) continue;  // follows symlinks (HF cache)
            if (it->file_size(ec) < kMinModelBytes) continue;
            const std::string name = it->path().filename().string();
            std::smatch sm;
            if (std::regex_search(name, sm, later_shard) && sm[1] != "00001") continue;
            if (name.find("mmproj") != std::string::npos) continue;  // vision projectors
            std::error_code ec2;
            const std::string canon = fs::weakly_canonical(it->path(), ec2).string();
            if (!seen.insert(ec2 ? it->path().string() : canon).second) continue;
            if (!gguf::has_magic(it->path().string())) continue;

            FoundModel fm = load_gguf(it->path().string());
            if (fm.error.empty() && (fm.spec.arch == "clip" || fm.spec.n_layers == 0)) continue;  // projector / non-LLM
            out.push_back(std::move(fm));
        }
    }
    return out;
}

}  // namespace rigfit

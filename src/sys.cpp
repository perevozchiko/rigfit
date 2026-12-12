// SPDX-License-Identifier: LicenseRef-rigfit-commercial
#include "sys.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

#if defined(_WIN32)
#  define NOMINMAX
#  define WIN32_LEAN_AND_MEAN
#  include <io.h>
#  include <windows.h>
#else
#  include <fcntl.h>
#  include <spawn.h>
#  include <sys/wait.h>
#  include <unistd.h>
extern char** environ;
#endif

namespace rigfit::sys {

namespace fs = std::filesystem;

#if defined(_WIN32)

namespace {
// Quoting per the MSVC runtime argv rules.
std::string quote_arg(const std::string& a) {
    if (!a.empty() && a.find_first_of(" \t\n\v\"") == std::string::npos) return a;
    std::string out = "\"";
    for (std::size_t i = 0;; ++i) {
        std::size_t slashes = 0;
        while (i < a.size() && a[i] == '\\') { ++i; ++slashes; }
        if (i == a.size()) { out.append(slashes * 2, '\\'); break; }
        if (a[i] == '"') { out.append(slashes * 2 + 1, '\\'); out += '"'; }
        else { out.append(slashes, '\\'); out += a[i]; }
    }
    return out + "\"";
}
}  // namespace

ProcResult run(const std::vector<std::string>& argv, std::size_t max_bytes) {
    ProcResult r;
    if (argv.empty()) return r;
    std::string cmdline;
    for (const auto& a : argv) {
        if (!cmdline.empty()) cmdline += ' ';
        cmdline += quote_arg(a);
    }
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE rd = nullptr, wr = nullptr;
    if (!CreatePipe(&rd, &wr, &sa, 0)) return r;
    SetHandleInformation(rd, HANDLE_FLAG_INHERIT, 0);
    HANDLE nul = CreateFileA("NUL", GENERIC_WRITE, FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0, nullptr);
    STARTUPINFOA si{};
    si.cb = sizeof si;
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = wr;
    si.hStdError = nul;
    si.hStdInput = GetStdHandle(STD_INPUT_HANDLE);
    PROCESS_INFORMATION pi{};
    std::vector<char> buf(cmdline.begin(), cmdline.end());
    buf.push_back('\0');
    const BOOL ok = CreateProcessA(argv[0].c_str(), buf.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                                   nullptr, nullptr, &si, &pi);
    CloseHandle(wr);
    if (nul != INVALID_HANDLE_VALUE) CloseHandle(nul);
    if (!ok) { CloseHandle(rd); return r; }
    r.started = true;
    char chunk[4096];
    DWORD n = 0;
    while (ReadFile(rd, chunk, sizeof chunk, &n, nullptr) && n > 0) {
        if (r.out.size() < max_bytes) r.out.append(chunk, n);
    }
    CloseHandle(rd);
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 0;
    GetExitCodeProcess(pi.hProcess, &code);
    r.exit_code = static_cast<int>(code);
    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);
    return r;
}

bool stdout_is_tty() { return _isatty(_fileno(stdout)) != 0; }

#else

ProcResult run(const std::vector<std::string>& argv, std::size_t max_bytes) {
    ProcResult r;
    if (argv.empty()) return r;
    int fds[2];
    if (pipe(fds) != 0) return r;
    posix_spawn_file_actions_t fa;
    posix_spawn_file_actions_init(&fa);
    posix_spawn_file_actions_adddup2(&fa, fds[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&fa, fds[0]);
    posix_spawn_file_actions_addopen(&fa, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
    std::vector<char*> args;
    for (const auto& a : argv) args.push_back(const_cast<char*>(a.c_str()));
    args.push_back(nullptr);
    pid_t pid = 0;
    const int rc = posix_spawnp(&pid, argv[0].c_str(), &fa, nullptr, args.data(), environ);
    posix_spawn_file_actions_destroy(&fa);
    close(fds[1]);
    if (rc != 0) { close(fds[0]); return r; }
    r.started = true;
    char chunk[4096];
    ssize_t n;
    while ((n = read(fds[0], chunk, sizeof chunk)) > 0) {
        if (r.out.size() < max_bytes) r.out.append(chunk, static_cast<std::size_t>(n));
    }
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    r.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    return r;
}

bool stdout_is_tty() { return isatty(STDOUT_FILENO) != 0; }

#endif

std::optional<std::string> which(const std::string& name) {
    if (name.find('/') != std::string::npos || name.find('\\') != std::string::npos) {
        std::error_code ec;
        if (fs::exists(name, ec)) return name;
        return std::nullopt;
    }
    const char* path = std::getenv("PATH");
    if (!path) return std::nullopt;
#if defined(_WIN32)
    const char sep = ';';
    const std::vector<std::string> exts = {".exe", ""};
#else
    const char sep = ':';
    const std::vector<std::string> exts = {""};
#endif
    std::stringstream ss(path);
    std::string dir;
    while (std::getline(ss, dir, sep)) {
        if (dir.empty()) continue;
        for (const auto& e : exts) {
            fs::path p = fs::path(dir) / (name + e);
            std::error_code ec;
            if (fs::is_regular_file(p, ec)) return p.string();
        }
    }
    return std::nullopt;
}

std::string home_dir() {
#if defined(_WIN32)
    if (const char* h = std::getenv("USERPROFILE")) return h;
#else
    if (const char* h = std::getenv("HOME")) return h;
#endif
    return ".";
}

std::string config_dir() {
    fs::path base;
    if (const char* over = std::getenv("RIGFIT_CONFIG_DIR")) {
        base = over;
    } else {
#if defined(_WIN32)
        const char* appdata = std::getenv("APPDATA");
        base = fs::path(appdata ? appdata : home_dir()) / "rigfit";
#elif defined(__APPLE__)
        base = fs::path(home_dir()) / "Library" / "Application Support" / "rigfit";
#else
        const char* xdg = std::getenv("XDG_CONFIG_HOME");
        base = (xdg && *xdg) ? fs::path(xdg) / "rigfit" : fs::path(home_dir()) / ".config" / "rigfit";
#endif
    }
    std::error_code ec;
    fs::create_directories(base, ec);
    return base.string();
}

std::optional<std::string> read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::nullopt;
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

bool write_text(const std::string& path, const std::string& text) {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        out << text;
        if (!out) return false;
    }
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(path, ec);
        fs::rename(tmp, path, ec);
    }
    return !ec;
}

}  // namespace rigfit::sys

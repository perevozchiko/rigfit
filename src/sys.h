// SPDX-License-Identifier: LicenseRef-rigfit-commercial
// Small OS helpers: running a program, config paths, finding executables.
#pragma once

#include <optional>
#include <string>
#include <vector>

namespace rigfit::sys {

struct ProcResult {
    int exit_code = -1;
    std::string out;  // stdout (stderr is discarded)
    bool started = false;
};

// Runs `argv[0]` with arguments directly (no shell). Stdout is captured up
// to `max_bytes`. Returns started=false if the program could not be run.
ProcResult run(const std::vector<std::string>& argv, std::size_t max_bytes = 8u << 20);

// First match of `name` on PATH (adds .exe on Windows).
std::optional<std::string> which(const std::string& name);

// Per-user config directory for rigfit (created on demand):
// Linux ~/.config/rigfit, macOS ~/Library/Application Support/rigfit,
// Windows %APPDATA%\rigfit.
std::string config_dir();
std::string home_dir();

std::optional<std::string> read_text(const std::string& path);
bool write_text(const std::string& path, const std::string& text);

// stdout is a terminal (for colors / progress).
bool stdout_is_tty();

}  // namespace rigfit::sys

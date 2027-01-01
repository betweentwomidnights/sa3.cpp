// work_dir.h -- latents, conditioning and audio cross the HTTP boundary as files in one folder.
//
// A request names a file, never a path. The server listens on localhost, where any web page the user has
// open can send it a POST; with plain paths that page could write wherever the user can.
#pragma once

#include <algorithm>
#include <filesystem>
#include <string>

namespace sa3 {

// False, with a reason in `error`, when no folder is configured or `name` is not a bare file name.
inline bool work_file(const std::string& dir, const std::string& name, std::filesystem::path& out, std::string& error) {
    if (dir.empty()) {
        error = "work files need the server to be started with --work-dir";
        return false;
    }
    // Windows drops a trailing '.', which would make two names one file.
    bool ok = !name.empty() && name.size() <= 128 && name[0] != '.' && name.back() != '.';
    for (const char c : name)
        ok = ok && ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                    c == '.' || c == '_' || c == '-');
    if (!ok) {
        error = "file names may use only letters, digits, '.', '_' and '-', and may not start or end with '.'";
        return false;
    }
    out = std::filesystem::u8path(dir) / name;
    return true;
}

// Whether two accepted names are one file. Windows and macOS usually ignore case, so this does everywhere.
inline bool same_work_file(const std::string& a, const std::string& b) {
    auto lower = [](char c) { return c >= 'A' && c <= 'Z' ? (char)(c - 'A' + 'a') : c; };
    return a.size() == b.size() &&
           std::equal(a.begin(), a.end(), b.begin(), [&](char x, char y) { return lower(x) == lower(y); });
}

}  // namespace sa3

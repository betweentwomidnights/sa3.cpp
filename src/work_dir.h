// work_dir.h -- latents and audio cross the HTTP boundary as files in one folder.
//
// A request names a file, never a path. The server listens on localhost, where any web page the user has
// open can send it a POST; with plain paths that page could write wherever the user can.
#pragma once

#include <filesystem>
#include <string>

namespace sa3 {

// False, with a reason in `error`, when no folder is configured or `name` is not a bare file name.
inline bool work_file(const std::string& dir, const std::string& name, std::filesystem::path& out, std::string& error) {
    if (dir.empty()) {
        error = "latent files need the server to be started with --work-dir";
        return false;
    }
    bool ok = !name.empty() && name.size() <= 128 && name[0] != '.';
    for (const char c : name)
        ok = ok && ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                    c == '.' || c == '_' || c == '-');
    if (!ok) {
        error = "file names may use only letters, digits, '.', '_' and '-', and may not start with '.'";
        return false;
    }
    out = std::filesystem::u8path(dir) / name;
    return true;
}

}  // namespace sa3

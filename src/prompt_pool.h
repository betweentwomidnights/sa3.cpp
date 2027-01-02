#pragma once

#include "yyjson.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <vector>

namespace sa3 {

// Captions can carry a tempo tag for training, but Studio supplies tempo from its BPM control.
inline std::string strip_prompt_bpm(const std::string& prompt) {
    static const std::regex bpm_tag(
        R"(\b(?:[0-9]+(?:\.[0-9]+)?\s*bpm|bpm\s*[:=]?\s*[0-9]+(?:\.[0-9]+)?)\b)",
        std::regex_constants::icase);
    if (!std::regex_search(prompt, bpm_tag)) return prompt;
    auto trim = [](const std::string& value) {
        size_t first = 0, last = value.size();
        while (first < last && std::isspace(static_cast<unsigned char>(value[first]))) ++first;
        while (last > first && std::isspace(static_cast<unsigned char>(value[last - 1]))) --last;
        return value.substr(first, last - first);
    };

    std::string cleaned;
    size_t start = 0;
    while (start < prompt.size()) {
        const size_t end = prompt.find_first_of(",;", start);
        const std::string part = trim(prompt.substr(start, end == std::string::npos ? end : end - start));
        const std::string without_bpm = trim(std::regex_replace(part, bpm_tag, ""));
        if (!without_bpm.empty()) {
            if (!cleaned.empty()) cleaned += ", ";
            cleaned += without_bpm;
        }
        if (end == std::string::npos) break;
        start = end + 1;
    }
    return cleaned;
}

// Prompts that differ only in case count as one.
inline std::string prompt_key(std::string prompt) {
    for (char& c : prompt) c = (char)std::tolower((unsigned char)c);
    return prompt;
}

// Dice files: bucket ("instrumental", "drums", ...) -> prompts.
using DiceMap = std::map<std::string, std::vector<std::string>>;

inline void add_unique_prompt(std::vector<std::string>& prompts, std::set<std::string>& seen, const std::string& prompt) {
    const std::string cleaned = strip_prompt_bpm(prompt);
    if (cleaned.empty()) return;
    const std::string key = prompt_key(cleaned);
    if (!seen.insert(key).second) return;
    prompts.push_back(cleaned);
}

inline bool load_dice_file(const std::filesystem::path& path, DiceMap& dice, int* version = nullptr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    const std::string text{std::istreambuf_iterator<char>(f), {}};
    yyjson_doc* doc = yyjson_read(text.c_str(), text.size(), 0);
    if (!doc) return false;
    yyjson_val* root = yyjson_doc_get_root(doc);
    if (version) {
        yyjson_val* v = yyjson_obj_get(root, "version");
        if (v && yyjson_is_int(v)) *version = (int)yyjson_get_int(v);
    }
    yyjson_val* dice_obj = yyjson_obj_get(root, "dice");
    if (!dice_obj || !yyjson_is_obj(dice_obj)) { yyjson_doc_free(doc); return false; }

    yyjson_obj_iter iter;
    yyjson_obj_iter_init(dice_obj, &iter);
    yyjson_val* key;
    while ((key = yyjson_obj_iter_next(&iter))) {
        yyjson_val* value = yyjson_obj_iter_get_val(key);
        if (!yyjson_is_str(key) || !yyjson_is_arr(value)) continue;
        const std::string bucket = yyjson_get_str(key);
        std::set<std::string> seen;
        auto& prompts = dice[bucket];
        for (const auto& existing : prompts) seen.insert(prompt_key(existing));

        yyjson_val* item;
        yyjson_arr_iter ai;
        yyjson_arr_iter_init(value, &ai);
        while ((item = yyjson_arr_iter_next(&ai))) {
            if (yyjson_is_str(item)) add_unique_prompt(prompts, seen, yyjson_get_str(item));
        }
    }
    yyjson_doc_free(doc);
    return true;
}

// Adds the prompts of a dice .json (every bucket), or the lines of any other text file.
inline bool load_prompt_file(const std::filesystem::path& path, std::vector<std::string>& prompts) {
    std::set<std::string> seen;
    for (const auto& p : prompts) seen.insert(prompt_key(p));
    if (prompt_key(path.extension().string()) == ".json") {
        DiceMap dice;
        if (!load_dice_file(path, dice)) return false;
        for (const auto& bucket : dice) for (const auto& p : bucket.second) add_unique_prompt(prompts, seen, p);
        return true;
    }
    std::ifstream f(path);
    if (!f) return false;
    for (std::string line; std::getline(f, line); ) {
        while (!line.empty() && std::isspace((unsigned char)line.back())) line.pop_back();
        if (!line.empty() && seen.insert(prompt_key(line)).second) prompts.push_back(line);
    }
    return true;
}

}  // namespace sa3

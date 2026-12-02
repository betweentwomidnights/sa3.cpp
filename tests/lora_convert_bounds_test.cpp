// The LoRA converter runs on any .safetensors a user imports into gary4local (in-process in
// sa3-server), so its header is untrusted. Every malformed length, shape or offset must be refused
// with an error -- before a byte outside the file is read or a ggml assert aborts the host -- and a
// refused file must not leave a GGUF behind.
#include "lora_convert.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

// One header entry, each field as raw JSON so a case can put any value there.
struct Entry { std::string kind, dtype, shape, offsets; };

static const std::string MODULE = "model.to_cond_embed.0.parametrizations.weight.0.";

// A well-formed rank-4 adapter: lora_A [4,32] then lora_B [48,4], F32, back to back.
static std::vector<Entry> good_f32() {
    return {{"lora_A", "\"F32\"", "[4,32]", "[0,512]"},
            {"lora_B", "\"F32\"", "[48,4]", "[512,1280]"}};
}
static std::vector<Entry> good_f16() {
    return {{"lora_A", "\"F16\"", "[4,32]", "[0,256]"},
            {"lora_B", "\"F16\"", "[48,4]", "[256,640]"}};
}

static std::string header(const std::vector<Entry>& entries) {
    std::string h = R"({"__metadata__":{"lora_config":"{\"rank\":4,\"alpha\":4}"})";
    for (const auto& e : entries)
        h += ",\"" + MODULE + e.kind + "\":{\"dtype\":" + e.dtype + ",\"shape\":" + e.shape +
             ",\"data_offsets\":" + e.offsets + "}";
    return h + "}";
}

// 8-byte header length (the real one unless overridden), the header, then `payload` zero bytes.
static void write_file(const fs::path& path, const std::string& h, size_t payload,
                       const uint64_t* hlen_override = nullptr) {
    const uint64_t hlen = hlen_override ? *hlen_override : (uint64_t)h.size();
    std::ofstream f(path, std::ios::binary);
    f.write((const char*)&hlen, 8);
    f.write(h.data(), (std::streamsize)h.size());
    const std::string zeros(payload, '\0');
    f.write(zeros.data(), (std::streamsize)zeros.size());
    check(f.good(), "fixture write failed: " + path.string());
}

int main() {
    const fs::path dir = fs::temp_directory_path() /
        ("sa3-lora-convert-bounds-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    check(fs::create_directory(dir), "fixture directory already exists");
    const fs::path in = dir / "adapter.safetensors", out = dir / "adapter.gguf";

    auto convert = [&](std::string& error) {
        fs::remove(out);
        return sa3::convert_lora_safetensors(in.string(), "", out.string(), error);
    };
    int rejected = 0;
    // `label` names the case in a failure; `expect` must appear in the converter's error.
    auto reject = [&](const char* label, const std::string& expect) {
        std::string error;
        const bool ok = convert(error);
        check(!ok, std::string(label) + ": malformed file was converted");
        check(error.find(expect) != std::string::npos,
              std::string(label) + ": error \"" + error + "\" does not mention \"" + expect + "\"");
        check(!fs::exists(out), std::string(label) + ": rejected file still wrote a GGUF");
        ++rejected;
    };
    auto with = [](std::vector<Entry> entries, size_t i, Entry e) { entries[i] = std::move(e); return entries; };

    try {
        // The well-formed fixtures must still convert, or the cases below prove nothing.
        std::string error;
        write_file(in, header(good_f32()), 1280);
        check(convert(error) && fs::exists(out), "well-formed F32 adapter failed: " + error);
        write_file(in, header(good_f16()), 640);
        check(convert(error) && fs::exists(out), "well-formed F16 adapter failed: " + error);

        struct Case { const char* label; std::vector<Entry> entries; size_t payload; std::string expect; };
        const std::vector<Case> cases = {
            // [begin, end) outside the data section
            {"end past EOF", good_f32(), 1000, "past the"},
            {"end near 2^64", with(good_f32(), 1, {"lora_B", "\"F32\"", "[48,4]", "[512,18446744073709551615]"}),
             1280, "past the"},
            {"begin past end", with(good_f32(), 1, {"lora_B", "\"F32\"", "[48,4]", "[1280,512]"}),
             1280, "begin is after end"},
            {"begin past EOF, zero span", with(good_f32(), 1, {"lora_B", "\"F32\"", "[48,4]", "[4096,4096]"}),
             1280, "past the"},
            // span size disagrees with numel * dtype size
            {"span too short", with(good_f32(), 0, {"lora_A", "\"F32\"", "[4,32]", "[0,500]"}),
             1280, "shape and dtype need 512"},
            {"span too long", with(good_f32(), 0, {"lora_A", "\"F32\"", "[4,32]", "[0,1280]"}),
             1280, "shape and dtype need 512"},
            {"F16 with an F32-sized span", with(good_f32(), 0, {"lora_A", "\"F16\"", "[4,32]", "[0,512]"}),
             1280, "shape and dtype need 256"},
            // shape dims
            {"zero dim", with(good_f32(), 0, {"lora_A", "\"F32\"", "[0,32]", "[0,0]"}),
             1280, "positive integers"},
            {"negative dim", with(good_f32(), 0, {"lora_A", "\"F32\"", "[-4,32]", "[0,512]"}),
             1280, "positive integers"},
            {"fractional dim", with(good_f32(), 0, {"lora_A", "\"F32\"", "[4.0,32]", "[0,512]"}),
             1280, "positive integers"},
            {"string dim", with(good_f32(), 0, {"lora_A", "\"F32\"", "[\"4\",32]", "[0,512]"}),
             1280, "positive integers"},
            {"numel overflows", with(good_f32(), 0, {"lora_A", "\"F32\"", "[4294967296,4294967296]", "[0,512]"}),
             1280, "overflows"},
            {"byte size overflows", with(good_f32(), 0, {"lora_A", "\"F32\"", "[4611686018427387905]", "[0,512]"}),
             1280, "overflows"},
            {"five dims", with(good_f32(), 0, {"lora_A", "\"F32\"", "[1,1,1,4,32]", "[0,512]"}),
             1280, "1 to 4 dims"},
            {"scalar shape", with(good_f32(), 0, {"lora_A", "\"F32\"", "[]", "[0,4]"}),
             1280, "1 to 4 dims"},
            {"shape not an array", with(good_f32(), 0, {"lora_A", "\"F32\"", "null", "[0,512]"}),
             1280, "1 to 4 dims"},
            // data_offsets form
            {"one offset", with(good_f32(), 0, {"lora_A", "\"F32\"", "[4,32]", "[0]"}),
             1280, "two unsigned integers"},
            {"three offsets", with(good_f32(), 0, {"lora_A", "\"F32\"", "[4,32]", "[0,512,1024]"}),
             1280, "two unsigned integers"},
            {"negative offset", with(good_f32(), 0, {"lora_A", "\"F32\"", "[4,32]", "[-512,0]"}),
             1280, "two unsigned integers"},
            {"string offsets", with(good_f32(), 0, {"lora_A", "\"F32\"", "[4,32]", "[\"0\",\"512\"]"}),
             1280, "two unsigned integers"},
            {"offsets missing", with(good_f32(), 0, {"lora_A", "\"F32\"", "[4,32]", "null"}),
             1280, "two unsigned integers"},
            // dtype
            {"dtype not a string", with(good_f32(), 0, {"lora_A", "7", "[4,32]", "[0,512]"}),
             1280, "expected F32/F16"},
            // whole-file consistency
            {"overlapping spans", with(good_f32(), 1, {"lora_B", "\"F32\"", "[48,4]", "[0,768]"}),
             1280, "overlapping tensor data"},
        };
        for (const auto& c : cases) {
            write_file(in, header(c.entries), c.payload);
            reject(c.label, c.expect);
        }

        auto duplicated = good_f32();
        duplicated.push_back({"lora_A", "\"F32\"", "[4,32]", "[1280,1792]"});
        write_file(in, header(duplicated), 1792);
        reject("duplicate key", "duplicate tensor");

        write_file(in, "[]", 0);
        reject("header not an object", "not a JSON object");

        // Header lengths: 8 + hlen wraps to 4 here, which the old check let through.
        const std::string h = header(good_f32());
        const uint64_t wraps = UINT64_MAX - 3;
        write_file(in, h, 1280, &wraps);
        reject("header length wraps", "bad safetensors header length");
        const uint64_t past = h.size() + 1281;
        write_file(in, h, 1280, &past);
        reject("header length past EOF", "bad safetensors header length");

        fs::remove_all(dir);
        std::printf("lora_convert_bounds_test: ok (2 well-formed, %d malformed rejected)\n", rejected);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s (fixtures retained at %s)\n", e.what(), dir.string().c_str());
        return 1;
    }
}

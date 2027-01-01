// npy.h -- the small part of the NumPy .npy format that latents and float audio need.
//
// A latent is held time-major ([T][C]) by the pipeline and stored as shape (C, T), which is what
// stable_audio_3 and every tool around it use. Those are the same bytes with fortran_order set, so
// writing needs no transpose. Reading accepts either order, float32 or float16.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace sa3 {
namespace npy {

struct Array {
    std::vector<float> data;            // in file order
    std::vector<uint64_t> shape;
    bool fortran_order = false;
};

inline float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0x1f)      bits = sign | 0x7f800000u | (mant << 13);
    else if (exp != 0)    bits = sign | ((exp + 112u) << 23) | (mant << 13);
    else if (mant == 0)   bits = sign;
    else {                              // subnormal half: normalise it
        uint32_t e = 113;
        while (!(mant & 0x400u)) { mant <<= 1; --e; }
        bits = sign | (e << 23) | ((mant & 0x3ffu) << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

// Value of `key` in the header dict, from just after the colon.
inline std::string header_value(const std::string& h, const std::string& key) {
    const size_t k = h.find("'" + key + "'");
    if (k == std::string::npos) throw std::runtime_error("npy: header has no " + key);
    size_t p = h.find(':', k);
    if (p == std::string::npos) throw std::runtime_error("npy: bad header");
    ++p;
    while (p < h.size() && h[p] == ' ') ++p;
    return h.substr(p);
}

inline Array read(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("npy: cannot open " + path.u8string());
    std::error_code ec;
    const uint64_t file_size = (uint64_t)std::filesystem::file_size(path, ec);
    if (ec) throw std::runtime_error("npy: cannot stat " + path.u8string());

    unsigned char magic[8] = {0};
    if (!f.read((char*)magic, 8) || std::memcmp(magic, "\x93NUMPY", 6) != 0)
        throw std::runtime_error("npy: not a .npy file");
    const int len_bytes = magic[6] == 1 ? 2 : 4;
    unsigned char len_le[4] = {0, 0, 0, 0};
    if (!f.read((char*)len_le, len_bytes)) throw std::runtime_error("npy: truncated header");
    const uint64_t hlen = (uint64_t)len_le[0] | ((uint64_t)len_le[1] << 8) |
                          ((uint64_t)len_le[2] << 16) | ((uint64_t)len_le[3] << 24);
    if (hlen > 65536 || 8 + (uint64_t)len_bytes + hlen > file_size) throw std::runtime_error("npy: truncated header");
    std::string h((size_t)hlen, '\0');
    if (!f.read(&h[0], (std::streamsize)hlen)) throw std::runtime_error("npy: truncated header");

    const std::string descr = header_value(h, "descr");
    size_t item = 0;
    if (descr.compare(0, 5, "'<f4'") == 0) item = 4;
    else if (descr.compare(0, 5, "'<f2'") == 0) item = 2;
    else throw std::runtime_error("npy: only little-endian float32 or float16 are accepted");

    Array a;
    a.fortran_order = header_value(h, "fortran_order").compare(0, 4, "True") == 0;

    const std::string s = header_value(h, "shape");
    if (s.empty() || s[0] != '(') throw std::runtime_error("npy: bad shape");
    const size_t end = s.find(')');
    if (end == std::string::npos) throw std::runtime_error("npy: bad shape");
    const uint64_t payload = file_size - 8 - (uint64_t)len_bytes - hlen;
    uint64_t count = 1;
    for (size_t p = 1; p < end;) {
        if (s[p] < '0' || s[p] > '9') { ++p; continue; }
        char* stop = nullptr;
        const uint64_t d = std::strtoull(s.c_str() + p, &stop, 10);
        p = (size_t)(stop - s.c_str());
        // the data must fit in the file, so no header can ask for a giant allocation
        if (d != 0 && count > payload / d) throw std::runtime_error("npy: shape is larger than the file");
        count *= d;
        a.shape.push_back(d);
    }
    if (count > payload / item) throw std::runtime_error("npy: truncated data");

    a.data.resize((size_t)count);
    if (item == 4) {
        if (!f.read((char*)a.data.data(), (std::streamsize)(count * 4))) throw std::runtime_error("npy: truncated data");
    } else {
        std::vector<uint16_t> half((size_t)count);
        if (!f.read((char*)half.data(), (std::streamsize)(count * 2))) throw std::runtime_error("npy: truncated data");
        for (size_t i = 0; i < half.size(); ++i) a.data[i] = half_to_float(half[i]);
    }
    return a;
}

// Writes float32 to <path>.part and renames it into place. A non-finite value is refused before anything
// is written: a runaway render must fail, not leave a file that looks like a result.
inline void write(const std::filesystem::path& path, const float* data, uint64_t rows, uint64_t cols, bool fortran_order) {
    const uint64_t count = rows * cols;
    for (uint64_t i = 0; i < count; ++i)
        if (!std::isfinite(data[i])) throw std::runtime_error("npy: non-finite value, nothing written");

    std::string h = std::string("{'descr': '<f4', 'fortran_order': ") + (fortran_order ? "True" : "False") +
                    ", 'shape': (" + std::to_string(rows) + ", " + std::to_string(cols) + "), }";
    while ((10 + h.size() + 1) % 64) h += ' ';
    h += '\n';

    std::filesystem::path part = path;
    part += ".part";
    {
        std::ofstream f(part, std::ios::binary | std::ios::trunc);
        if (!f) throw std::runtime_error("npy: cannot create " + part.u8string());
        const unsigned char pre[10] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0,
                                       (unsigned char)(h.size() & 0xff), (unsigned char)(h.size() >> 8)};
        f.write((const char*)pre, 10);
        f.write(h.data(), (std::streamsize)h.size());
        f.write((const char*)data, (std::streamsize)(count * 4));
        f.flush();
        if (!f) {
            f.close();
            std::error_code ignored;
            std::filesystem::remove(part, ignored);
            throw std::runtime_error("npy: write failed for " + path.u8string());
        }
    }
    std::filesystem::rename(part, path);
}

// time_major is [T][C]; the file is shape (C, T).
inline void write_latent(const std::filesystem::path& path, const float* time_major, int T, int C) {
    if (T <= 0 || C <= 0) throw std::runtime_error("npy: empty latent");
    write(path, time_major, (uint64_t)C, (uint64_t)T, /*fortran_order=*/true);
}

// Accepts a (C, T) file and returns it time-major.
inline std::vector<float> read_latent(const std::filesystem::path& path, int C, int& T) {
    Array a = read(path);
    if (a.shape.size() != 2 || a.shape[0] != (uint64_t)C || a.shape[1] == 0 || a.shape[1] > (1u << 20))
        throw std::runtime_error("npy: a latent must have shape (" + std::to_string(C) + ", frames)");
    T = (int)a.shape[1];
    for (float v : a.data)
        if (!std::isfinite(v)) throw std::runtime_error("npy: latent has a non-finite value");
    if (a.fortran_order) return std::move(a.data);      // already time-major
    std::vector<float> out(a.data.size());
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < C; ++c) out[(size_t)t * C + c] = a.data[(size_t)c * T + t];
    return out;
}

// Text conditioning, shape (tokens, dim), returned as [tokens][dim].
inline std::vector<float> read_cond(const std::filesystem::path& path, int tokens, int dim) {
    Array a = read(path);
    if (a.shape.size() != 2 || a.shape[0] != (uint64_t)tokens || a.shape[1] != (uint64_t)dim)
        throw std::runtime_error("npy: conditioning must have shape (" + std::to_string(tokens) + ", " + std::to_string(dim) + ")");
    for (float v : a.data)
        if (!std::isfinite(v)) throw std::runtime_error("npy: conditioning has a non-finite value");
    if (!a.fortran_order) return std::move(a.data);
    std::vector<float> out(a.data.size());
    for (int t = 0; t < tokens; ++t)
        for (int d = 0; d < dim; ++d) out[(size_t)t * dim + d] = a.data[(size_t)d * tokens + t];
    return out;
}

inline void write_cond(const std::filesystem::path& path, const float* cond, int tokens, int dim) {
    if (tokens <= 0 || dim <= 0) throw std::runtime_error("npy: empty conditioning");
    write(path, cond, (uint64_t)tokens, (uint64_t)dim, /*fortran_order=*/false);
}

// planar is [ch][n], stored as shape (ch, n).
inline void write_planar(const std::filesystem::path& path, const float* planar, int ch, int n) {
    if (ch <= 0 || n <= 0) throw std::runtime_error("npy: empty audio");
    write(path, planar, (uint64_t)ch, (uint64_t)n, /*fortran_order=*/false);
}

inline std::vector<float> read_planar(const std::filesystem::path& path, int& ch, int& n) {
    Array a = read(path);
    if (a.shape.size() != 2 || a.shape[0] == 0 || a.shape[0] > 8 || a.shape[1] == 0 || a.shape[1] > (1u << 28))
        throw std::runtime_error("npy: audio must have shape (channels, samples)");
    ch = (int)a.shape[0];
    n = (int)a.shape[1];
    for (float v : a.data)
        if (!std::isfinite(v)) throw std::runtime_error("npy: audio has a non-finite value");
    if (!a.fortran_order) return std::move(a.data);
    std::vector<float> out(a.data.size());
    for (int s = 0; s < n; ++s)
        for (int c = 0; c < ch; ++c) out[(size_t)c * n + s] = a.data[(size_t)s * ch + c];
    return out;
}

}  // namespace npy
}  // namespace sa3

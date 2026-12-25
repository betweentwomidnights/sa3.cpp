// control_signal.h -- modular, rate-agnostic [-1, 1] control signal contract for sa3.cpp.
//
// Shared by decoupled cross-attention control adapters (src/control_adapter.h) and
// LatCH steering heads (src/latch.h / src/latch_guidance.h).
//
// Design goal: callers (DAW plugins, VSTs, web UIs, gary4local) never hardcode model-specific
// frame rates (e.g. 10.766 Hz) or training-domain units (e.g. dB, onsets/s). Instead they pass
// normalized values in [-1.0, +1.0] at ANY sample count N spanning [0.0, 1.0] of the clip
// duration (N=1 is a constant/scalar). Each GGUF carries its own mapping metadata to convert
// [-1, 1] -> raw domain -> standardized model input, and curves are resampled to latent frames T.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace sa3::control {

struct ControlNorm {
    float norm_min = -1.0f;     // raw value corresponding to normalized u = -1.0
    float norm_max =  1.0f;     // raw value corresponding to normalized u = +1.0
    float raw_mean =  0.0f;     // training standardization mean
    float raw_std  =  1.0f;     // training standardization std (> 0)
    bool  standardized = false; // if true, model expects (raw - raw_mean) / raw_std
    bool  clamp_norm = true;    // clamp incoming u to [-1, 1] before mapping
};

// Map normalized u in [-1, 1] -> raw domain value using GGUF metadata.
inline float norm_to_raw(float u, const ControlNorm& n) {
    if (n.clamp_norm) u = std::clamp(u, -1.0f, 1.0f);
    const float t = 0.5f * (u + 1.0f);  // [0, 1]
    return n.norm_min + t * (n.norm_max - n.norm_min);
}

// Map normalized u in [-1, 1] -> model input value (standardized if GGUF says so).
inline float norm_to_model(float u, const ControlNorm& n) {
    const float raw = norm_to_raw(u, n);
    if (!n.standardized) return raw;
    const float sd = (n.raw_std > 1e-8f) ? n.raw_std : 1.0f;
    return (raw - n.raw_mean) / sd;
}

// Reverse helper for UI / diagnostics: raw domain value -> normalized u in [-1, 1].
inline float raw_to_norm(float raw, const ControlNorm& n) {
    const float span = n.norm_max - n.norm_min;
    if (std::fabs(span) < 1e-8f) return 0.0f;
    return std::clamp(2.0f * (raw - n.norm_min) / span - 1.0f, -1.0f, 1.0f);
}

// Resample a 1D curve of arbitrary length `n_pts` spanning [0, 1] onto `out_T` latent frames
// via linear interpolation. `n_pts == 1` broadcasts a constant across all T frames.
inline void resample_1d_to_T(const float* src, size_t n_pts, int out_T, std::vector<float>& dst) {
    if (out_T <= 0) { dst.clear(); return; }
    dst.resize((size_t)out_T);
    if (!src || n_pts == 0) {
        std::fill(dst.begin(), dst.end(), 0.0f);
        return;
    }
    if (n_pts == 1 || out_T == 1) {
        std::fill(dst.begin(), dst.end(), src[0]);
        return;
    }
    const double scale = (double)(n_pts - 1) / (double)(out_T - 1);
    for (int t = 0; t < out_T; t++) {
        const double pos = (double)t * scale;
        const size_t i0 = (size_t)std::floor(pos);
        const size_t i1 = std::min(i0 + 1, n_pts - 1);
        const float frac = (float)(pos - (double)i0);
        dst[(size_t)t] = src[i0] * (1.0f - frac) + src[i1] * frac;
    }
}

// Resample a multichannel curve laid out as [C, n_pts] (row-major: channel c at offset c*n_pts)
// onto [C, out_T] (also row-major: channel c at offset c*out_T).
inline void resample_mc_to_T(const float* src, int C, size_t n_pts, int out_T,
                             std::vector<float>& dst) {
    if (C <= 0 || out_T <= 0) { dst.clear(); return; }
    dst.resize((size_t)C * (size_t)out_T);
    std::vector<float> tmp;
    for (int c = 0; c < C; c++) {
        resample_1d_to_T(src ? src + (size_t)c * n_pts : nullptr, n_pts, out_T, tmp);
        std::copy(tmp.begin(), tmp.end(), dst.begin() + (size_t)c * (size_t)out_T);
    }
}

// Sigma-window gain envelope (matches eval/film_schedule.py).
// sigma runs from 1.0 (pure noise) down to 0.0 (clean). Returns gain multiplier in [0, 1].
inline float sigma_window_gain(float sigma, float sigma_min = 0.0f, float sigma_max = 1.0f,
                               float fade = 0.0f) {
    if (sigma < sigma_min || sigma > sigma_max) return 0.0f;
    if (fade <= 0.0f) return 1.0f;
    float m = 1.0f;
    if (sigma_min > 0.0f && sigma < sigma_min + fade)
        m = std::min(m, (sigma - sigma_min) / fade);
    if (sigma_max < 1.0f && sigma > sigma_max - fade)
        m = std::min(m, (sigma_max - sigma) / fade);
    return std::clamp(m, 0.0f, 1.0f);
}

// A single rate-agnostic control request passed by CLI / HTTP / C ABI.
struct ControlInput {
    std::string path;               // GGUF path (or resolved name)
    float gain = 1.0f;              // branch/guidance strength multiplier
    float sigma_min = 0.0f;         // active sigma lower bound [0, 1]
    float sigma_max = 1.0f;         // active sigma upper bound [0, 1]
    float fade = 0.0f;              // linear fade width at sigma edges
    bool raw_units = false;         // false (default): values are normalized [-1, 1]
    int channels = 1;               // 1 for scalar/1D curve, C for multichannel [C, N]
    std::vector<float> values;      // length = channels * N (N=1 -> constant/scalar)
};

} // namespace sa3::control

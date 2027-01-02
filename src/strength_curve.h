// strength_curve.h -- how much of a source each latent frame keeps: 0 keeps it, 1 regenerates it, and in between
// the frame follows the source, noised to the current sigma, for the first part of the schedule.
// The strength scale and the mask are those of github.com/aiXander/AI_Audio (segments.py, rule "dd-v2").
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace sa3 {

using StrengthCurve = std::vector<std::pair<float, float>>;      // (seconds, strength)

// The sigma down to which a frame follows its source. The model's schedule is even in log-SNR from -6.2 to 2, and
// strengths below 1 are spread over its last 5/8: measured there, more freedom than that equals a full regenerate.
inline float strength_release_sigma(float strength) {
    if (strength <= 0.0f) return 0.0f;
    if (strength >= 1.0f) return 1.0f;
    return 1.0f / (1.0f + std::exp(2.0f - 0.625f * 8.2f * strength));
}

// How far the input of sampling step `step` is held to the source, 0 to 1. Fractional on the one step in which the
// schedule crosses the release sigma. Kept and regenerated frames are not held.
inline float strength_hold(float strength, const std::vector<float>& sigmas, int step) {
    const float release = strength_release_sigma(strength);
    if (strength <= 0.0f || strength >= 1.0f || release >= sigmas.front()) return 0.0f;
    size_t i = 1;
    while (i + 1 < sigmas.size() && sigmas[i] > release) ++i;
    const float steps = (float)(i - 1) + (sigmas[i - 1] - release) / (sigmas[i - 1] - sigmas[i]);
    return std::clamp(steps - (float)step, 0.0f, 1.0f);
}

// Where the last stretch with a strength above 0 ends, in seconds. Past the end of the source, this is a continuation.
inline float strength_curve_end(const StrengthCurve& sorted) {
    float end = 0.0f, before = 0.0f;
    for (const auto& [t, strength] : sorted) {
        if (strength > 0.0f || before > 0.0f) end = t;
        before = strength;
    }
    return end;
}

inline constexpr float kKeptFadeSeconds = 0.15f;

// Puts the source back over the kept frames of a decoded render, which are otherwise a round trip through the
// autoencoder. Raised-cosine fades lie inside the kept stretches. Both buffers are planar at 44.1 kHz; past
// `source_n` the source is silence.
inline void paste_kept_source(std::vector<float>& audio, int audio_n, int n_ch, const float* source, int source_n,
                              int source_stride, const std::vector<char>& keep, int frame_samples) {
    const int fade = (int)std::lround(kKeptFadeSeconds * 44100.0f);
    for (size_t f = 0; f < keep.size();) {
        if (!keep[f]) { ++f; continue; }
        size_t g = f;
        while (g < keep.size() && keep[g]) ++g;
        const int from = (int)std::min<long long>((long long)f * frame_samples, audio_n);
        const int to = g == keep.size() ? audio_n : (int)std::min<long long>((long long)g * frame_samples, audio_n);
        f = g;
        const bool in = from > 0, out = to < audio_n;
        const int ramp = std::min(fade, in && out ? (to - from) / 2 : to - from);
        for (int s = from; s < to; ++s) {
            float w = 1.0f;
            auto edge = [&](int distance) {
                if (distance < ramp) w = std::min(w, 0.5f - 0.5f * std::cos(3.14159265f * ((float)distance + 0.5f) / (float)ramp));
            };
            if (in) edge(s - from);
            if (out) edge(to - 1 - s);
            for (int c = 0; c < n_ch; ++c) {
                float& y = audio[(size_t)c * audio_n + s];
                y += w * ((s < source_n ? source[(size_t)c * source_stride + s] : 0.0f) - y);
            }
        }
    }
}

}  // namespace sa3

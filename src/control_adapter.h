// control_adapter.h -- decoupled cross-attention control adapters ("FiLM" / IP-Adapter family)
// for sa3.cpp (arch = "sa3-control").
//
// Supports BOTH:
//   - mode = "timeseries" (AttributeEncoder: 1D strided conv stack -> time-aligned tokens)
//   - mode = "scalar"     (ScalarAttributeEncoder: FiLM-modulated learned token bank)
//
// All external inputs use the rate-agnostic [-1, 1] contract from control_signal.h:
// callers pass N samples spanning [0, 1] of clip duration (N=1 for scalar), and this header
// resamples to the model's latent frame count T and maps via GGUF metadata before running the
// small conditioner once on the host. The DiT graph only sees the resulting [control_dim, T_ctrl]
// token matrix plus the per-block (to_k, to_v, to_out) weights.
#pragma once

#include "control_signal.h"
#include "ggml.h"
#include "gguf_model.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace sa3 {

// Lightweight descriptor passed into dit_forward / dit_block (nullptr when unused -> zero nodes added).
struct DitControl {
    const GgufModel* W = nullptr;         // holds "ctrl.<l>.to_k", "ctrl.<l>.to_v", "ctrl.<l>.to_out"
    ggml_tensor* tokens = nullptr;        // [control_dim, T_ctrl] (F32), active control tokens
    float gain = 1.0f;                    // branch scale multiplier (multiplied by sigma window)
    bool active = false;
};

struct ControlConfig {
    std::string mode = "scalar";          // "scalar" | "timeseries"
    std::string field;                    // informational label (e.g. "onset_density", "rms_bass")
    std::string unit;                     // informational unit (e.g. "onsets/s", "dB")
    int control_dim = 768;
    int inner_dim = 1536;
    int depth = 24;
    int n_tokens = 16;                    // for scalar mode
    int in_channels = 1;                  // for timeseries mode
    int hidden = 256;                     // MLP hidden (scalar) or conv hidden (timeseries)
    int downsample = 8;                   // total time downsample factor (timeseries)
    bool position_encoding = true;
    control::ControlNorm norm;

    static ControlConfig from(const GgufModel& m) {
        ControlConfig c;
        auto get_str = [&](const char* k, const std::string& def) {
            int idx = gguf_find_key(m.gguf, k);
            return idx >= 0 ? std::string(gguf_get_val_str(m.gguf, idx)) : def;
        };
        auto get_u32 = [&](const char* k, int def) {
            int idx = gguf_find_key(m.gguf, k);
            return idx >= 0 ? (int)gguf_get_val_u32(m.gguf, idx) : def;
        };
        auto get_f32 = [&](const char* k, float def) {
            int idx = gguf_find_key(m.gguf, k);
            return idx >= 0 ? gguf_get_val_f32(m.gguf, idx) : def;
        };
        auto get_bool = [&](const char* k, bool def) {
            int idx = gguf_find_key(m.gguf, k);
            return idx >= 0 ? (gguf_get_val_bool(m.gguf, idx) != 0) : def;
        };

        c.mode              = get_str("control.mode", "scalar");
        c.field             = get_str("control.field", "");
        c.unit              = get_str("control.unit", "");
        c.control_dim       = get_u32("control.dim", 768);
        c.inner_dim         = get_u32("control.inner_dim", 1536);
        c.depth             = get_u32("control.depth", 24);
        c.n_tokens          = get_u32("control.n_tokens", 16);
        c.in_channels       = get_u32("control.in_channels", 1);
        c.hidden            = get_u32("control.hidden", 256);
        c.downsample        = get_u32("control.downsample", 8);
        c.position_encoding = get_bool("control.position_encoding", true);

        c.norm.raw_mean     = get_f32("control.raw_mean", 0.0f);
        c.norm.raw_std      = get_f32("control.raw_std", 1.0f);
        c.norm.standardized = get_bool("control.standardized", c.mode == "scalar");
        // Default [-1, 1] -> [mean - 2*std, mean + 2*std] when norm_min/max aren't explicitly set.
        const float def_min = c.norm.standardized ? (c.norm.raw_mean - 2.0f * c.norm.raw_std) : -1.0f;
        const float def_max = c.norm.standardized ? (c.norm.raw_mean + 2.0f * c.norm.raw_std) :  1.0f;
        c.norm.norm_min     = get_f32("control.norm_min", def_min);
        c.norm.norm_max     = get_f32("control.norm_max", def_max);
        return c;
    }
};

// Host-side copy of an f32/f16 tensor from a GgufModel into a contiguous float vector.
inline std::vector<float> read_tensor_f32(const GgufModel& m, const std::string& name) {
    ggml_tensor* t = m.get(name);
    const size_t n = (size_t)ggml_nelements(t);
    std::vector<float> out(n);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, out.data(), 0, n * sizeof(float));
    } else if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(n);
        ggml_backend_tensor_get(t, tmp.data(), 0, n * sizeof(ggml_fp16_t));
        for (size_t i = 0; i < n; i++) out[i] = ggml_fp16_to_fp32(tmp[i]);
    } else {
        throw std::runtime_error("control_adapter: unsupported tensor type for " + name);
    }
    return out;
}

// Deterministic fractional positional encoding matching adapters.py:add_fractional_positions().
// Layout: out[t * D + d] (row-major [T_ctrl, D] on host; ggml sees [D, T_ctrl]).
inline void add_fractional_positions_host(std::vector<float>& tok, int T_ctrl, int D) {
    if (T_ctrl <= 1) return;
    const int half = D / 2;
    if (half == 0) return;
    const float pi = 3.14159265358979323846f;
    std::vector<float> freq((size_t)half);
    for (int j = 0; j < half; j++) {
        const float u = (half > 1) ? ((float)j / (float)(half - 1)) : 0.0f;
        freq[(size_t)j] = std::exp(8.0f * u) * pi;
    }
    for (int t = 0; t < T_ctrl; t++) {
        const float pos = (float)t / (float)(T_ctrl - 1);
        float* row = tok.data() + (size_t)t * (size_t)D;
        for (int j = 0; j < half; j++) {
            const float ang = pos * freq[(size_t)j];
            row[j]        += std::sin(ang);
            row[half + j] += std::cos(ang);
        }
    }
}

inline float silu_f32(float x) { return x / (1.0f + std::exp(-x)); }

// Compute host-side control tokens for ScalarAttributeEncoder: returns [T_ctrl, control_dim] row-major
// (ggml ne = [control_dim, T_ctrl]). Also builds the trained-null uncond tensor (= PE only).
inline void encode_scalar_control_tokens(const GgufModel& m, const ControlConfig& cfg,
                                         float value, bool raw_units,
                                         std::vector<float>& cond_out,
                                         std::vector<float>& uncond_out,
                                         int& T_ctrl_out) {
    const int N = cfg.n_tokens;
    const int D = cfg.control_dim;
    const int H = cfg.hidden;
    const float s = raw_units
        ? ((cfg.norm.standardized && cfg.norm.raw_std > 1e-8f)
            ? (value - cfg.norm.raw_mean) / cfg.norm.raw_std : value)
        : control::norm_to_model(value, cfg.norm);

    const auto tokens0 = read_tensor_f32(m, "cond.tokens");       // [N, D]
    const auto w0      = read_tensor_f32(m, "cond.film.0.weight");// [H, 1]
    const auto b0      = read_tensor_f32(m, "cond.film.0.bias");  // [H]
    const auto w2      = read_tensor_f32(m, "cond.film.2.weight");// [2*N*D, H]
    const auto b2      = read_tensor_f32(m, "cond.film.2.bias");  // [2*N*D]

    std::vector<float> h((size_t)H);
    for (int j = 0; j < H; j++) h[(size_t)j] = silu_f32(w0[(size_t)j] * s + b0[(size_t)j]);

    cond_out.assign((size_t)N * (size_t)D, 0.0f);
    uncond_out.assign((size_t)N * (size_t)D, 0.0f);
    for (int t = 0; t < N; t++) {
        for (int d = 0; d < D; d++) {
            const size_t base_idx = (size_t)t * (size_t)D + (size_t)d;
            const size_t g_idx = base_idx * 2;
            const size_t s_idx = g_idx + 1;
            float sc = b2[g_idx], sh = b2[s_idx];
            const float* wg = w2.data() + g_idx * (size_t)H;
            const float* ws = w2.data() + s_idx * (size_t)H;
            for (int j = 0; j < H; j++) {
                sc += wg[j] * h[(size_t)j];
                sh += ws[j] * h[(size_t)j];
            }
            cond_out[base_idx] = tokens0[base_idx] * (1.0f + sc) + sh;
        }
    }
    if (cfg.position_encoding) {
        add_fractional_positions_host(cond_out, N, D);
        add_fractional_positions_host(uncond_out, N, D);
    }
    T_ctrl_out = N;
}

// Simple 1D conv helper (input [Cin, T], weight [Cout, Cin, K], bias [Cout], stride, pad).
inline std::vector<float> conv1d_host(const std::vector<float>& x, int Cin, int T,
                                      const std::vector<float>& w, const std::vector<float>& b,
                                      int Cout, int K, int stride, int pad, bool apply_silu) {
    const int Tout = (T + 2 * pad - K) / stride + 1;
    std::vector<float> y((size_t)Cout * (size_t)Tout, 0.0f);
    for (int co = 0; co < Cout; co++) {
        const float bias = b[(size_t)co];
        for (int t = 0; t < Tout; t++) {
            float acc = bias;
            const int t_base = t * stride - pad;
            for (int ci = 0; ci < Cin; ci++) {
                const float* wptr = w.data() + ((size_t)co * (size_t)Cin + (size_t)ci) * (size_t)K;
                const float* xptr = x.data() + (size_t)ci * (size_t)T;
                for (int k = 0; k < K; k++) {
                    const int ti = t_base + k;
                    if (ti >= 0 && ti < T) acc += wptr[k] * xptr[ti];
                }
            }
            y[(size_t)co * (size_t)Tout + (size_t)t] = apply_silu ? silu_f32(acc) : acc;
        }
    }
    return y;
}

// Compute host-side control tokens for AttributeEncoder (timeseries mode).
// Accepts an arbitrary-length curve `in.values` ([C_in, N] in [-1, 1] unless raw_units=true),
// resamples it to `latent_T` frames, runs the strided 1D conv stack on the host, and returns
// [T_ctrl, control_dim] row-major (ggml ne = [control_dim, T_ctrl]).
inline void encode_timeseries_control_tokens(const GgufModel& m, const ControlConfig& cfg,
                                             const control::ControlInput& in, int latent_T,
                                             std::vector<float>& cond_out,
                                             std::vector<float>& uncond_out,
                                             int& T_ctrl_out) {
    const int Cin = cfg.in_channels;
    const size_t n_pts = (Cin > 0) ? (in.values.size() / (size_t)Cin) : 0;
    if (n_pts == 0) throw std::invalid_argument("timeseries control: empty input values");

    // 1. Convert normalized [-1, 1] -> model domain, then resample N -> latent_T
    std::vector<float> mapped(in.values.size());
    for (size_t i = 0; i < in.values.size(); i++) {
        const float v = in.values[i];
        mapped[i] = in.raw_units
            ? ((cfg.norm.standardized && cfg.norm.raw_std > 1e-8f)
                ? (v - cfg.norm.raw_mean) / cfg.norm.raw_std : v)
            : control::norm_to_model(v, cfg.norm);
    }
    std::vector<float> h;
    control::resample_mc_to_T(mapped.data(), Cin, n_pts, latent_T, h);

    // 2. Run AttributeEncoder conv stack: net.0 (k=3,s=1,p=1), n_down x (k=4,s=2,p=1), final (k=1)
    int cur_C = Cin, cur_T = latent_T;
    h = conv1d_host(h, cur_C, cur_T,
                    read_tensor_f32(m, "cond.net.0.weight"),
                    read_tensor_f32(m, "cond.net.0.bias"),
                    cfg.hidden, 3, 1, 1, true);
    cur_C = cfg.hidden;

    int layer_idx = 2;
    for (int d = cfg.downsample; d > 1; d >>= 1) {
        const std::string p = "cond.net." + std::to_string(layer_idx) + ".";
        h = conv1d_host(h, cur_C, cur_T,
                        read_tensor_f32(m, p + "weight"),
                        read_tensor_f32(m, p + "bias"),
                        cfg.hidden, 4, 2, 1, true);
        cur_T = cur_T / 2;
        layer_idx += 2;
    }

    const std::string pf = "cond.net." + std::to_string(layer_idx) + ".";
    h = conv1d_host(h, cur_C, cur_T,
                    read_tensor_f32(m, pf + "weight"),
                    read_tensor_f32(m, pf + "bias"),
                    cfg.control_dim, 1, 1, 0, false); // [control_dim, cur_T]

    // 3. Transpose [control_dim, cur_T] -> [cur_T, control_dim] row-major (ggml ne = [control_dim, cur_T])
    T_ctrl_out = cur_T;
    const int D = cfg.control_dim;
    cond_out.assign((size_t)cur_T * (size_t)D, 0.0f);
    uncond_out.assign((size_t)cur_T * (size_t)D, 0.0f);
    for (int t = 0; t < cur_T; t++)
        for (int c = 0; c < D; c++)
            cond_out[(size_t)t * (size_t)D + (size_t)c] = h[(size_t)c * (size_t)cur_T + (size_t)t];

    if (cfg.position_encoding) {
        add_fractional_positions_host(cond_out, cur_T, D);
        add_fractional_positions_host(uncond_out, cur_T, D);
    }
}

} // namespace sa3

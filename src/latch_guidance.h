// latch_guidance.h -- host-side LatCH guidance criteria (fp32) & TFG step helpers.
//
// Exact C++ counterparts of stable_audio_3/inference/latch_guided.py:_make_latch_criterion:
//   - mse
//   - smooth_l1 (Huber beta)
//   - scalar_pooled
//   - self_modulated (activity-gated steering via stopgrad(pred))
//   - cosine (for 12-ch / 384-ch chroma heads)
//   - cosine_self_modulated (activity-gated chroma cosine)
//
// Target curves enter via the rate-agnostic [-1, 1] contract in control_signal.h:
// callers pass N samples spanning [0, 1] of clip duration (N=1 constant), resampled to T
// and mapped to the head's standardized domain using the GGUF's metadata.
#pragma once

#include "control_signal.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace sa3::latch_guide {

// The loss names criterion_and_grad implements.
inline bool is_known_loss(const std::string& loss_type) {
    for (const char* k : {"mse", "smooth_l1", "scalar_pooled", "self_modulated", "cosine",
                          "cosine_self_modulated", "bce_logits"})
        if (loss_type == k) return true;
    return false;
}

// A guide's `values` as the criterion's target: [C, T] flattened channel fastest. One value holds for every
// channel and frame; otherwise there is one curve per channel (row-major), resampled to T.
inline std::vector<float> guide_target(const std::vector<float>& values, int C, int T) {
    if (values.empty() || C < 1 || T < 1) throw std::invalid_argument("latch: a guide needs at least one value");
    std::vector<float> out((size_t)C * (size_t)T);
    if (values.size() == 1) {
        std::fill(out.begin(), out.end(), values[0]);
        return out;
    }
    if (values.size() % (size_t)C != 0)
        throw std::invalid_argument("latch: " + std::to_string(values.size()) + " values do not divide into the head's "
                                    + std::to_string(C) + " channels");
    std::vector<float> ct;
    control::resample_mc_to_T(values.data(), C, values.size() / (size_t)C, T, ct);
    for (int t = 0; t < T; t++)
        for (int c = 0; c < C; c++) out[(size_t)t * (size_t)C + (size_t)c] = ct[(size_t)c * (size_t)T + (size_t)t];
    return out;
}

// Compute scalar loss and exact analytical upstream gradient dL/dpred (same shape as pred).
// Layout: [C, T] flattened as idx = t*C + c (ggml ne = [C, T], channel fastest).
inline float criterion_and_grad(const std::string& loss_type,
                                const std::vector<float>& pred,
                                const std::vector<float>& target,
                                int C, int T, float beta,
                                std::vector<float>& grad_out) {
    const size_t N = pred.size();
    grad_out.assign(N, 0.0f);
    if (N == 0 || target.size() != N) return 0.0f;
    const float inv_N = 1.0f / (float)N;

    if (loss_type == "bce_logits") {
        double loss = 0.0;
        for (size_t i = 0; i < N; i++) {
            const float p = pred[i], y = target[i];
            loss += (double)(std::max(p, 0.0f) - p * y + std::log1p(std::exp(-std::fabs(p))));
            grad_out[i] = (1.0f / (1.0f + std::exp(-p)) - y) * inv_N;
        }
        return (float)(loss * (double)inv_N);
    }

    if (loss_type == "mse") {
        double loss = 0.0;
        for (size_t i = 0; i < N; i++) {
            const float d = pred[i] - target[i];
            loss += (double)(d * d);
            grad_out[i] = 2.0f * d * inv_N;
        }
        return (float)(loss * (double)inv_N);
    }

    if (loss_type == "smooth_l1") {
        const float b = (beta > 0.0f) ? beta : 1.0f;
        double loss = 0.0;
        for (size_t i = 0; i < N; i++) {
            const float d = pred[i] - target[i];
            const float ad = std::fabs(d);
            if (ad < b) {
                loss += 0.5 * (double)(d * d) / (double)b;
                grad_out[i] = (d / b) * inv_N;
            } else {
                loss += (double)(ad - 0.5f * b);
                grad_out[i] = ((d >= 0.0f) ? 1.0f : -1.0f) * inv_N;
            }
        }
        return (float)(loss * (double)inv_N);
    }

    if (loss_type == "scalar_pooled") {
        // Match time-pooled mean per channel: mse(mean_t(pred), mean_t(target)).
        const float inv_T = 1.0f / (float)std::max(1, T);
        const float inv_C = 1.0f / (float)std::max(1, C);
        double loss = 0.0;
        for (int c = 0; c < C; c++) {
            double mp = 0.0, mt = 0.0;
            for (int t = 0; t < T; t++) {
                mp += pred[(size_t)t * (size_t)C + (size_t)c];
                mt += target[(size_t)t * (size_t)C + (size_t)c];
            }
            mp *= inv_T; mt *= inv_T;
            const float d = (float)(mp - mt);
            loss += (double)(d * d);
            const float g = 2.0f * d * inv_C * inv_T;
            for (int t = 0; t < T; t++) grad_out[(size_t)t * (size_t)C + (size_t)c] = g;
        }
        return (float)(loss * (double)inv_C);
    }

    if (loss_type == "self_modulated") {
        // Activity-gated steering: dyn_target = stopgrad(pred) + w * (mean(target) - mean(pred)).
        const float inv_T = 1.0f / (float)std::max(1, T);
        std::vector<float> dyn_target(N);
        for (int c = 0; c < C; c++) {
            double mp = 0.0, mt = 0.0;
            for (int t = 0; t < T; t++) {
                mp += pred[(size_t)t * (size_t)C + (size_t)c];
                mt += target[(size_t)t * (size_t)C + (size_t)c];
            }
            const float mu = (float)(mp * inv_T);
            const float mu_t = (float)(mt * inv_T);
            double var = 0.0;
            for (int t = 0; t < T; t++) {
                const float d = pred[(size_t)t * (size_t)C + (size_t)c] - mu;
                var += (double)(d * d);
            }
            // torch.std is the unbiased one (T - 1)
            const float sd = std::max(0.25f, std::sqrt((float)(var / (double)std::max(1, T - 1))));
            double wsum = 0.0;
            std::vector<float> w((size_t)T);
            for (int t = 0; t < T; t++) {
                const float p = pred[(size_t)t * (size_t)C + (size_t)c];
                w[(size_t)t] = 1.0f / (1.0f + std::exp(-(p - mu) / sd));
                wsum += w[(size_t)t];
            }
            const float wmean = std::max(1e-6f, (float)(wsum * inv_T));
            const float delta = mu_t - mu;
            for (int t = 0; t < T; t++) {
                const size_t idx = (size_t)t * (size_t)C + (size_t)c;
                dyn_target[idx] = pred[idx] + (w[(size_t)t] / wmean) * delta;
            }
        }
        return criterion_and_grad("smooth_l1", pred, dyn_target, C, T, beta, grad_out);
    }

    if (loss_type == "cosine" || loss_type == "cosine_self_modulated") {
        const bool sm = (loss_type == "cosine_self_modulated");
        std::vector<float> pn((size_t)T, 0.0f), w((size_t)T, 1.0f);
        double wsum = 0.0;
        for (int t = 0; t < T; t++) {
            double s = 0.0;
            for (int c = 0; c < C; c++) {
                const float v = pred[(size_t)t * (size_t)C + (size_t)c];
                s += (double)(v * v);
            }
            pn[(size_t)t] = std::sqrt((float)s);
            if (sm) { w[(size_t)t] = pn[(size_t)t]; wsum += pn[(size_t)t]; }
        }
        if (sm) {
            const float wm = std::max(1e-6f, (float)(wsum / (double)std::max(1, T)));
            for (int t = 0; t < T; t++) w[(size_t)t] /= wm;
        }
        const float inv_T = 1.0f / (float)std::max(1, T);
        double loss = 0.0;
        for (int t = 0; t < T; t++) {
            const size_t base = (size_t)t * (size_t)C;
            double tn_sq = 0.0, dot = 0.0;
            for (int c = 0; c < C; c++) {
                tn_sq += (double)(target[base + c] * target[base + c]);
                dot   += (double)(pred[base + c] * target[base + c]);
            }
            const float p_n = pn[(size_t)t] + 1e-8f;
            const float t_n = std::sqrt((float)tn_sq) + 1e-8f;
            const float cos_val = (float)dot / (p_n * t_n);
            const float wt = w[(size_t)t] * inv_T;
            loss += (double)w[(size_t)t] * (double)(1.0f - cos_val);
            // d/dp (1 - p.t/(|p||t|)) = -(t/|t| - cos * p/|p|) / |p|
            for (int c = 0; c < C; c++) {
                const float th = target[base + c] / t_n;
                const float ph = pred[base + c] / p_n;
                grad_out[base + c] = -wt * (th - cos_val * ph) / p_n;
            }
        }
        return (float)(loss * (double)inv_T);
    }

    throw std::invalid_argument("latch: unknown loss type '" + loss_type + "'");
}

// Soft clip a guidance step vector relative to ||x|| (matches latch_guided.py:_soft_clip_step):
//   step *= (lim / n) * tanh(n / lim)   where lim = max(1e-12, c * ||x||), n = max(1e-12, ||step||).
inline void soft_clip_step(std::vector<float>& step, const std::vector<float>& x, float max_ratio) {
    if (max_ratio <= 0.0f) return;
    double sn = 0.0, xn = 0.0;
    for (size_t i = 0; i < step.size(); i++) {
        sn += (double)(step[i] * step[i]);
        xn += (double)(x[i] * x[i]);
    }
    const float n = std::max(1e-12f, std::sqrt((float)sn));
    const float lim = std::max(1e-12f, max_ratio * std::sqrt((float)xn));
    const float k = (lim / n) * std::tanh(n / lim);
    for (float& v : step) v *= k;
}

// Per-step guide weights normalized over the guide's own active window [start_step, end_step).
// Matches stable_audio_3/inference/latch_guided.py:_window_scale (no-fade case):
//   - alpha[i] = max(0, 1 - sigmas[i]) for i in [0, num_steps)  (0 at t = 1.0)
//   - "alpha": w[i] = alpha[i] inside [start, end), normalized by max(1e-8, sum(w))
//   - "flat":  w[i] = 1.0      inside [start, end), normalized by max(1e-8, sum(w))
// Applied identically to both variance guidance (head at t_curr) and mean guidance (head at t=0).
inline std::vector<float> window_scale(const std::vector<float>& sigmas,
                                       int start_step, int end_step,
                                       const std::string& schedule = "alpha") {
    const int num_steps = (sigmas.size() > 1) ? (int)(sigmas.size() - 1) : 0;
    std::vector<float> w((size_t)num_steps, 0.0f);
    if (num_steps <= 0) return w;
    const int s0 = std::clamp(start_step, 0, num_steps);
    const int s1 = std::clamp(end_step, 0, num_steps);
    const bool is_flat = (schedule == "flat");
    double sum = 0.0;
    for (int i = s0; i < s1; i++) {
        const float a = std::max(0.0f, 1.0f - sigmas[(size_t)i]);
        const float wi = is_flat ? 1.0f : a;
        w[(size_t)i] = wi;
        sum += (double)wi;
    }
    const float denom = std::max(1e-8f, (float)sum);
    for (int i = 0; i < num_steps; i++) w[(size_t)i] /= denom;
    return w;
}

} // namespace sa3::latch_guide

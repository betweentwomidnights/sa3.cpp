// sa3_pipeline.h — the reusable SA3 generation pipeline.
//
// Load the four nets + conditioner ONCE, then call generate() per request. This is the single
// code path behind all three surfaces, so they share behavior + the config/resolution vocabulary:
//   - sa3-generate (CLI)   : parse args -> Pipeline::load -> generate -> write_wav
//   - sa3-server (HTTP)    : load once -> generate() per POST /generate
//   - libsa3 (C ABI V1)    : context_create -> generate -> context_destroy, wrapping a Pipeline
//
// Residency is a per-request policy (GenParams::keep_models), NOT a surface-specific thing — the
// server and the C API both expose it:
//   - keep_models=true  (resident): nothing freed between requests -> lowest latency, but peak VRAM
//                                    caps gen length on small cards. Best for back-to-back ~12s clips.
//   - keep_models=false (frugal):   free T5 before sampling + DiT before decode (the CLI's trick), then
//                                    reload them at the next generate() (~0.5-1.5s). Costs a reload per
//                                    request but fits long-form on 8 GB (e.g. gary4local). generate()
//                                    lazily (re)loads whatever a prior frugal call freed, so the flag
//                                    can vary per call. Reloading the DiT also re-bases it for that
//                                    request's LoRAs.
//
// Threading: generate() runs one ggml graph at a time and mutates the DiT's LoRA overrides, so a
// single Pipeline is NOT safe to call concurrently — the server serializes requests (a queue).
//
// Style: header-only (inline) to match the rest of src/ — the CLI, server, and C API just #include
// this. (Open question for the docs: revisit a sa3_pipeline.cpp if incremental build time bites.)
#pragma once

#include "encoding.h"
#include "gguf_model.h"
#include "ggml-cpp.h"
#include "tokenizer.h"
#include "t5gemma.h"
#include "control_adapter.h"
#include "control_signal.h"
#include "dit.h"
#include "latch.h"
#include "latch_guidance.h"
#include "same_ae.h"
#include "lora.h"
#include "rng.h"
#include "sampling.h"
#include "audio_post.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <functional>
#include <limits>
#include <random>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sa3 {

// ---- small shared helpers (used by generate(); also handy to the server/CLI) ----

// ExpoFourierFeatures(dim, min, max): [cos, sin](t * f * 2pi), f log-spaced.
inline void expo_features(float t, std::vector<float>& out, int dim, float min_f, float max_f) {
    const int half = dim / 2;
    const float lmin = logf(min_f), lmax = logf(max_f), TWO_PI = 6.28318530717958648f;
    out.resize(dim);
    for (int i = 0; i < half; i++) {
        float ramp = half > 1 ? (float)i / (half - 1) : 0.0f;
        float freq = expf(ramp * (lmax - lmin) + lmin);
        float arg = t * freq * TWO_PI;
        out[i] = cosf(arg); out[half + i] = sinf(arg);
    }
}

// SA3 sampling-schedule distribution shift. Warps ONE linear-schedule t in (0,1) to the shifted
// t, matching stable_audio_3/inference/distribution_shift.py for the scalar (batch=1, sigma=1,
// use_sine=False) case we always hit. Endpoints (t=0/1) are re-anchored by the caller, so this is
// only ever called for interior t (no div-by-zero in Full, no log(0)). seq_len = latent frames T.
//   type:  "LogSNR" | "Flux" | "Full" | "None"   (anything else => identity)
//   LogSNR: p=(anchor_length, anchor_logsnr, rate, logsnr_end)
//   Flux:   p=(min_length, max_length, alpha_min, alpha_max)
//   Full:   p=(base_shift, max_shift, min_length, max_length)
inline float dist_shift_warp(const std::string& type, float t, int seq_len,
                             float p1, float p2, float p3, float p4) {
    if (type == "LogSNR") {
        const float anchor_length = p1, anchor_logsnr = p2, rate = p3, logsnr_end = p4;
        const float logsnr_start = anchor_logsnr - rate * std::log2((float)seq_len / anchor_length);
        const float logsnr = logsnr_end - t * (logsnr_end - logsnr_start);
        return 1.0f / (1.0f + std::exp(logsnr));            // sigmoid(-logsnr)
    }
    if (type == "Flux") {
        const float min_length = p1, max_length = p2, alpha_min = p3, alpha_max = p4;
        // Stale params from a dist-shift type switch (e.g. LogSNR params kept when switching to
        // Flux, where max_length can be negative) make the log()s below NaN, silently poisoning
        // the schedule -> silent WAV. Fall back to identity. NB: max==min is a VALID constant-alpha
        // config (handled by the lmax==lmin bump), so guard strictly with < to preserve it.
        if (min_length <= 0.0f || max_length <= 0.0f || max_length < min_length ||
            alpha_min <= 0.0f || alpha_max <= 0.0f)
            return t;
        const float sl = std::min(std::max((float)seq_len, min_length), max_length);
        const float lmin = std::log(min_length);
        float lmax = std::log(max_length);
        if (lmax == lmin) lmax += 1e-8f;                    // constant-alpha guard (upstream)
        const float frac = (std::log(sl) - lmin) / (lmax - lmin);
        const float log_amin = std::log(std::max(alpha_min, 1e-8f));
        const float log_amax = std::log(std::max(alpha_max, 1e-8f));
        const float alpha = std::exp(log_amin + frac * (log_amax - log_amin));
        return alpha * t / (1.0f + (alpha - 1.0f) * t);
    }
    if (type == "Full") {
        const float base_shift = p1, max_shift = p2, min_length = p3, max_length = p4;
        // max_length <= min_length divides by zero in the (sl-min)/(max-min) term below -> NaN.
        if (max_length <= min_length || max_length <= 0.0f || min_length < 0.0f)
            return t;
        const float sl = std::min(std::max((float)seq_len, min_length), max_length);
        const float mu = -(base_shift + (max_shift - base_shift) * (sl - min_length) / (max_length - min_length));
        const float em = std::exp(mu);
        return 1.0f - em / (em + t / (1.0f - t));           // (1/(1-t)-1) == t/(1-t), sigma=1
    }
    return t;                                               // "None" / unknown => identity
}

// Per-type defaults for the 4 dist-shift params, from the official SA3 configs / paper. The
// CLI/server call this when the user selects a type without explicit params (mirrors the gradio,
// where each type's sliders have their own defaults). LogSNR = the medium model default.
inline void dist_shift_defaults(const std::string& type, float& p1, float& p2, float& p3, float& p4) {
    if      (type == "Flux") { p1 = 256.0f; p2 = 4096.0f; p3 = 6.93f;  p4 = 6.93f;  } // Self-Flow audio sampleshift
    else if (type == "Full") { p1 = 0.5f;   p2 = 1.15f;   p3 = 256.0f; p4 = 4096.0f; } // HF SA3 config (all variants)
    else if (type == "None") { p1 = p2 = p3 = p4 = 0.0f; }
    else                     { p1 = 2000.0f; p2 = -6.2f;  p3 = 0.0f;   p4 = 2.0f;   } // LogSNR (medium, rate=0)
}

struct Text2MusicDuration {
    int schedule_frames = 0;
    float seconds_total = 0.0f;
};

// seconds_total and the schedule length for a text2music request. Stable Audio 3 trains on
// seconds_total = ceil(n_samples / sr) (stable_audio_3/data/utils.py), always whole seconds, and
// derives the schedule's effective length from it. A fractional value is one the model never saw:
// small-sfx at 1.5 s gives steady noise that never goes quiet (sa3.cpp#108). So the request's
// length rounds up to whole seconds here, and the caller generates on a canvas covering them and
// cuts the output back to the requested length. target_n_samp is zero for --frames requests.
inline Text2MusicDuration text2music_duration(int target_n_samp, int aligned_frames,
                                              int samples_per_frame) {
    const int64_t samples = target_n_samp > 0 ? (int64_t)target_n_samp
                                              : (int64_t)aligned_frames * samples_per_frame;
    const int64_t seconds = std::max<int64_t>(1, (samples + 44099) / 44100);
    const int64_t frames = (seconds * 44100 + samples_per_frame - 1) / samples_per_frame;
    return { (int)frames, (float)seconds };
}

// The text2music latent canvas, sized as stable_audio_3's _adapt_sample_size does:
// int((seconds_total + padding) * sr) samples, rounded up to whole latent frames and then to the
// encoder's chunk alignment of 2 frames (SAME-S needs an even length anyway). torch.randn draws
// exactly this shape, so --rng torch-cuda reproduces the reference's noise only on this canvas.
inline int text2music_canvas_frames(float seconds_total, float padding_sec, int samples_per_frame) {
    const int64_t samples = (int64_t)(((double)seconds_total + (double)padding_sec) * 44100.0);
    const int64_t frames = (samples + samples_per_frame - 1) / samples_per_frame;
    return (int)((frames + 1) / 2 * 2);
}

// How many latent frames stable_audio_3's padding mask keeps (inference/sampling.py): the
// conditioned length plus the headroom, each turned into frames on its own, capped at the canvas.
// The canvas is rounded up as one length and to an even count, so 0 to 2 frames end up masked.
inline int padding_valid_frames(float seconds_total, float headroom_sec, int samples_per_frame, int T) {
    const int64_t samples = (int64_t)((double)seconds_total * 44100.0);
    const int64_t frames = (samples + samples_per_frame - 1) / samples_per_frame
                         + (int64_t)((double)headroom_sec * 44100.0 / samples_per_frame);
    return (int)std::max<int64_t>(1, std::min<int64_t>(frames, T));
}

struct TransformDuration {
    int canvas_samples = 0;
    int schedule_frames = 0;
    float seconds_total = 0.0f;
};

// The Python /transform route conditions on input_duration + 0.5 s. model.py then pads the
// init audio to seconds_total + 6 s before encoding, and trims the output to the input length.
inline TransformDuration transform_duration(int source_samples, int samples_per_frame,
                                             int frame_alignment) {
    if (source_samples <= 0 || samples_per_frame <= 0 || frame_alignment <= 0)
        throw std::invalid_argument("invalid transform duration");
    constexpr int sample_rate = 44100;
    constexpr int margin_samples = sample_rate / 2;
    constexpr int headroom_samples = 6 * sample_rate;
    const int64_t conditioned_samples = (int64_t)source_samples + margin_samples;
    const int64_t alignment_samples = (int64_t)samples_per_frame * frame_alignment;
    const int64_t canvas_samples = ((conditioned_samples + headroom_samples + alignment_samples - 1)
                                   / alignment_samples) * alignment_samples;
    if (canvas_samples > std::numeric_limits<int>::max())
        throw std::invalid_argument("transform canvas is too long");
    return { (int)canvas_samples,
             (int)((conditioned_samples + samples_per_frame - 1) / samples_per_frame),
             (float)conditioned_samples / (float)sample_rate };
}

// Match stable_audio_3/inference/sampling.py: first make a linear schedule from sigma_max to zero,
// then apply distribution shift, restoring the endpoints. A shifted interior point can exceed
// sigma_max; the upstream samplers accept that first upward step.
inline std::vector<float> make_sa3_schedule(int steps, float sigma_max, int seq_len,
                                            const std::string& type,
                                            float p1, float p2, float p3, float p4,
                                            bool legacy_schedule = false) {
    if (steps < 1) throw std::invalid_argument("sampling steps must be positive");
    if (!(sigma_max > 0.0f && sigma_max <= 1.0f))
        throw std::invalid_argument("sigma_max must be in (0, 1]");

    std::vector<float> schedule((size_t)steps + 1);
    schedule.front() = sigma_max;
    for (int i = 1; i < steps; ++i) {
        if (legacy_schedule) {
            const float normalized_t = 1.0f - (float)i / (float)steps;
            float warped = dist_shift_warp(type, normalized_t, seq_len, p1, p2, p3, p4);
            if (!std::isfinite(warped)) warped = normalized_t;
            schedule[(size_t)i] = std::clamp(sigma_max * warped, 0.0f, schedule[(size_t)i - 1]);
            continue;
        }
        const float linear_t = sigma_max * (1.0f - (float)i / (float)steps);
        const float warped = dist_shift_warp(type, linear_t, seq_len, p1, p2, p3, p4);
        if (!std::isfinite(warped) || warped < 0.0f || warped > 1.0f)
            throw std::runtime_error("distribution shift produced an invalid timestep");
        schedule[(size_t)i] = warped;
    }
    schedule.back() = 0.0f;
    return schedule;
}

// The DiT's training objective. The distilled models carry no key and are rf_denoiser; the published
// base models are marked only by dit.training_base and are rectified_flow.
inline std::string sa3_dit_objective(const GgufModel& dit) {
    if (gguf_find_key(dit.gguf, "dit.objective") >= 0) return dit.string("dit.objective");
    const bool base = gguf_find_key(dit.gguf, "dit.training_base") >= 0 && dit.boolean("dit.training_base");
    return base ? "rectified_flow" : "rf_denoiser";
}

inline void require_rf_sampler(sampling::Sampler sampler) {
    if (sampling::is_sde_sampler(sampler))
        throw std::invalid_argument(std::string(sampling::sampler_name(sampler)) +
                                    " is for V-prediction models; use auto, pingpong, euler or dpmpp");
}

// Host classifier-free-guidance combine for the rf_denoiser and rectified_flow objectives, matching
// models/dit.py 579-619 (the scalar/no-padding-mask case). v_cond/v_uncond are the two velocity predictions and
// x is the current latent; sigma is the step's t. Writes the guided velocity to v_out. Layout is
// [io, T] flattened as idx = t*io + c (channel fastest). Callers skip this when cfg_scale == 1.0.
//   apg_scale: 1.0 = full APG (orthogonal only), 0.0 = vanilla CFG (full diff), else blend.
//   cfg_norm_threshold: >0 clamps the guidance-delta L2 norm. scale_phi: CFG-rescale toward cond std.
//   n_valid: frames that are not padding (0 = all). Norms and projections see only those, and the
//   orthogonal part is zero past them (dit.py apg_project with a padding_mask).
inline void cfg_combine(std::vector<float>& v_out,
                        const std::vector<float>& v_cond, const std::vector<float>& v_uncond,
                        const std::vector<float>& x, int N, int io, int T, float sigma,
                        float cfg_scale, float apg_scale, float scale_phi, float cfg_norm_threshold,
                        int n_valid = 0) {
    const int NV = n_valid > 0 ? std::min(N, n_valid * io) : N;
    std::vector<float> cond_den(N), diff(N);
    for (int j = 0; j < N; j++) {
        cond_den[j] = x[j] - v_cond[j] * sigma;
        diff[j]     = (v_uncond[j] - v_cond[j]) * sigma;      // == cond_denoised - uncond_denoised
    }
    if (cfg_norm_threshold > 0.0f) {                          // clamp ||diff|| to the threshold
        double s = 0; for (int j = 0; j < NV; j++) s += (double)diff[j]*diff[j];
        float dn = (float)std::sqrt(s);
        if (dn > cfg_norm_threshold) { float sf = cfg_norm_threshold / dn; for (int j = 0; j < N; j++) diff[j] *= sf; }
    }
    std::vector<float> cfg_diff(N);
    if (apg_scale == 0.0f) {
        cfg_diff = diff;                                      // vanilla CFG
    } else {                                                 // APG: project diff off the cond_denoised direction
        double cn2 = 0; for (int j = 0; j < NV; j++) cn2 += (double)cond_den[j]*cond_den[j];
        double dot = 0; for (int j = 0; j < NV; j++) dot += (double)diff[j]*cond_den[j];
        float proj = cn2 > 1e-16 ? (float)(dot / cn2) : 0.0f; // <diff,cond_hat>/||cond_den|| coefficient
        for (int j = 0; j < N; j++) {
            float orth = j < NV ? diff[j] - proj * cond_den[j] : 0.0f;
            cfg_diff[j] = (apg_scale == 1.0f) ? orth : apg_scale*orth + (1.0f - apg_scale)*diff[j];
        }
    }
    for (int j = 0; j < N; j++) {
        float cfg_den = cond_den[j] + (cfg_scale - 1.0f) * cfg_diff[j];
        v_out[j] = (x[j] - cfg_den) / sigma;
    }
    if (scale_phi != 0.0f) {                                 // CFG rescale, per-time std over channels
        for (int t = 0; t < T; t++) {
            const int base = t*io;
            double c1=0,c2=0,o1=0,o2=0;
            for (int c = 0; c < io; c++) { float a=v_cond[base+c], b=v_out[base+c]; c1+=a; c2+=(double)a*a; o1+=b; o2+=(double)b*b; }
            float cstd = (float)std::sqrt(std::max(0.0, c2/io - (c1/io)*(c1/io)));
            float ostd = (float)std::sqrt(std::max(0.0, o2/io - (o1/io)*(o1/io)));
            float r = ostd > 1e-8f ? cstd/ostd : 1.0f;
            for (int c = 0; c < io; c++) { float b=v_out[base+c]; v_out[base+c] = scale_phi*(b*r) + (1.0f - scale_phi)*b; }
        }
    }
}

// Resolve a requested seed to a concrete one: any negative value (the -1 "random" sentinel, matching
// the official SA3 / gary convention) draws a fresh seed. The CLI/server should print the returned
// value so a good result stays reproducible.
inline uint64_t pick_seed(long long requested) {
    if (requested >= 0) return (uint64_t)requested;
    // Random draw in [0, 99999] to match the official Stable Audio 3 service (api.py: randint(0, 99999)) —
    // keeps seeds short/human-friendly. An explicit non-negative seed still passes through unchanged.
    std::random_device rd;
    std::mt19937_64 gen(((uint64_t)rd() << 32) ^ (uint64_t)rd()
        ^ (uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count());
    return std::uniform_int_distribution<uint64_t>(0, 99999)(gen);
}

inline double wall_time_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

inline bool profile_enabled() {
    const char* p = getenv("SA3_PROFILE");
    return p && strcmp(p, "0") != 0;
}

inline void profile_log(bool enabled, const char* label, double seconds) {
    if (enabled) fprintf(stderr, "[sa3-profile] %-18s %8.3f ms\n", label, seconds * 1000.0);
}

// Stage-by-stage comparison against stable_audio_3 (tools/compare_remote_parity.py), as raw f32
// with latents time-major [T, io]. SA3_PARITY_DUMP=<dir> writes cross.f32 / global.f32 (DiT
// conditioning), noise0.f32 (the initial latent), sigmas.f32, step<i>_x.f32 / step<i>_v.f32 (the
// state the DiT sees at step i and the velocity it returns, after CFG) and latent.f32 (what the
// decoder gets). SA3_PARITY_FEED=<dir> replaces any of cross, global, step<i>_x and latent with
// the same-named file where one exists, so each stage can be run on the reference's own inputs.
struct ParityIo {
    std::string dump, feed;
    ParityIo() {
        if (const char* d = getenv("SA3_PARITY_DUMP")) dump = d;
        if (const char* f = getenv("SA3_PARITY_FEED")) feed = f;
    }
    void put(const std::string& name, const float* p, size_t n) const {
        if (dump.empty()) return;
        FILE* f = fopen((dump + "/" + name).c_str(), "wb");
        if (!f) throw std::runtime_error("SA3_PARITY_DUMP: cannot write " + dump + "/" + name);
        fwrite(p, sizeof(float), n, f);
        fclose(f);
    }
    bool get(const std::string& name, float* p, size_t n) const {
        if (feed.empty()) return false;
        FILE* f = fopen((feed + "/" + name).c_str(), "rb");
        if (!f) return false;
        fseek(f, 0, SEEK_END);
        const long bytes = ftell(f);
        fseek(f, 0, SEEK_SET);
        const bool ok = bytes == (long)(n * sizeof(float)) && fread(p, sizeof(float), n, f) == n;
        fclose(f);
        if (!ok) throw std::runtime_error("SA3_PARITY_FEED: " + name + " holds " + std::to_string(bytes / 4) +
                                         " floats, expected " + std::to_string(n));
        printf("parity: fed %s\n", name.c_str());
        return true;
    }
};

inline std::vector<float> tensor_to_host(const GgufModel& M, const std::string& name) {
    ggml_tensor* t = M.get(name);
    std::vector<float> b(ggml_nelements(t));
    ggml_backend_tensor_get(t, b.data(), 0, b.size() * sizeof(float));
    return b;
}

// SAME-L sliding-window bias upload; no-op when the mask tensor is unused (SAME-S block-diagonal).
inline void set_swa_bias(ggml_tensor* mt, const SameConfig& sc, int64_t N) {
    if (!mt->buffer || sc.chunk) return;
    if (mt->type == GGML_TYPE_F16) {
        const bool compact = mt->ne[0] == 3*sc.sub_chunk && mt->ne[1] == sc.sub_chunk;
        std::vector<ggml_fp16_t> bias = compact ? build_swa_bias_f16(sc, N) : build_swa_full_bias_f16(sc, N);
        ggml_backend_tensor_set(mt, bias.data(), 0, bias.size() * sizeof(ggml_fp16_t));
    } else {
        std::vector<float> bias = build_swa_bias(sc, N);
        ggml_backend_tensor_set(mt, bias.data(), 0, bias.size() * sizeof(float));
    }
}

// Fill a position tensor with [0,1,...,n-1] (shared by chunked encode + decode).
inline void set_positions(ggml_tensor* p, int n) {
    std::vector<int32_t> b(n);
    for (int i = 0; i < n; i++) b[i] = i;
    ggml_backend_tensor_set(p, b.data(), 0, n*sizeof(int32_t));
}

// One tile of a chunked encode/decode plan, in the chunk's native frame unit: read `size`
// frames of source at `src`; the chunk output's valid window is [left,right), copied to the
// destination anchored at `out`. A sample-space caller scales these by its own stride.
struct ChunkTile { int src, out, left, right; };

// Chunk stitching plan mirroring stable_audio_3 autoencoder encode_audio/decode_audio: starts
// spaced by hop=size-overlap, a final end-anchored chunk, inner edges dropping half the overlap.
// Shared by encode + decode so the index math cannot drift between them.
inline std::vector<ChunkTile> plan_chunks(int total, int size, int overlap) {
    const int hop = size - overlap, half = overlap / 2;
    std::vector<int> starts;
    for (int s = 0; s <= total - size; s += hop) starts.push_back(s);
    const int final_start = total - size;
    if (starts.empty() || starts.back() != final_start) starts.push_back(final_start);
    std::vector<ChunkTile> tiles; tiles.reserve(starts.size());
    for (size_t i = 0; i < starts.size(); i++) {
        const bool first = i == 0, last = i + 1 == starts.size();
        tiles.push_back({ starts[i], last ? total - size : starts[i],
                          first ? 0 : half, last ? size : size - half });
    }
    return tiles;
}

// SAME-L's encoder reads ahead: a latent frame depends on the audio up to 12 frames past it
// (measured: pad a source with silence and the last 12 frames before the end of the buffer change
// with how much silence follows; beyond that they are bit-identical). SAME-S reads none. 16 keeps
// headroom over the measurement.
constexpr int kInitEncodeLookaheadFrames = 16;

// How many latent frames of the init canvas the encode must cover. Inpaint only reads z_init where
// the mask keeps the input, so when the regenerated window [keep_end, regen_end) runs to the end of
// the canvas -- every continuation -- the latents after keep_end are multiplied by zero, and encoding
// the silent tail is pure cost: a 4 s source continued by 30 s encoded 40 s of canvas. The result is
// chosen so the kept frames come out bit-identical to a full-canvas encode:
//   - chunked (chunk_size > 0): stop on a tile edge of the full canvas's own plan, so every kept
//     frame is copied from the same tile, fed the same audio, as it would have been. The full plan's
//     end-anchored last tile overwrites from total-chunk_size+half on, so a kept region reaching
//     into that falls back to the whole canvas (the saving there would be a sliver anyway).
//   - monolithic: the kept frames plus the encoder's lookahead, rounded up to the codec's frame
//     multiple (SAME-S needs an even count).
// Anything that keeps input after the window (a mid-clip inpaint) or saves nothing gets `total`.
inline int init_encode_frames(int total, int keep_end, int regen_end, int chunk_size,
                              int chunk_overlap, int frame_multiple) {
    if (keep_end < 0 || regen_end < total || keep_end >= total) return total;
    if (chunk_size > 0 && total >= chunk_size) {
        const int hop = chunk_size - chunk_overlap, half = chunk_overlap / 2;
        if (keep_end > total - chunk_size + half) return total;
        for (int e = chunk_size; e < total; e += hop)
            if (e - half >= keep_end) return e;
        return total;
    }
    const int mult = std::max(1, frame_multiple);
    const int want = keep_end + kInitEncodeLookaheadFrames;
    return std::min(total, std::max(mult, (want + mult - 1) / mult * mult));
}

// Find the one file in `dir` whose name starts with `prefix` and ends with `suffix`. "" if none;
// returns "" + sets ambiguous=true if >1 match. Resolves --model / --lora by the naming convention.
inline std::string resolve_one(const std::string& dir, const std::string& prefix,
                               const std::string& suffix, bool* ambiguous = nullptr) {
    namespace fs = std::filesystem;
    std::string found; std::error_code ec;
    if (ambiguous) *ambiguous = false;
    const fs::path root = utf8_path(dir);
    if (!fs::is_directory(root, ec)) return found;
    for (const auto& e : fs::directory_iterator(root, ec)) {
        const std::string n = path_utf8(e.path().filename());
        if (n.size() >= prefix.size() + suffix.size()
            && n.compare(0, prefix.size(), prefix) == 0
            && n.compare(n.size() - suffix.size(), suffix.size(), suffix) == 0) {
            if (!found.empty()) { if (ambiguous) *ambiguous = true; return found; }
            found = path_utf8(e.path());
        }
    }
    return found;
}

// A trailing token of an adapter file name that is not part of the adapter's name: an encoding,
// "lora", or a version (v2, v3...). lora-koan-v2-f32.gguf is "koan"; lora-koan-27-2-f32.gguf is
// "koan-27-2". sa3-server's /loras names files by this rule.
inline bool lora_name_suffix_token(const std::string& token) {
    std::string t;
    for (char ch : token) t += (char)std::tolower((unsigned char)ch);
    static const char* const tags[] = {"lora", "f32", "f16", "q8_0", "q6_k", "q5_k_m", "q4_k_m"};
    for (const char* tag : tags) if (t == tag) return true;
    return t.size() >= 2 && t[0] == 'v' && std::isdigit((unsigned char)t[1]);
}

// The adapter file a bare --lora / loras[] name means: the first lora-<name>[-<suffix>...].gguf
// whose every suffix token is a lora_name_suffix_token, which is the file /loras lists under that
// name. Only when no file is named exactly that does it fall back to the first lora-<name>-*.gguf.
// A plain prefix match let "koan" pick lora-koan-27-2-f32.gguf, which sorts first.
inline std::string resolve_lora_file(const std::string& dir, const std::string& name) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path root = utf8_path(dir);
    if (name.empty() || !fs::is_directory(root, ec)) return "";
    const std::string prefix = "lora-" + name, ext = ".gguf";
    for (const auto& e : fs::directory_iterator(root, ec)) {
        const std::string n = path_utf8(e.path().filename());
        if (n.size() < prefix.size() + ext.size() || n.compare(0, prefix.size(), prefix) != 0 ||
            n.compare(n.size() - ext.size(), ext.size(), ext) != 0) continue;
        std::string rest = n.substr(prefix.size(), n.size() - prefix.size() - ext.size());
        if (!rest.empty() && rest[0] != '-') continue;            // lora-koanx-... is another name
        bool exact = true;
        for (size_t i = 0; exact && i < rest.size();) {
            const size_t j = rest.find('-', i + 1);
            const std::string tok = rest.substr(i + 1, (j == std::string::npos ? rest.size() : j) - i - 1);
            exact = lora_name_suffix_token(tok);
            i = j == std::string::npos ? rest.size() : j;
        }
        if (exact) return path_utf8(e.path());
    }
    return resolve_one(dir, prefix + "-", ext);
}

// The five gguf paths a generation needs. Resolve by the naming convention (--model / download_models.py)
// or set explicitly (CLI --tok/--dit/... overrides). resolve() globs <models_dir> by prefix+suffix so the
// size label (1.5B/0.5B) and exact encoder name aren't hardcoded.
struct ModelPaths {
    std::string tok;     // t5gemma-b-b-ul2-v1.0-vocab.gguf
    std::string t5;      // t5gemma-b-b-ul2-encoder-0.3B-v1.0-F32.gguf  (shared)
    std::string cond;    // stable-audio-3-<variant>-conditioner-v1.0-F32.gguf  (empty => read from t5)
    std::string dit;     // stable-audio-3-<variant>-dit-*-<ENC>.gguf
    std::string same;    // stable-audio-3-<variant>-same-*-<ENC>.gguf

    // variant in {medium, small-music, small-sfx}; encoding in {f16, f32, q4_k_m, q5_k_m, q5_k, q8_0}. Returns false
    // + a message in `err` if a required file is missing (so the caller can surface a friendly hint).
    static bool resolve(const std::string& models_dir, const std::string& variant,
                        const std::string& encoding, ModelPaths& out, std::string& err);

    // As above, but also picks the text encoder's encoding. `text_encoding` empty => auto
    // (see text_encoder_auto_priority). The encoder is published separately from the DiT/SAME
    // because the useful combination is a quantized DiT with an F16 encoder.
    static bool resolve(const std::string& models_dir, const std::string& variant,
                        const std::string& encoding, const std::string& text_encoding,
                        ModelPaths& out, std::string& err);

    // As above, and resolves the autoencoder on ITS own axis too. `ae_encoding` empty => auto
    // (see autoencoder_auto_priority).
    //
    // SAME used to ride on `encoding` alongside the DiT, so --encoding q4_k_m silently took the
    // autoencoder to Q4_K/Q6_K with it. That is the one net you least want quantized: it is the
    // last thing the audio passes through, so whatever it adds reaches the output unmasked, and
    // on the audio2audio paths the signal crosses it twice per iteration. It is also the cheap
    // one to keep -- SAME-S is 413 MB at F32 against 72 MB at Q4_K_M, beside a DiT that dominates
    // the footprint either way.
    //
    // Quantized autoencoders stay available. They just have to be ASKED for now, rather than
    // arriving as a side effect of the DiT's tier.
    static bool resolve(const std::string& models_dir, const std::string& variant,
                        const std::string& encoding, const std::string& text_encoding,
                        const std::string& ae_encoding, ModelPaths& out, std::string& err,
                        const std::string& dit_override = "");
};

// True if the DiT's projection weights are stored as a quantized type. Checked on a weight
// the adapters actually target, since norms/biases stay F32 in every encoding.
inline bool dit_base_is_quantized(const GgufModel& dit) {
    for (auto& kv : dit.tensors) {
        const std::string& n = kv.first;
        if (n.size() >= 7 && n.compare(n.size()-7, 7, ".weight") == 0 && kv.second->ne[1] > 1)
            if (ggml_is_quantized(kv.second->type)) return true;
    }
    return false;
}

// Which text-encoder encoding to take when the caller did not name one. F16 is measurably
// equivalent to F32 for this encoder -- max |err| 1.8e-6 on the cross-attention conditioning, and
// generated audio is often bit-identical -- so preferring it is a size win (1074 -> 537 MiB), not a
// fidelity substitution. Quantized tiers ARE a real tradeoff and are never auto-selected; they are
// used only when asked for by name, or when nothing else is present.
inline const std::vector<std::string>& text_encoder_auto_priority() {
    static const std::vector<std::string> v = {"F16", "F32"};
    return v;
}

// Which autoencoder encoding to take when the caller did not name one. F32 leads because it is
// the reference precision this project is checked against, and because SAME is where precision
// is worth the bytes: it is the last net the audio crosses, so anything it adds lands in the
// output unmasked, and continuation/transform push the signal through it twice per iteration.
//
// Unlike the text encoder, F16 here is a real (if small) substitution rather than a free size
// win, so it is second rather than first -- but it is still auto-selected, because 1626 MiB is a
// lot to insist on for SAME-L when F16 is a good deal closer to F32 than any quantized tier is.
// Quantized tiers are never auto-selected; see resolve_autoencoder.
inline const std::vector<std::string>& autoencoder_auto_priority() {
    static const std::vector<std::string> v = {"F32", "F16"};
    return v;
}

// Resolve the autoencoder, on its own axis from the DiT.
//
//   1. an explicit request resolves EXACTLY, like --encoding does, including a quantized tier;
//   2. otherwise take the first of autoencoder_auto_priority() that exists;
//   3. otherwise fall back to whatever encoding the DiT resolved at, and SAY SO.
//
// Step 3 keeps every existing install working -- `download_models.py --encoding q4_k_m` fetched a
// quantized SAME and nothing else, so refusing here would break that set outright. What changes is
// that it is no longer silent: the one case this whole axis exists to surface is a quantized
// autoencoder nobody asked for, so it warns and names the flag that pins it.
inline std::string resolve_autoencoder(const std::string& md, const std::string& variant,
                                       const std::string& ae_encoding,
                                       const std::string& dit_enc_suffix, std::string& err) {
    const std::string prefix = "stable-audio-3-" + variant + "-same-";
    auto present = [&](const std::string& enc) {
        return resolve_one(md, prefix, "-" + enc + ".gguf");
    };
    auto available = [&]() {
        std::string alt;
        for (const std::string& e : encoding_labels())
            if (!present(e).empty()) alt += (alt.empty() ? "" : ", ") + e;
        return alt;
    };

    if (!ae_encoding.empty()) {
        const std::string ENC = encoding_suffix(ae_encoding);
        if (ENC.empty()) {
            err += (err.empty() ? "" : "; ") +
                   ("unknown autoencoder encoding '" + ae_encoding +
                    "' (expected f16|f32|q4_k_m|q5_k_m|q5_k|q8_0)");
            return "";
        }
        std::string p = present(ENC);
        if (p.empty()) {
            std::string msg = "no autoencoder (" + prefix + "*-" + ENC + ".gguf)";
            const std::string alt = available();
            if (!alt.empty()) msg += " [available: " + alt + "]";
            err += (err.empty() ? "" : "; ") + msg;
        }
        return p;
    }

    for (const std::string& enc : autoencoder_auto_priority()) {
        std::string p = present(enc);
        if (!p.empty()) return p;
    }

    std::string p = present(dit_enc_suffix);
    if (!p.empty()) {
        std::fprintf(stderr,
                     "warning: no F32/F16 autoencoder in %s/, falling back to the DiT's %s tier. "
                     "A quantized autoencoder is the last net the audio crosses and audio2audio "
                     "crosses it twice per iteration; fetch one with "
                     "`python tools/download_models.py --variant %s --ae-encoding f32` "
                     "or pin this one explicitly to silence this.\n",
                     md.c_str(), dit_enc_suffix.c_str(), variant.c_str());
        return p;
    }

    std::string msg = "no autoencoder (" + prefix + "*.gguf)";
    const std::string alt = available();
    if (!alt.empty()) msg += " [available: " + alt + "]";
    err += (err.empty() ? "" : "; ") + msg;
    return "";
}

// Resolve the shared T5Gemma text encoder. Named `t5gemma-b-b-ul2-encoder-<size>-<ver>-<ENC>.gguf`,
// but historically published only as F32 and matched by bare prefix -- so an installation may hold a
// file whose name carries no encoding this build knows. The order here keeps every one of those
// working:
//   1. an explicit request resolves EXACTLY, like --encoding does, or fails saying what is present;
//   2. otherwise take the first of text_encoder_auto_priority() that exists;
//   3. otherwise fall back to the bare-prefix glob, which is what older single-file installs hit.
// Step 3 still refuses an ambiguous match rather than picking whichever the directory yielded first.
inline std::string resolve_text_encoder(const std::string& md, const std::string& text_encoding,
                                        std::string& err) {
    const std::string prefix = "t5gemma-b-b-ul2-encoder-";
    auto present = [&](const std::string& enc) {
        return resolve_one(md, prefix, "-" + enc + ".gguf");
    };
    auto available = [&]() {
        std::string alt;
        for (const std::string& e : encoding_labels())
            if (!present(e).empty()) alt += (alt.empty() ? "" : ", ") + e;
        return alt;
    };

    if (!text_encoding.empty()) {
        const std::string ENC = encoding_suffix(text_encoding);
        if (ENC.empty()) {
            err += (err.empty() ? "" : "; ") +
                   ("unknown text-encoder encoding '" + text_encoding + "'");
            return "";
        }
        std::string p = present(ENC);
        if (p.empty()) {
            std::string msg = "no text encoder (" + prefix + "*-" + ENC + ".gguf)";
            const std::string alt = available();
            if (!alt.empty()) msg += " [available: " + alt + "]";
            err += (err.empty() ? "" : "; ") + msg;
        }
        return p;
    }

    for (const std::string& enc : text_encoder_auto_priority()) {
        std::string p = present(enc);
        if (!p.empty()) return p;
    }

    bool ambiguous = false;
    std::string p = resolve_one(md, prefix, ".gguf", &ambiguous);
    if (p.empty())
        err += (err.empty() ? "" : "; ") + ("no text encoder (" + prefix + "*.gguf)");
    else if (ambiguous)
        err += (err.empty() ? "" : "; ") +
               ("multiple files match " + prefix + "*.gguf and none is a known encoding; "
                "remove the ones you do not want");
    return p;
}

inline bool ModelPaths::resolve(const std::string& md, const std::string& variant,
                                const std::string& encoding, ModelPaths& out, std::string& err) {
    return resolve(md, variant, encoding, "", "", out, err);
}

inline bool ModelPaths::resolve(const std::string& md, const std::string& variant,
                                const std::string& encoding, const std::string& text_encoding,
                                ModelPaths& out, std::string& err) {
    return resolve(md, variant, encoding, text_encoding, "", out, err);
}

inline bool ModelPaths::resolve(const std::string& md, const std::string& variant,
                                const std::string& encoding, const std::string& text_encoding,
                                const std::string& ae_encoding, ModelPaths& out, std::string& err,
                                const std::string& dit_override) {
    // The requested encoding is resolved EXACTLY: this project's whole point is numeric parity,
    // so silently substituting a different precision than the caller asked for is not acceptable.
    // A missing file is an error naming what was looked for and what else is present.
    const std::string ENC = encoding_suffix(encoding);
    if (ENC.empty()) {
        err = "unknown --encoding '" + encoding + "' (expected f16|f32|q4_k_m|q5_k_m|q5_k|q8_0)";
        return false;
    }
    auto one = [&](const std::string& prefix, const std::string& suffix, const char* what) {
        bool ambiguous = false;
        std::string p = resolve_one(md, prefix, suffix, &ambiguous);
        if (p.empty())
            err += (err.empty() ? "" : "; ") + ("no " + std::string(what) + " (" + prefix + "*" + suffix + ")");
        else if (ambiguous)
            err += (err.empty() ? "" : "; ") +
                   ("multiple files match " + prefix + "*" + suffix + " for the " + what +
                    "; remove the ones you do not want");
        return p;
    };
    // Report which other encodings DO exist, so "no DiT (...-Q4_KM.gguf)" is actionable.
    auto alternatives = [&](const std::string& prefix) {
        std::string alt;
        for (const std::string& e : encoding_labels()) {
            if (e == ENC) continue;
            if (!resolve_one(md, prefix, "-" + e + ".gguf").empty())
                alt += (alt.empty() ? "" : ", ") + e;
        }
        return alt;
    };
    out.tok  = one("t5gemma-b-b-ul2-v1.0-vocab",             ".gguf",            "tokenizer");
    out.t5   = resolve_text_encoder(md, text_encoding, err);
    out.cond = one("stable-audio-3-" + variant + "-conditioner-", ".gguf",       "conditioner");
    const std::string dit_pre  = "stable-audio-3-" + variant + "-dit-";
    // Training supplies its distinct base DiT; shared components must not require
    // an unrelated inference DiT at the same quantization tier to be installed.
    out.dit  = dit_override.empty() ? one(dit_pre, "-" + ENC + ".gguf", "DiT") : dit_override;
    out.same = resolve_autoencoder(md, variant, ae_encoding, ENC, err);
    if (!err.empty()) {
        // The --encoding hint belongs only to a DiT miss now. The text encoder and the autoencoder
        // each resolve on their own axis (--t5-encoding, --ae-encoding), so pointing either of
        // those failures at --encoding would name the one flag that cannot fix it.
        if (out.dit.empty()) {
            std::string alt = alternatives(dit_pre);
            if (!alt.empty()) err += " [available for this variant: " + alt + " — pass --encoding for one of those]";
        }
        err += " in " + md + "/ (run: python tools/download_models.py --variant " + variant + ")";
    }
    return err.empty();
}

// Progress tick passed to GenParams::on_progress. `fraction` is a ready-to-use overall [0,1] (UIs do
// fraction*100) so a consumer needs no knowledge of the internal stages; step/total/stage give detail.
// Curve mirrors gary's poll_status: init encoding spans 0..0.1 when present, sampling spans up to
// 0.9, decode 0.9..1.0, then a final "done" at 1.0.
struct Progress {
    const char* stage;   // "encoding" | "sampling" | "decoding" | "done"
    int   step;          // completed units in this stage
    int   total;         // total units in this stage
    float fraction;      // overall progress in [0,1]
};

inline void throw_if_cancelled(const std::function<bool()>& should_cancel) {
    if (should_cancel && should_cancel())
        throw std::runtime_error("generation cancelled");
}

// torch-cuda noise's default grid cap: the DGX Spark (GB10, 48 SMs x 6 blocks) that serves
// gary4juce's remote SA3. Found from that backend's own output (docs/TORCH_PARITY.md).
inline constexpr uint32_t kDefaultRngCudaBlocks = 288;

// One generation request. Defaults reproduce the CLI's text2music defaults.
struct GenParams {
    std::string prompt;
    int      frames = 128;             // output length in latent frames (EVEN for SAME-S); 128 ~= 12 s
    int      steps  = 8;
    uint64_t seed   = 0;
    // Noise source. "torch-cuda" (the default) draws what stable_audio_3 draws on a CUDA GPU for the
    // same seed (sa3::TorchCudaRandn), in the same order: the initial latent, the fixed-prefix noise,
    // then one randn_like per step. It is computed on the host, so every backend gets the same
    // noise. rng_cuda_blocks is the matched GPU's grid cap, which only matters once a latent holds
    // more than 256 * cap values (0 = uncapped); the default is the DGX Spark serving gary4juce's
    // remote SA3, so a local run of a seed reproduces that backend's clip. "mt19937" is sa3.cpp's
    // own older noise.
    std::string rng = "torch-cuda";
    uint32_t rng_cuda_blocks = kDefaultRngCudaBlocks;

    // audio2audio / inpaint (optional). init_audio is planar [init_n_samp, init_n_ch] at any rate —
    // generate() resamples to the model's 44.1 kHz if init_sample_rate differs (the caller just passes
    // the source rate; cf. the official preprocess_audio). empty => text2music.
    std::vector<float> init_audio;
    int   init_n_samp = 0, init_n_ch = 0;
    int   init_sample_rate = 44100;    // source rate of init_audio; != 44100 => resampled in generate()
    float init_noise_level = 0.85f;    // sigma_max for a2a (1.0 == text2music)
    float inpaint_start = -1.0f;       // inpaint region in seconds; needs init_audio + a local-cond DiT
    float inpaint_end   = -1.0f;       // also the TOTAL output duration (a short clip can extend)
    // In addition to local inpaint conditioning, pin the source prefix on a
    // fixed clean/noise trajectory throughout sampling. This is
    // latent-prefix continuation, not output source splicing.
    bool fixed_prefix = false;

    // Adapters applied (in order) for THIS request, then reset. Paths are full gguf paths
    // (the CLI/server resolve names -> paths before building GenParams).
    std::vector<LoraSpec> loras;

    // LoRA strength automation (see sa3::DitEnv). Breakpoints (seconds on the OUTPUT timeline,
    // amount), linear between them and held flat past either end; points that share a time are a
    // jump, in the order given (see envelope_amount). `amount` multiplies every DiT adapter's
    // strength above, so with strength 1.0 it reads as the strength itself. Empty = the ordinary
    // constant-strength run. Needs the functional adapter path ('lora'/'dora-rows').
    std::vector<std::pair<float, float>> lora_envelope;
    // How the envelope is applied. "velocity": separate base and adapted forward passes, their
    // velocities mixed per frame (two passes per step; no leak within a pass). "layer": one pass,
    // every adapted layer mixed per token (self-attention carries the adapter across the timeline).
    std::string lora_envelope_mode = "velocity";

    // Automation lanes (velocity mode). Each lane is its own DiT pass per step: the shared `loras`
    // above (DiT ones) followed by the lane's own, conditioned on the lane's prompt (empty = the
    // request's). The step velocity is v_base + Σ_k e_k(t)·(v_k − v_base), where v_base runs the
    // shared adapters alone. A lane's chain is built at its envelope's peak, so `amount` reads as a
    // strength multiplier exactly as in lora_envelope. A non-empty lora_envelope with no lanes is
    // the one-lane case: every DiT adapter in `loras` moves together on that curve.
    struct LoraLane {
        std::vector<LoraSpec> loras;                       // DiT adapters
        std::vector<std::pair<float, float>> envelope;      // (seconds, amount) breakpoints
        std::string prompt;
    };
    std::vector<LoraLane> lora_lanes;
    // Lane isolation (lanes only, experimental): while the step's sigma is above
    // lane_isolation_until, self-attention between frames i and j is biased by
    // -lane_isolation * Σ_k |e_k(i) - e_k(j)|, the distance between their lane mixes, so frames
    // mostly hear frames in the same phase while the structure forms; later steps attend fully and
    // stitch the phases together. Memory tokens stay unbiased. 0 = off (the plain graph).
    float lane_isolation = 0.0f;
    float lane_isolation_until = 0.9f;
    // Shared structure (lanes only, experimental): while the step's sigma is above this, every lane
    // plays at its curve's average over the clip, so the arrangement forms from one consistent mix;
    // the drawn curves apply after. The opposite trade to isolation (continuity over separation),
    // so the isolation bias is off during these steps. 0 = off.
    float lane_average_until = 0.0f;

    // Sampling-schedule distribution shift — warps the linear t schedule. Mirrors the official
    // SA3 gradio selector {LogSNR, Flux, Full, None}; the 4 params' meaning is per-type (see
    // sa3::dist_shift_warp / dist_shift_defaults). The defaults below are the medium model's
    // LogSNR with rate=0, i.e. byte-identical to the previously-hardcoded schedule.
    std::string dist_shift = "LogSNR";   // "LogSNR" | "Flux" | "Full" | "None"
    // Auto follows the loaded DiT: ping-pong for the distilled models, Euler for the base models
    // (see sa3_dit_objective). Euler and DPM++ work on both; ping-pong on a base model is an error.
    sampling::Sampler sampler = sampling::Sampler::Auto;
    bool legacy_schedule = false;        // opt in to the former shift-then-scale C++ schedule
    // Optional rate-agnostic [-1, 1] control adapters (scalar or timeseries; see control_adapter.h).
    std::vector<sa3::control::ControlInput> controls;
    // Optional LatCH steering guides (Training-Free Guidance; [-1, 1] curve contract).
    struct LatchGuideSpec {
        std::string path;
        std::vector<float> values;   // normalized [-1, 1] (N=1 constant or arbitrary curve)
        float weight = 1.0f;
        float start_pct = 0.0f;
        float end_pct = 1.0f;
        std::string loss_override;   // empty -> use GGUF latch.loss_type
        bool raw_units = false;
    };
    std::vector<LatchGuideSpec> latch_guides;
    int   latch_frames = 0;          // the latent length the curves were made for; > 0: refuse any other
    float latch_rho = -1.0f;         // <0 = auto from first head's latch.default_gain (e.g. 512 for medium)
    float latch_mu  = -1.0f;         // <0 = auto from first head's latch.default_gain (0 = disabled)
    float latch_gamma = 0.3f;        // noise aug std at t=0
    int   latch_n_iter = 4;          // mean guidance iterations per step
    float latch_softclip = 0.0f;     // max relative step size (0 = off)
    float ds_p1 = 2000.0f;  // LogSNR:anchor_length  Flux:min_length  Full:base_shift
    float ds_p2 = -6.2f;    // LogSNR:anchor_logsnr  Flux:max_length  Full:max_shift
    float ds_p3 = 0.0f;     // LogSNR:rate           Flux:alpha_min   Full:min_length
    float ds_p4 = 2.0f;     // LogSNR:logsnr_end     Flux:alpha_max   Full:max_length

    // Schedule headroom (text2music only). Generate a (frames + duration_padding) canvas, condition
    // seconds_total + the dist-shift schedule on the REQUESTED length, then truncate back to frames.
    // Matches the official SA3 default (6.0). 0 lets the model "end" the piece (silence/fade tail);
    // >0 leaves room so the kept region has no ending — the basis for continuation / loop generation.
    float duration_padding_sec = 6.0f;
    // Leave the padded frames at the end of the canvas out of self-attention and of the guidance
    // projection, as stable_audio_3's generate() does when flash_attn is installed. Its LatCH-guided
    // path has no such mask, so keep this off to match a guided render.
    bool padding_mask = false;

    // Starting from a latent instead of audio (time-major [T][C], padded with encoded silence or
    // cropped to the canvas). The
    // length and conditioning stay those of a text render. Without `regenerate` it is re-noised to
    // init_noise_level; with it, those latent frames [from, to) are inpainted and the rest is conditioning.
    std::vector<float> latent_in;
    std::vector<std::pair<int, int>> regenerate;
    // Per-frame release for a re-noised latent: a frame follows its source, noised to the current sigma, until
    // sigma has fallen to its depth. One value per canvas frame.
    std::vector<float> hold_depth;
    // The noise schedule itself, steps + 1 values from the starting level down to 0. Empty: the model's own.
    std::vector<float> sigmas;
    bool decode = true;             // false: stop at the latent, GenResult::samples stays empty
    int target_n_samp = 0;          // optional exact final sample count; 0 = frames*4096
    // Optional conditioning/schedule length independent of the final crop.
    // Zero keeps the historical length resolution. Hosts that generate a
    // padded take then crop it should supply the actual conditioned seconds.
    float conditioning_seconds_total = 0.0f;
    // Extra hidden canvas for inpaint, beyond its mask_end. Kept separate from
    // the regenerated window so the caller can preserve a padded zero tail.
    float inpaint_padding_sec = 0.0f;

    // Classifier-free guidance (matches dit.py:479-619). cfg_scale==1.0 => a single conditioned pass
    // (no CFG, byte-identical to before). Otherwise each step also runs an UNconditioned pass (negative
    // prompt if given, else null) and guides. The knobs only bite when cfg_scale != 1.0.
    std::string negative_prompt;
    float cfg_scale        = 1.0f;    // guidance strength; 1.0 = off
    float cfg_rescale      = 0.0f;    // scale_phi: rescale the guided output toward the conditioned std
    float cfg_interval_min = 0.0f;    // only apply CFG when the step t is within [min, max]
    float cfg_interval_max = 1.0f;
    float apg_scale        = 1.0f;    // 1.0 = full APG (orthogonal), 0.0 = vanilla CFG, else blend
    float cfg_norm_threshold = 0.0f;  // >0 clamps the guidance-delta L2 norm

    // Long-audio SAME autoencoder tiling; 0 = monolithic (the sliding-window AE is already linear).
    int encode_chunk_size = 0;
    int encode_overlap    = 32;
    int decode_chunk_size = 0;
    int decode_overlap    = 32;

    // Output safety / optional latent experiments. Defaults mirror gary4local: leave latents alone,
    // normalize decoded audio to +2 dB peak, then catch hot LoRAs with a gentle -0.3 dB limiter.
    LoudnessParams loudness;

    // Continuation source splicing (inpaint + init audio only; see audio_post.h). Defaults mirror
    // gary4local and are ON: inpaint_start is read as "where the source ends", the mask is pulled
    // back into the source by mask_overlap, and after decode the source is pasted back over
    // everything up to that same point. Set enabled = false for the old, un-spliced behaviour.
    SpliceParams splice;

    // Residency for THIS request (see the header banner). Default true = resident (keep models loaded
    // for the next request — the right default when a server/lib is reused). Set false for frugal
    // early-free: fits long-form on small VRAM at the cost of a reload next request. The one-shot CLI
    // sets this false by default (it frees before exit anyway).
    bool keep_models = true;

    // Optional progress hook (transport-agnostic: a server can poll it or push SSE). Called on the
    // generate() thread, one tick per sampling step + decode; see Progress for the ready fraction.
    std::function<void(const Progress&)> on_progress;

    // Optional cooperative cancellation hook. It is checked between expensive ggml graph runs and
    // chunk boundaries; an in-flight backend graph still runs to its next safe return point.
    std::function<bool()> should_cancel;
};

// Automation inputs that can be checked without a model: an empty string when the request is
// usable, else the reason. Amounts above kMaxLaneAmount are rejected: a finite but huge amount
// overflows the velocity mix exactly like an infinite one and decodes to silence.
constexpr float kMaxLaneAmount = 100.0f;
constexpr size_t kMaxLanes = 8, kMaxEnvelopePoints = 256;

// Envelope points ordered by time only. Points that share a time keep the order given, so
// (t, 2), (t, 0) stays a drop at t; a pair sort would turn it into a dip followed by a ramp.
inline std::vector<std::pair<float, float>> sorted_envelope(std::vector<std::pair<float, float>> pts) {
    std::stable_sort(pts.begin(), pts.end(),
                     [](const std::pair<float, float>& a, const std::pair<float, float>& b) { return a.first < b.first; });
    return pts;
}

// The amount at time t of a sorted_envelope: linear between points, held flat past either end.
// Points that share a time are a jump: before it the curve heads to the first of them, from it on
// it starts at the last.
inline float envelope_amount(const std::vector<std::pair<float, float>>& pts, float t) {
    if (pts.empty()) return 0.0f;
    if (t < pts.front().first) return pts.front().second;
    for (size_t k = 1; k < pts.size(); k++)
        if (t < pts[k].first) {
            const float t0 = pts[k-1].first, t1 = pts[k].first;
            return pts[k-1].second + (t - t0) / (t1 - t0) * (pts[k].second - pts[k-1].second);
        }
    return pts.back().second;
}
// Why GenParams::sigmas cannot be used, or "" (also when it is empty, which keeps the model's own schedule).
inline std::string sigmas_error(const GenParams& p) {
    const std::vector<float>& s = p.sigmas;
    if (s.empty()) return "";
    const bool ok = s.size() == (size_t)p.steps + 1 && s.front() > 0.0f && s.front() <= 1.0f && s.back() == 0.0f &&
                    std::all_of(s.begin(), s.end(), [](float v) { return std::isfinite(v); }) &&
                    std::is_sorted(s.rbegin(), s.rend());
    return ok ? "" : "sigmas must be steps + 1 values that never rise and end at 0";
}
inline std::string lora_lanes_error(const GenParams& p) {
    auto points_error = [](const std::vector<std::pair<float, float>>& env, const char* what) -> std::string {
        if (env.size() > kMaxEnvelopePoints) return std::string(what) + ": at most 256 envelope points";
        for (auto& bp : env)
            if (!std::isfinite(bp.first) || !std::isfinite(bp.second) || bp.second < 0.0f || bp.second > kMaxLaneAmount)
                return std::string(what) + ": each point needs a finite time and an amount in [0, 100]";
        return "";
    };
    if (std::string e = points_error(p.lora_envelope, "lora envelope"); !e.empty()) return e;
    const bool automated = !p.lora_lanes.empty() || !p.lora_envelope.empty();
    if (p.lora_lanes.size() > kMaxLanes) return "lora lanes: at most 8 lanes";
    for (auto& ln : p.lora_lanes) {
        if (ln.envelope.empty()) return "lora lane: needs at least one envelope point";
        if (std::string e = points_error(ln.envelope, "lora lane"); !e.empty()) return e;
        for (const auto& ls : ln.loras) {
            if (!std::isfinite(ls.strength)) return "lora lane: adapter strengths must be finite";
            if (!ls.interval.valid()) return kLoraIntervalError;
            if (ls.interval.restricted()) return kLoraIntervalAutomationError;
        }
    }
    for (const auto& ls : p.loras) {
        if (!std::isfinite(ls.strength)) return "lora: adapter strengths must be finite";
        if (!ls.interval.valid()) return kLoraIntervalError;
        if (automated && ls.interval.restricted()) return kLoraIntervalAutomationError;
    }
    if (p.lora_envelope_mode != "velocity" && p.lora_envelope_mode != "layer")
        return "lora envelope: mode must be 'velocity' or 'layer'";
    if (!std::isfinite(p.lane_isolation) || p.lane_isolation < 0.0f)
        return "lane_isolation must be a finite number >= 0";
    if (!std::isfinite(p.lane_isolation_until) || !std::isfinite(p.lane_average_until))
        return "lane_isolation_until and lane_average_until must be finite";
    return "";
}

struct GenResult {
    std::vector<float> samples;        // planar [n_samp, n_ch]
    int n_samp = 0;
    int n_ch = 2;
    int sample_rate = 44100;
    LoudnessMeta loudness;
    SpliceMeta splice;
    int prefix_latent_tokens = 0;
    int latent_sample_size = 0;
    float conditioning_seconds_total = 0.0f;
    int conditioning_latent_frames = 0;
    sampling::Sampler sampler = sampling::Sampler::Auto;   // the one that ran, never Auto
    // The sampled latent before latent loudness, time-major [latent_sample_size][latent_channels]:
    // what stable_audio_3 hands to latents_sink.
    std::vector<float> latent;
    int latent_channels = 0;
};

// Options for the autoencoder used on its own (Pipeline::decode / encode). Tiling applies to SAME-L only.
struct CodecOpts {
    int chunk_size = 128;               // latent frames per tile; 0 = monolithic
    int overlap = 32;
    bool keep_models = false;
    std::function<bool()> should_cancel;
    std::function<void(const Progress&)> on_progress;
};

// Holds the loaded models for the life of the process. Move-only (owns the backend + buffers).
class Pipeline {
public:
    Pipeline() = default;
    ~Pipeline();
    Pipeline(Pipeline&&) noexcept;
    Pipeline& operator=(Pipeline&&) noexcept;
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    // Load all nets onto one shared backend. device selects it (nullptr/empty ->
    // GPU if available, else CPU; "cpu" forces CPU; SA3_DEVICE env is the fallback).
    // Throws std::runtime_error on a missing/!@#$ file. Idempotent guard: load() once per Pipeline.
    void load(const ModelPaths& paths, int cpu_threads = 0, const char* device = nullptr);
    bool loaded() const { return loaded_; }

    // Run one generation. At entry it (re)loads any net a prior frugal (keep_models=false) call freed,
    // so keep_models can vary per call. Applies params.loras over the base DiT for this call and resets
    // after, so consecutive calls may use different adapters. Serialize calls per Pipeline.
    GenResult generate(const GenParams& params);

    // The autoencoder alone: no text encoder, DiT, adapters or loudness processing.
    // decode: time-major [T][latent_channels()] -> planar audio [ch][n] at 44100 Hz.
    std::vector<float> decode(const std::vector<float>& latent, int T, const CodecOpts& opts, int& ch, int& n);
    // encode: planar audio [ch][n] (mono or stereo, any rate) -> time-major [T][latent_channels()].
    std::vector<float> encode(const std::vector<float>& planar, int ch, int n, int sample_rate, const CodecOpts& opts, int& T);
    int latent_channels() const { return sc_.latent; }

    // Cheap accessors a server/health-check wants.
    const SameConfig& same_config() const { return sc_; }
    const DitConfig&  dit_config()  const { return dc_; }

private:
    // Bake this request's autoencoder adapters into the live AE_, if they are not already in it.
    //
    // Called after EVERY AE load rather than once per request, because AE_ does not survive a
    // request the way DIT_ does: a frugal run frees it after the init encode and loads a clean one
    // again for the decode. Reloading is also how a changed adapter set gets a clean base, since
    // apply_loras merges in place and cannot be undone.
    void ensure_ae_loras(GgufModel& ae) {
        if (ae_applied_ == ae_loras_) return;
        if (!ae_applied_.empty()) {          // wrong set baked in -> reload a clean base
            ae.free();
            ae = load_gguf(paths_.same.c_str(), backend_);
            ae_applied_.clear();
        }
        if (ae_loras_.empty()) return;
        std::vector<LoraAdapter> adapters;
        for (auto& ls : ae_loras_)
            adapters.push_back(load_lora(ls.first.c_str(), ls.second, ae.backend));
        // Encoder- and decoder-targeted adapters touch disjoint tensors (ae.enc.* vs ae.dec.*),
        // so one pass covers both and the order between the two halves cannot matter.
        apply_loras(ae, adapters);
        ae_applied_ = ae_loras_;
        printf("lora: applied %zu autoencoder adapter(s) [merged]:\n", adapters.size());
        for (size_t i = 0; i < adapters.size(); i++)
            printf("  [%zu] %s  target=%s  strength=%.2f\n", i, ae_loras_[i].first.c_str(),
                   adapters[i].target.c_str(), ae_loras_[i].second);
    }

    struct CodecHooks {
        const std::function<bool()>& should_cancel;
        const std::function<void(const Progress&)>& on_progress;
        const std::function<void()>& release;       // frees what a failed or cancelled request must free
    };
    int same_flash_mode() const;
    std::vector<float> encode_frames(const float* planar, int stride, int enc_T, int chunk, int overlap, const CodecHooks& hooks);
    std::vector<float> decode_frames(const float* z, int T, int chunk, int overlap, const CodecHooks& hooks, int& n_ch, int& n_samp);

    bool loaded_ = false;
    bool nets_resident_ = false;       // are the heavy nets currently loaded? (false after a frugal gen)
    ModelPaths paths_;                 // kept so frugal mode can reload T5/DiT freed mid-request
    ggml_backend_t backend_ = nullptr;
    Tokenizer tok_;
    GgufModel TE_, DIT_, AE_;
    std::unique_ptr<GgufModel> CD_;    // per-variant conditioner sidecar, or null => use TE_
    std::vector<LoraSpec> dit_loras_;           // adapters currently applied to the live DiT
    bool dit_merged_ = false;                  // true => dit_loras_ were baked into DIT_ in place
    std::vector<LoraAdapter> dit_adapters_;    // kept resident for the functional path (graph reads A/B)
    FunctionalLora dit_functional_;            // graph-time adapters; empty unless the functional path is used
    // Automation lanes: one DiT pass each, [0] the base pass (shared adapters only). Kept across
    // resident requests like dit_loras_, keyed on each pass's chain.
    struct DitPass {
        std::vector<LoraSpec> chain;
        std::vector<LoraAdapter> adapters;
        FunctionalLora fl;
        DitPass() = default;
        DitPass(DitPass&&) = default;
        DitPass(const DitPass&) = delete;
    };
    std::vector<DitPass> dit_passes_;
    void free_dit_passes() { for (auto& p : dit_passes_) p.fl.free(); dit_passes_.clear(); }
    // Autoencoder adapters (lora.target = "decoder" | "encoder"). Always MERGED: same_encode /
    // same_decode fold W straight into mul_mat and nothing hands them adapter tensors, so there is
    // no functional path here the way dit_lin is one for the DiT. That suits the AE anyway -- it is
    // loaded and freed repeatedly within a request, and a merged adapter costs no resident memory
    // and no per-step work.
    //
    // `ae_applied_` records what is baked into the CURRENTLY RESIDENT AE_. It is deliberately not
    // the same thing as the request's adapter list: AE_ is freed and reloaded partway through a
    // frugal request (after the init encode, before the decode), and a reloaded base is clean, so
    // this has to be cleared on free and re-checked after every load rather than tracked per
    // request the way dit_loras_ is.
    std::vector<std::pair<std::string,float>> ae_loras_;    // what this request asked for
    std::vector<std::pair<std::string,float>> ae_applied_;  // what is baked into the live AE_
    T5GemmaConfig tc_{};
    DitConfig     dc_{};
    std::string   dit_objective_ = "rf_denoiser";
    SameConfig    sc_{};
};

// ---- Pipeline implementation (header-only) ----

inline void Pipeline::load(const ModelPaths& paths, int cpu_threads, const char* device) {
    if (loaded_) return;
    paths_ = paths;
    backend_ = make_backend(cpu_threads, device);
    tok_ = Tokenizer::load(paths_.tok.c_str());

    // Load each model ONE AT A TIME to read config, then free GPU memory immediately.
    // Peak VRAM during startup = max(model_size) ≈ 3.0 GB (DiT) — fits 4 GB.
    // The old code loaded ALL 4 models simultaneously (~5.8 GB), OOMing on small cards.
    TE_  = load_gguf(paths_.t5.c_str(),   backend_);
    tc_  = T5GemmaConfig::from(TE_);
    TE_.free();

    DIT_ = load_gguf(paths_.dit.c_str(),  backend_);
    dc_  = DitConfig::from(DIT_);
    dit_objective_ = sa3_dit_objective(DIT_);
    DIT_.free();

    AE_  = load_gguf(paths_.same.c_str(), backend_);
    sc_  = SameConfig::from(AE_);
    AE_.free();

    if (!paths_.cond.empty()) {
        CD_ = std::make_unique<GgufModel>(load_gguf(paths_.cond.c_str(), backend_));
        CD_->free();
    }

    nets_resident_ = false;   // no weight tensors resident — generate() loads per phase
    loaded_ = true;
}

inline Pipeline::~Pipeline() {
    free_dit_passes();                       // before the backend they were allocated on
    dit_functional_.free(); dit_adapters_.clear();
    TE_.free(); DIT_.free(); AE_.free();
    if (CD_) CD_->free();
    if (backend_) ggml_backend_free(backend_);
}

inline Pipeline::Pipeline(Pipeline&& o) noexcept { *this = std::move(o); }
inline Pipeline& Pipeline::operator=(Pipeline&& o) noexcept {
    if (this != &o) {
        loaded_ = o.loaded_; nets_resident_ = o.nets_resident_;
        paths_ = std::move(o.paths_); backend_ = o.backend_;
        tok_ = std::move(o.tok_); TE_ = std::move(o.TE_); DIT_ = std::move(o.DIT_); AE_ = std::move(o.AE_);
        CD_ = std::move(o.CD_); tc_ = o.tc_; dc_ = o.dc_; dit_objective_ = std::move(o.dit_objective_); sc_ = o.sc_;
        // adapter state: FunctionalLora is raw handles, so the source is reset rather than freed
        free_dit_passes(); dit_functional_.free();
        dit_loras_ = std::move(o.dit_loras_); dit_merged_ = o.dit_merged_;
        dit_adapters_ = std::move(o.dit_adapters_);
        dit_functional_ = o.dit_functional_; o.dit_functional_ = FunctionalLora{};
        dit_passes_ = std::move(o.dit_passes_); o.dit_passes_.clear();
        ae_loras_ = std::move(o.ae_loras_); ae_applied_ = std::move(o.ae_applied_);
        o.dit_merged_ = false;
        o.backend_ = nullptr; o.loaded_ = false; o.nets_resident_ = false;
    }
    return *this;
}

inline int Pipeline::same_flash_mode() const {
    int same_l_flash_mode = sc_.chunk ? 0 : nn::same_flash_attn_mode();
    if (same_l_flash_mode == 2) {
        const char* bn = ggml_backend_name(backend_);
        if (bn && (strstr(bn, "CUDA") || strstr(bn, "ROCm") || strstr(bn, "HIP"))) {
            fprintf(stderr, "[sa3] SA3_SAME_FLASH_ATTN=local is unsupported on %s; falling back to full\n", bn);
            same_l_flash_mode = 1;
        }
    }
    return same_l_flash_mode;
}

// Encodes `enc_T` latent frames from planar audio whose channels are `stride` samples apart; returns [enc_T][C].
// The autoencoder must be loaded. hooks.release() runs before a failure or cancellation is thrown.
inline std::vector<float> Pipeline::encode_frames(const float* planar, int stride, int enc_T, int encode_chunk_size,
                                                  int encode_overlap, const CodecHooks& hooks) {
    GgufModel& AE = AE_;
    const SameConfig& sc = sc_;
    const int ds = sc.patch_size * sc.output_seg;
    const int same_l_flash_mode = same_flash_mode();
    std::string backend_error;
    auto compute_checked = [&](ggml_backend_t backend, ggml_cgraph* graph, const char* what) {
        return graph_compute_checked(backend, graph, what, backend_error);
    };
    auto throw_backend_failure = [&]() {
        hooks.release();
        throw std::runtime_error(backend_error);
    };
    auto throw_cancelled_after_frugal_cleanup = [&]() {
        hooks.release();
        throw std::runtime_error("generation cancelled");
    };
    std::vector<float> z((size_t)sc.latent * enc_T);
    struct EncodeGraph {
        ggml_context* ctx = nullptr;
        ggml_cgraph* graph = nullptr;
        ggml_gallocr_t alloc = nullptr;
        ggml_tensor* audio = nullptr;
        ggml_tensor* pos = nullptr;
        ggml_tensor* mask = nullptr;
        ggml_tensor* pos2 = nullptr;
        ggml_tensor* mask2 = nullptr;
        ggml_tensor* z = nullptr;
        int T = 0, n_samp = 0, n_ch = 0, Nenc = 0, N2 = 0;
    };
    auto build_encode_graph = [&](int run_T) {
        EncodeGraph eg;
        eg.T = run_T;
        eg.n_samp = run_T * ds;
        eg.n_ch = sc.out_channels / sc.patch_size;
        eg.Nenc = run_T * sc.sub_chunk;
        eg.N2 = sc.chunk ? eg.Nenc + 2*sc.shift : 0;
        ggml_init_params encp = { (size_t)512*1024*1024, nullptr, true };
        eg.ctx = ggml_init(encp);
        eg.audio = ggml_new_tensor_2d(eg.ctx, GGML_TYPE_F32, eg.n_samp, eg.n_ch);
        eg.pos = ggml_new_tensor_1d(eg.ctx, GGML_TYPE_I32, eg.Nenc);
        eg.mask = sc.chunk ? ggml_new_tensor_2d(eg.ctx, GGML_TYPE_F32, eg.Nenc, eg.Nenc)
                : same_l_flash_mode == 1 ? ggml_new_tensor_4d(eg.ctx, GGML_TYPE_F16, eg.Nenc, eg.Nenc, 1, 1)
                : same_l_flash_mode == 2 ? ggml_new_tensor_3d(eg.ctx, GGML_TYPE_F16, 3*sc.sub_chunk, sc.sub_chunk, eg.Nenc/sc.sub_chunk)
                                         : ggml_new_tensor_3d(eg.ctx, GGML_TYPE_F32, 3*sc.sub_chunk, sc.sub_chunk, eg.Nenc/sc.sub_chunk);
        ggml_set_input(eg.audio); ggml_set_input(eg.pos); ggml_set_input(eg.mask);
        if (sc.chunk) {
            eg.pos2 = ggml_new_tensor_1d(eg.ctx, GGML_TYPE_I32, eg.N2);
            eg.mask2 = ggml_new_tensor_2d(eg.ctx, GGML_TYPE_F32, eg.N2, eg.N2);
            ggml_set_input(eg.pos2); ggml_set_input(eg.mask2);
        }
        eg.z = ggml_cont(eg.ctx, sa3::same_encode(eg.ctx, AE, eg.audio, sc, run_T, eg.pos, eg.mask, eg.pos2, eg.mask2).z);
        ggml_set_output(eg.z);
        eg.graph = ggml_new_graph_custom(eg.ctx, 32768, false);
        ggml_build_forward_expand(eg.graph, eg.z);
        eg.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(AE.backend));
        ggml_gallocr_alloc_graph(eg.alloc, eg.graph);
        return eg;
    };
    auto free_encode_graph = [&](EncodeGraph& eg) {
        if (eg.alloc) ggml_gallocr_free(eg.alloc);
        if (eg.ctx) ggml_free(eg.ctx);
        eg = EncodeGraph{};
    };
    auto run_encode_graph = [&](EncodeGraph& eg, const float* audio_src, std::vector<float>& out) {
        ggml_backend_tensor_set(eg.audio, audio_src, 0, (size_t)eg.n_samp*eg.n_ch*sizeof(float));
        set_positions(eg.pos, eg.Nenc);
        set_swa_bias(eg.mask, sc, eg.Nenc);
        if (sc.chunk) set_positions(eg.pos2, eg.N2);
        if (!compute_checked(AE.backend, eg.graph, "SAME encode")) return false;
        out.resize((size_t)sc.latent * eg.T);
        ggml_backend_tensor_get(eg.z, out.data(), 0, out.size()*sizeof(float));
        return true;
    };

    const bool chunk_path = encode_chunk_size > 0 && !sc.chunk;
    const bool can_chunk_encode = chunk_path && enc_T >= encode_chunk_size;
    if (encode_chunk_size > 0 && sc.chunk)
        fprintf(stderr, "warning: outer chunked encode is only enabled for SAME-L; using monolithic SAME-S encode\n");

    if (hooks.on_progress) hooks.on_progress({"encoding", 0, 1, 0.02f});
    if (!can_chunk_encode) {
        throw_if_cancelled(hooks.should_cancel);
        EncodeGraph eg = build_encode_graph(enc_T);
        // The canvas is planar with a stride of T frames; a shorter encode needs its own.
        std::vector<float> compact;
        const float* enc_src = planar;
        if (stride != eg.n_samp) {
            compact.resize((size_t)eg.n_samp * eg.n_ch);
            for (int c = 0; c < eg.n_ch; c++)
                memcpy(&compact[(size_t)c*eg.n_samp], planar + (size_t)c*stride,
                       (size_t)eg.n_samp*sizeof(float));
            enc_src = compact.data();
        }
        std::vector<float> zenc;
        const bool encoded = run_encode_graph(eg, enc_src, zenc);
        free_encode_graph(eg);
        if (!encoded) throw_backend_failure();
        std::copy(zenc.begin(), zenc.end(), z.begin());
        throw_if_cancelled(hooks.should_cancel);
        if (hooks.on_progress) hooks.on_progress({"encoding", 1, 1, 0.1f});
    } else {
        // Mirrors stable_audio_3.models.autoencoders encode_audio/decode_audio chunk stitching:
        // final chunk is anchored to the end; inner chunk edges drop half the overlap.
        const std::vector<ChunkTile> tiles = plan_chunks(enc_T, encode_chunk_size, encode_overlap);
        fprintf(stderr, "[sa3] chunked SAME-L encode: %zu chunks, size=%d overlap=%d\n",
                tiles.size(), encode_chunk_size, encode_overlap);

        EncodeGraph eg = build_encode_graph(encode_chunk_size);
        std::vector<float> audio_chunk((size_t)eg.n_samp * eg.n_ch);
        std::vector<float> zchunk;
        bool cancelled = false;
        for (size_t i = 0; i < tiles.size(); i++) {
            if (hooks.should_cancel && hooks.should_cancel()) { cancelled = true; break; }
            const ChunkTile& tl = tiles[i];   // encode is native latent-frame: no stride scaling
            const int sample_st = tl.src * ds;
            for (int c = 0; c < eg.n_ch; c++)
                memcpy(&audio_chunk[(size_t)c*eg.n_samp],
                       planar + (size_t)c*stride + sample_st,
                       (size_t)eg.n_samp*sizeof(float));
            if (!run_encode_graph(eg, audio_chunk.data(), zchunk)) break;

            const int target_start = tl.out + tl.left;
            const int copy_count = tl.right - tl.left;
            for (int t = 0; t < copy_count; t++)
                memcpy(&z[(size_t)(target_start + t)*sc.latent],
                       &zchunk[(size_t)(tl.left + t)*sc.latent],
                       (size_t)sc.latent*sizeof(float));
            if (hooks.on_progress)
                hooks.on_progress({"encoding", (int)(i+1), (int)tiles.size(),
                                    0.02f + 0.08f * (float)(i+1) / (float)tiles.size()});
            if (hooks.should_cancel && hooks.should_cancel()) { cancelled = true; break; }
        }
        free_encode_graph(eg);
        if (!backend_error.empty())
            throw_backend_failure();
        if (cancelled)
            throw_cancelled_after_frugal_cleanup();
    }
    return z;
}

// Decodes a time-major [T][C] latent to planar audio. The autoencoder must be loaded.
inline std::vector<float> Pipeline::decode_frames(const float* z, int T, int decode_chunk_size, int decode_overlap,
                                                  const CodecHooks& hooks, int& n_ch, int& n_samp) {
    GgufModel& AE = AE_;
    const SameConfig& sc = sc_;
    const int ds = sc.patch_size * sc.output_seg;
    const int same_l_flash_mode = same_flash_mode();
    std::string backend_error;
    auto compute_checked = [&](ggml_backend_t backend, ggml_cgraph* graph, const char* what) {
        return graph_compute_checked(backend, graph, what, backend_error);
    };
    auto throw_backend_failure = [&]() {
        hooks.release();
        throw std::runtime_error(backend_error);
    };
    auto throw_cancelled_after_frugal_cleanup = [&]() {
        hooks.release();
        throw std::runtime_error("generation cancelled");
    };
    const bool prof = profile_enabled();
    const double t_dec_total = wall_time_s();
    double dec_build = 0.0, dec_alloc = 0.0, dec_upload = 0.0, dec_compute = 0.0, dec_download = 0.0;

    struct DecodeGraph {
        int T = 0, Ndec = 0, N2 = 0, n_samp = 0, n_ch = 0;
        ggml_context* ctx = nullptr;
        ggml_tensor* z = nullptr;
        ggml_tensor* pos = nullptr;
        ggml_tensor* mask = nullptr;
        ggml_tensor* pos2 = nullptr;
        ggml_tensor* mask2 = nullptr;
        ggml_tensor* audio = nullptr;
        ggml_cgraph* graph = nullptr;
        ggml_gallocr_t alloc = nullptr;
    };
    auto build_decode_graph = [&](int run_T) {
        DecodeGraph dg;
        dg.T = run_T;
        dg.Ndec = run_T * sc.sub_chunk;
        dg.N2 = sc.chunk ? dg.Ndec + 2*sc.shift : 0;
        double ts = wall_time_s();
        ggml_init_params eip = { (size_t)512*1024*1024, nullptr, true };
        dg.ctx = ggml_init(eip);
        dg.z = ggml_new_tensor_2d(dg.ctx, GGML_TYPE_F32, sc.latent, run_T);
        dg.pos = ggml_new_tensor_1d(dg.ctx, GGML_TYPE_I32, dg.Ndec);
        dg.mask = sc.chunk ? ggml_new_tensor_2d(dg.ctx, GGML_TYPE_F32, dg.Ndec, dg.Ndec)
                : same_l_flash_mode == 1 ? ggml_new_tensor_4d(dg.ctx, GGML_TYPE_F16, dg.Ndec, dg.Ndec, 1, 1)
                : same_l_flash_mode == 2 ? ggml_new_tensor_3d(dg.ctx, GGML_TYPE_F16, 3*sc.sub_chunk, sc.sub_chunk, dg.Ndec/sc.sub_chunk)
                                         : ggml_new_tensor_3d(dg.ctx, GGML_TYPE_F32, 3*sc.sub_chunk, sc.sub_chunk, dg.Ndec/sc.sub_chunk);
        ggml_set_input(dg.z); ggml_set_input(dg.pos); ggml_set_input(dg.mask);
        if (sc.chunk) {
            dg.pos2  = ggml_new_tensor_1d(dg.ctx, GGML_TYPE_I32, dg.N2);
            dg.mask2 = ggml_new_tensor_2d(dg.ctx, GGML_TYPE_F32, dg.N2, dg.N2);
            ggml_set_input(dg.pos2); ggml_set_input(dg.mask2);
        }
        dg.audio = ggml_cont(dg.ctx, sa3::same_decode(dg.ctx, AE, dg.z, sc, run_T, dg.pos, dg.mask, dg.pos2, dg.mask2).audio);
        ggml_set_output(dg.audio);
        dg.graph = ggml_new_graph_custom(dg.ctx, 32768, false);
        ggml_build_forward_expand(dg.graph, dg.audio);
        dec_build += wall_time_s() - ts;
        ts = wall_time_s();
        dg.alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(AE.backend));
        ggml_gallocr_alloc_graph(dg.alloc, dg.graph);
        dec_alloc += wall_time_s() - ts;
        dg.n_samp = (int)dg.audio->ne[0];
        dg.n_ch = (int)dg.audio->ne[1];
        return dg;
    };
    auto free_decode_graph = [&](DecodeGraph& dg) {
        ggml_gallocr_free(dg.alloc);
        ggml_free(dg.ctx);
        dg = DecodeGraph{};
    };
    auto run_decode_graph = [&](DecodeGraph& dg, const float* z_src, std::vector<float>& out) {
        double ts = wall_time_s();
        ggml_backend_tensor_set(dg.z, z_src, 0, (size_t)sc.latent*dg.T*sizeof(float));
        set_positions(dg.pos, dg.Ndec);
        set_swa_bias(dg.mask, sc, dg.Ndec);
        if (sc.chunk) set_positions(dg.pos2, dg.N2);
        dec_upload += wall_time_s() - ts;
        ts = wall_time_s();
        if (!compute_checked(AE.backend, dg.graph, "SAME decode")) return false;
        dec_compute += wall_time_s() - ts;
        ts = wall_time_s();
        out.resize((size_t)dg.n_samp*dg.n_ch);
        ggml_backend_tensor_get(dg.audio, out.data(), 0, out.size()*sizeof(float));
        dec_download += wall_time_s() - ts;
        return true;
    };

    const bool can_chunk_decode = decode_chunk_size > 0 && !sc.chunk && T >= decode_chunk_size;
    if (decode_chunk_size > 0 && sc.chunk)
        fprintf(stderr, "warning: outer --chunked-decode is only enabled for SAME-L; using monolithic SAME-S decode\n");

    n_ch = sc.out_channels / sc.patch_size;
    n_samp = T * sc.patch_size * sc.output_seg;
    std::vector<float> ab((size_t)n_samp*n_ch, 0.0f);
    if (hooks.on_progress) hooks.on_progress({"decoding", 0, 1, 0.9f});   // decode spans 0.9..1.0
    if (!can_chunk_decode) {
        throw_if_cancelled(hooks.should_cancel);
        DecodeGraph dg = build_decode_graph(T);
        const bool decoded = run_decode_graph(dg, z, ab);
        free_decode_graph(dg);
        if (!decoded) throw_backend_failure();
        if (hooks.on_progress) hooks.on_progress({"decoding", 1, 1, 0.95f});  // match chunked path
        if (hooks.should_cancel && hooks.should_cancel())
            throw_cancelled_after_frugal_cleanup();
    } else {
        const std::vector<ChunkTile> tiles = plan_chunks(T, decode_chunk_size, decode_overlap);
        fprintf(stderr, "[sa3] chunked SAME-L decode: %zu chunks, size=%d overlap=%d\n",
                tiles.size(), decode_chunk_size, decode_overlap);
        DecodeGraph dg = build_decode_graph(decode_chunk_size);
        std::vector<float> zchunk((size_t)sc.latent * decode_chunk_size);
        std::vector<float> chunk_audio;
        const int chunk_samples = decode_chunk_size * ds;
        bool cancelled = false;
        for (size_t i = 0; i < tiles.size(); i++) {
            if (hooks.should_cancel && hooks.should_cancel()) { cancelled = true; break; }
            const ChunkTile& tl = tiles[i];   // decode stitches in samples: scale the plan by ds
            for (int t = 0; t < decode_chunk_size; t++)
                memcpy(&zchunk[(size_t)t*sc.latent], z + (size_t)(tl.src + t)*sc.latent, sc.latent*sizeof(float));
            if (!run_decode_graph(dg, zchunk.data(), chunk_audio)) break;
            if (hooks.on_progress)
                hooks.on_progress({"decoding", (int)(i+1), (int)tiles.size(),
                                    0.9f + 0.1f * (float)(i+1) / (float)tiles.size()});
            const int target_start = (tl.out + tl.left) * ds;
            const int copy_count = (tl.right - tl.left) * ds;
            for (int c = 0; c < n_ch; c++)
                memcpy(&ab[(size_t)c*n_samp + target_start],
                       &chunk_audio[(size_t)c*chunk_samples + tl.left * ds],
                       (size_t)copy_count*sizeof(float));
            if (hooks.should_cancel && hooks.should_cancel()) { cancelled = true; break; }
        }
        free_decode_graph(dg);
        if (!backend_error.empty())
            throw_backend_failure();
        if (cancelled)
            throw_cancelled_after_frugal_cleanup();
    }
    profile_log(prof, "dec_build", dec_build);
    profile_log(prof, "dec_alloc", dec_alloc);
    profile_log(prof, "dec_upload", dec_upload);
    profile_log(prof, "dec_compute", dec_compute);
    profile_log(prof, "dec_download", dec_download);
    profile_log(prof, "dec_total", wall_time_s() - t_dec_total);
    return ab;
}

inline std::vector<float> Pipeline::decode(const std::vector<float>& latent, int T, const CodecOpts& opts, int& ch, int& n) {
    if (!loaded_) throw std::runtime_error("decode: models are not loaded");
    if (T <= 0 || latent.size() != (size_t)T * sc_.latent) throw std::invalid_argument("decode: latent size does not match its frame count");
    if (opts.chunk_size < 0 || opts.overlap < 0 || (opts.chunk_size > 0 && opts.overlap >= opts.chunk_size))
        throw std::invalid_argument("invalid decode_chunk_size/decode_overlap");
    const int ds = sc_.patch_size * sc_.output_seg;
    if (T >= std::numeric_limits<int>::max() / ds) throw std::invalid_argument("decode: latent is too long");
    throw_if_cancelled(opts.should_cancel);
    ae_loras_.clear();
    if (!AE_.ctx) AE_ = load_gguf(paths_.same.c_str(), backend_);
    ensure_ae_loras(AE_);
    const std::function<void()> release = [this, &opts]() {
        if (!opts.keep_models) { AE_.free(); ae_applied_.clear(); }
    };
    // SAME-S decodes an even number of frames: repeat the last one, then drop its samples.
    const bool odd = sc_.chunk && T % 2 != 0;
    std::vector<float> even;
    if (odd) {
        even.reserve(latent.size() + sc_.latent);
        even = latent;
        even.insert(even.end(), latent.end() - sc_.latent, latent.end());
    }
    std::vector<float> audio = decode_frames(odd ? even.data() : latent.data(), T + odd, opts.chunk_size, opts.overlap,
                                             {opts.should_cancel, opts.on_progress, release}, ch, n);
    release();
    if (odd) {
        const int padded = n;
        n = T * ds;
        for (int c = 1; c < ch; ++c) std::copy_n(audio.begin() + (ptrdiff_t)c * padded, n, audio.begin() + (ptrdiff_t)c * n);
        audio.resize((size_t)ch * n);
    }
    return audio;
}

inline std::vector<float> Pipeline::encode(const std::vector<float>& planar, int ch, int n, int sample_rate,
                                           const CodecOpts& opts, int& T) {
    if (!loaded_) throw std::runtime_error("encode: models are not loaded");
    if (n <= 0 || (ch != 1 && ch != 2) || planar.size() != (size_t)ch * n || sample_rate <= 0)
        throw std::invalid_argument("encode: audio must be mono or stereo and not empty");
    if (opts.chunk_size < 0 || opts.overlap < 0 || (opts.chunk_size > 0 && opts.overlap >= opts.chunk_size))
        throw std::invalid_argument("invalid encode_chunk_size/encode_overlap");
    throw_if_cancelled(opts.should_cancel);

    std::vector<float> resampled;
    const std::vector<float>* src = &planar;
    if (sample_rate != 44100) {
        int out_n = 0;
        resampled = sa3::resample_planar_linear(planar, n, ch, sample_rate, 44100, out_n);
        n = out_n;
        src = &resampled;
    }
    const int model_channels = sc_.out_channels / sc_.patch_size;
    const int ds = sc_.patch_size * sc_.output_seg;
    const int step = sc_.chunk ? 2 : 1;                       // SAME-S needs an even frame count
    if (n > std::numeric_limits<int>::max() - 2 * ds) throw std::invalid_argument("encode: audio is too long");
    T = std::max(1, (n + ds - 1) / ds);
    T = (T + step - 1) / step * step;
    const int stride = T * ds;
    std::vector<float> canvas((size_t)model_channels * stride, 0.0f);
    for (int c = 0; c < model_channels; ++c)
        std::copy_n(src->data() + (size_t)std::min(c, ch - 1) * n, std::min(n, stride), canvas.data() + (size_t)c * stride);

    ae_loras_.clear();
    if (!AE_.ctx) AE_ = load_gguf(paths_.same.c_str(), backend_);
    ensure_ae_loras(AE_);
    const std::function<void()> release = [this, &opts]() {
        if (!opts.keep_models) { AE_.free(); ae_applied_.clear(); }
    };
    std::vector<float> z = encode_frames(canvas.data(), stride, T, opts.chunk_size, opts.overlap,
                                         {opts.should_cancel, opts.on_progress, release});
    release();
    return z;
}

inline GenResult Pipeline::generate(const GenParams& params) {
    const bool prof = profile_enabled();
    throw_if_cancelled(params.should_cancel);
    if (std::string e = lora_lanes_error(params); !e.empty()) throw std::invalid_argument(e);
    if (std::string e = sigmas_error(params); !e.empty()) throw std::invalid_argument(e);

    // Per-phase lazy loading: load only the model needed at each stage, free when done.
    // Peak VRAM across all phases: max(T5, DiT, SAME) = DiT at 3.0 GB — fits 4 GB cards.
    // The old code loaded ALL 4 models simultaneously (~5.8 GB), OOMing on the medium model.
    // Each loader checks ctx (null after free()) so consecutive calls with keep_models=true
    // skip the reload — models stay resident.

    // aliases so the moved body reads exactly like the original CLI generation code
    GgufModel& TE = TE_; GgufModel& DIT = DIT_; GgufModel& AE = AE_;
    // CD resolves to CD_ when present, else TE_ — resolved lazily via a lambda so calling
    // code reads naturally without a null-check. Do NOT call this before TE/TE_ is loaded.
    auto CD = [&]() -> const GgufModel& { return CD_ ? *CD_ : TE_; };
    const T5GemmaConfig& tc = tc_;
    const DitConfig& dc = dc_;
    const SameConfig& sc = sc_;
    ggml_backend_t shared_backend = backend_;

    const std::string& prompt = params.prompt;
    int frames = params.frames;
    const int steps = params.steps;
    const uint64_t seed = params.seed;
    const bool keep_models = params.keep_models;
    const float init_noise_level = params.init_noise_level;
    const float inpaint_start = params.inpaint_start, inpaint_end = params.inpaint_end;
    const int encode_chunk_size = params.encode_chunk_size, encode_overlap = params.encode_overlap;
    const int decode_chunk_size = params.decode_chunk_size, decode_overlap = params.decode_overlap;
    const std::string& dist_shift = params.dist_shift;
    const float ds_p1 = params.ds_p1, ds_p2 = params.ds_p2, ds_p3 = params.ds_p3, ds_p4 = params.ds_p4;
    const float duration_padding_sec = params.duration_padding_sec;
    const std::string& negative_prompt = params.negative_prompt;
    const float cfg_scale = params.cfg_scale, cfg_rescale = params.cfg_rescale;
    const float cfg_interval_min = params.cfg_interval_min, cfg_interval_max = params.cfg_interval_max;
    const float apg_scale = params.apg_scale, cfg_norm_threshold = params.cfg_norm_threshold;
    const bool do_cfg = (cfg_scale != 1.0f);
    const bool inpaint = (inpaint_start >= 0.0f || inpaint_end >= 0.0f);
    const bool has_init = !params.init_audio.empty();
    // The GGUF header routes adapters to the DiT or to the autoencoder before either is loaded.
    std::vector<LoraSpec> dit_loras_want;
    std::vector<std::pair<std::string, float>> ae_want;
    for (const auto& ls : params.loras) {
        if (lora_target_of(ls.path.c_str()) == "dit") {
            dit_loras_want.push_back(ls);
        } else {
            if (!ls.excluded_layers.empty())
                throw std::runtime_error("layer_filter requires a DiT adapter: " + ls.path);
            if (ls.interval.restricted())
                throw std::runtime_error("interval requires a DiT adapter: " + ls.path);
            ae_want.push_back({ls.path, ls.strength});
        }
    }
    ae_loras_ = std::move(ae_want);
    if (!std::isfinite(params.conditioning_seconds_total) || params.conditioning_seconds_total < 0.0f ||
        params.conditioning_seconds_total > (double)std::numeric_limits<int>::max() / 44100.0 ||
        !std::isfinite(params.inpaint_padding_sec) || params.inpaint_padding_sec < 0.0f)
        throw std::invalid_argument("conditioning_seconds_total and inpaint_padding_sec must be finite and non-negative");
    if (params.rng != "mt19937" && params.rng != "torch-cuda")
        throw std::invalid_argument("rng must be mt19937 or torch-cuda");
    const sampling::Sampler sampler = sampling::resolve_sampler(params.sampler, dit_objective_);
    sa3::require_rf_sampler(sampler);
    if (params.fixed_prefix && (!has_init || !inpaint || !std::isfinite(inpaint_start) || inpaint_start < 0.0f))
        throw std::invalid_argument("fixed_prefix requires init audio and a non-negative inpaint_start");
    auto release_all_for_frugal_cancel = [&]() {
        if (!keep_models) {
            TE.free();
            DIT.free();
            AE.free(); ae_applied_.clear();
            if (CD_) CD_->free();
            dit_loras_.clear(); dit_merged_ = false;
            dit_functional_.free(); dit_adapters_.clear(); free_dit_passes();
            nets_resident_ = false;
        }
    };
    auto throw_cancelled_after_frugal_cleanup = [&]() {
        release_all_for_frugal_cancel();
        throw std::runtime_error("generation cancelled");
    };
    // A backend that fails one graph latches the failure and turns every later compute into a
    // no-op that leaves its outputs untouched (see graph_compute_checked). Unchecked, a Metal
    // command buffer lost mid-decode on a 4 GB iPhone came back as a "successful" take of static:
    // each remaining chunk decoded whatever the output buffer already held. So every compute here
    // is checked; the first failure is recorded, its graph freed like a cancel would, and thrown.
    std::string backend_error;
    auto compute_checked = [&](ggml_backend_t backend, ggml_cgraph* graph, const char* what) {
        return graph_compute_checked(backend, graph, what, backend_error);
    };
    auto throw_backend_failure = [&]() {
        release_all_for_frugal_cancel();
        throw std::runtime_error(backend_error);
    };
    if (encode_chunk_size < 0 || encode_overlap < 0 ||
        (encode_chunk_size > 0 && encode_overlap >= encode_chunk_size))
        throw std::runtime_error("invalid encode_chunk_size/encode_overlap");
    if (decode_chunk_size < 0 || decode_overlap < 0 ||
        (decode_chunk_size > 0 && decode_overlap >= decode_chunk_size))
        throw std::runtime_error("invalid decode_chunk_size/decode_overlap");

    const int same_l_flash_mode = same_flash_mode();
    const bool same_l_flash_attn = same_l_flash_mode != 0;
    const int ds = sc.patch_size * sc.output_seg;
    // NOTE: LoRA/DoRA adapters are applied later, right after the DiT is loaded (before sampling).
    // With per-phase loading the DiT is not resident here, so applying now would be a silent no-op.

    // ---------- init audio: pad + derive output T (overrides params.frames) ----------
    std::vector<float> init_audio; int init_L = 0;
    int init_src_n = 0;    // valid samples in init_audio; init_L is the padded stride, not this
    TransformDuration transform_length;
    if (has_init) {
        int n_samp = params.init_n_samp; int n_ch = params.init_n_ch;
        // resample the init source to the model rate (44.1 kHz) if the caller passed another rate.
        std::vector<float> resampled;
        const std::vector<float>* rawp = &params.init_audio;
        if (params.init_sample_rate > 0 && params.init_sample_rate != 44100) {
            int out_ns = 0;
            resampled = sa3::resample_planar_linear(params.init_audio, n_samp, n_ch,
                                                    params.init_sample_rate, 44100, out_ns);
            printf("init: resampled %d Hz -> 44100 Hz (%d -> %d samples)\n", params.init_sample_rate, n_samp, out_ns);
            n_samp = out_ns; rawp = &resampled;
        }
        const int model_channels = sc.out_channels / sc.patch_size;
        std::vector<float> channel_audio;
        if (n_ch == 1 && model_channels == 2) {
            channel_audio.reserve((size_t)n_samp * 2);
            channel_audio.insert(channel_audio.end(), rawp->begin(), rawp->end());
            channel_audio.insert(channel_audio.end(), rawp->begin(), rawp->end());
            rawp = &channel_audio;
            n_ch = 2;
        }
        const std::vector<float>& raw = *rawp;
        if (n_ch != model_channels)
            throw std::runtime_error("init audio must be " + std::to_string(sc.out_channels / sc.patch_size) + "-channel");
        const int mult = sc.chunk ? 2 * ds : ds;
        int want = n_samp;
        if (inpaint && inpaint_end > 0.0f) want = std::max(want, (int)(inpaint_end * 44100.0f));
        if (inpaint && params.inpaint_padding_sec > 0.0f) {
            const double padded = want + (double)params.inpaint_padding_sec * 44100.0;
            if (padded > std::numeric_limits<int>::max() - mult)
                throw std::invalid_argument("inpaint padding exceeds the sample-count limit");
            want = (int)padded;
        }
        if (!inpaint) {
            transform_length = transform_duration(n_samp, ds, sc.chunk ? 2 : 1);
            want = transform_length.canvas_samples;
        }
        init_L = ((want + mult - 1) / mult) * mult;
        init_audio.assign((size_t)init_L * n_ch, 0.0f);
        const int copy = std::min(n_samp, init_L);
        init_src_n = copy;
        for (int c = 0; c < n_ch; c++)
            memcpy(&init_audio[(size_t)c*init_L], &raw[(size_t)c*n_samp], copy * sizeof(float));
        frames = init_L / ds;
        printf("%s: init %.2fs -> output T=%d (%.2fs)\n",
               inpaint ? "inpaint" : "audio2audio", (float)n_samp/44100.0f, frames, (float)init_L/44100.0f);
    }

    // ---------- continuation splice: where the mask starts, decided once ----------
    // With the splice on, inpaint_start means "where the source ends and the continuation should
    // musically begin". Pull the sampler's window back into the source from there so the model
    // regenerates the handoff instead of butting against a hard boundary, and remember the pulled
    // back point: the splice restores the source up to exactly it after decode. Both halves reading
    // the same number is what makes the seam land where the crossfade expects it.
    SpliceMeta splice_meta;
    float mask_start = inpaint_start;
    const bool splice_source = inpaint && has_init && params.splice.enabled && inpaint_start > 0.0f;
    if (splice_source) {
        continuation_mask_bounds(inpaint_start, params.splice.mask_overlap,
                                 splice_meta.mask_overlap_applied, mask_start);
        printf("continue: mask pulled back %.3fs to %.3fs (source %.3fs), splicing on decode\n",
               splice_meta.mask_overlap_applied, mask_start, inpaint_start);
    }

    // text2music: an odd latent frame count trips the SAME chunked-attention reshape (hard
    // GGML_ASSERT in ggml_reshape_4d on CUDA). Upstream never hits this because _adapt_sample_size
    // (model.py) aligns the requested length before generate(), and the AE self-pads to the chunk
    // multiple; we have neither, so enforce even here — the single choke point every caller (CLI,
    // server, libsa3) funnels through. Init-audio derives `frames` from its (already aligned) buffer
    // above, so only the text2music path needs the clamp.
    if (!has_init && (frames & 1)) frames++;

    // Load TE now — max_len, cond_dim, and conditioning assembly all need it.
    // Lazily loaded here so a prior keep_models=false call's free() doesn't cost us.
    if (!TE.ctx) TE = load_gguf(paths_.t5.c_str(), backend_);

    // text2music: generate a (frames + duration_padding) canvas so the model isn't forced to "end"
    // the piece in the kept region, then truncate to `frames` at the very end. Duration and
    // --frames requests condition on whole seconds, as training does, and the schedule length
    // follows them; even-aligned eff_frames and padded T size the latent canvas. Transform uses the
    // source plus hidden headroom; inpaint derives its length from init audio.
    const int max_len = (int)TE.u32("t5g.max_length");
    const int eff_frames = frames;
    const int samples_per_frame = sc.patch_size * sc.output_seg;
    const sa3::Text2MusicDuration text_length =
        sa3::text2music_duration(params.target_n_samp, eff_frames, samples_per_frame);
    const float resolved_secs = has_init
        ? (inpaint ? (float)eff_frames * (float)samples_per_frame / 44100.0f
                   : transform_length.seconds_total)
        : text_length.seconds_total;
    const int resolved_schedule_frames = has_init
        ? (inpaint ? eff_frames : transform_length.schedule_frames)
        : text_length.schedule_frames;
    const float conditioned_secs = params.conditioning_seconds_total > 0.0f
        ? params.conditioning_seconds_total : resolved_secs;
    const int schedule_frames = params.conditioning_seconds_total > 0.0f
        ? std::max(1, (int)std::ceil((double)conditioned_secs * 44100.0 / samples_per_frame))
        : resolved_schedule_frames;
    int pad_frames = 0;
    if (!has_init && duration_padding_sec > 0.0f) {
        const int canvas = sa3::text2music_canvas_frames(conditioned_secs, duration_padding_sec, samples_per_frame);
        pad_frames = std::max(0, canvas - eff_frames);
    }
    if (!has_init && params.conditioning_seconds_total <= 0.0f) {
        // Whole-second conditioning can exceed the request (1.5 s conditions on 2 s). The canvas
        // covers it even with no tail, as a training canvas always covers seconds_total; the
        // output is still cut to the requested length. A whole-second request is unchanged.
        const int cover = sa3::text2music_canvas_frames(conditioned_secs, 0.0f, samples_per_frame);
        pad_frames = std::max(pad_frames, cover - eff_frames);
    }
    const int T = eff_frames + pad_frames;
    // A beat grid resampled to another length is a smear of small bumps, so a caller can pin the length.
    if (!params.latch_guides.empty() && params.latch_frames > 0 && params.latch_frames != T)
        throw std::invalid_argument("latch: the curves are for " + std::to_string(params.latch_frames)
                                    + " latent frames, this render has " + std::to_string(T));
    // Headroom as each path sizes its canvas. Inpaint conditions on its whole canvas (so nothing is
    // masked) unless the caller sets conditioning_seconds_total.
    int n_valid = 0;
    if (params.padding_mask) {
        const float headroom = inpaint ? params.inpaint_padding_sec
                             : has_init ? 6.0f : std::max(0.0f, duration_padding_sec);
        n_valid = sa3::padding_valid_frames(conditioned_secs, headroom, samples_per_frame, T);
        printf("padding mask: %d of %d latent frames valid\n", n_valid, T);
    }
    const int cond_dim = tc.dim, ctx_len = max_len + 1;
    const int N = T * dc.io;
    if (same_l_flash_attn) {
        const int64_t n_same = (int64_t)T * sc.sub_chunk;
        const int64_t mask_elems = same_l_flash_mode == 2 ? (int64_t)3 * sc.sub_chunk * n_same : n_same * n_same;
        const double mask_mib = (double)mask_elems * sizeof(ggml_fp16_t) / (1024.0 * 1024.0);
        fprintf(stderr, "[sa3] SAME-L %s flash attention enabled: F16 band mask %.1f MiB\n",
                same_l_flash_mode == 2 ? "local" : "full", mask_mib);
    }
    const bool from_latent = !params.latent_in.empty(), renoise_latent = from_latent && params.regenerate.empty();
    if (from_latent && (has_init || inpaint))
        throw std::invalid_argument("latent_in cannot be combined with init audio");
    if (!from_latent && (!params.regenerate.empty() || !params.hold_depth.empty()))
        throw std::invalid_argument("regenerate and hold_depth need latent_in");
    if (from_latent && params.latent_in.size() % (size_t)dc.io != 0)
        throw std::invalid_argument("latent_in is not a whole number of latent frames");
    if (!params.regenerate.empty() && (dc.local_dim <= 0 || !params.hold_depth.empty()))
        throw std::invalid_argument(dc.local_dim <= 0 ? "this model cannot inpaint (dit.local_dim is 0)"
                                                      : "regenerate and hold_depth cannot be combined");
    if (!params.hold_depth.empty() && params.hold_depth.size() != (size_t)T)
        throw std::invalid_argument("hold_depth has " + std::to_string(params.hold_depth.size())
                                    + " values, this render has " + std::to_string(T) + " latent frames");
    const float sigma_max = ((has_init && !inpaint) || renoise_latent) ? init_noise_level : 1.0f;
    if (inpaint && (!has_init || dc.local_dim <= 0))
        throw std::runtime_error("inpaint needs init audio + a DiT with local-cond weights (dit.local_dim>0)");

    // ---------- tokenize + T5Gemma encode (positive, and negative for CFG) ----------
    auto tokenize = [&](const std::string& p, std::vector<int32_t>& ids, std::vector<int32_t>& attn) {
        std::vector<int32_t> e = tok_.encode(p);
        const int l = std::min((int)e.size(), max_len);
        ids.assign(max_len, tok_.pad_id); attn.assign(max_len, 0);
        for (int i = 0; i < l; i++) { ids[i] = e[i]; attn[i] = 1; }
        return l;
    };
    std::vector<int32_t> ids, attn;
    const int L = tokenize(prompt, ids, attn);
    printf("prompt: \"%s\"  (%d tokens, ~%.2fs)\n", prompt.c_str(), L, conditioned_secs);
    if (pad_frames) printf("  + %.2fs schedule headroom (canvas T=%d, truncated back to %d)\n",
                           (float)pad_frames * (sc.patch_size * sc.output_seg) / 44100.0f, T, eff_frames);
    throw_if_cancelled(params.should_cancel);

    // Encode one prompt's token ids -> T5Gemma hidden [cond_dim*max_len].
    auto t5_encode = [&](const std::vector<int32_t>& ids_v, const std::vector<int32_t>& attn_v) {
        std::vector<float> hidden((size_t)cond_dim*max_len);
        const double t_t5_total = wall_time_s();
        double tp = wall_time_s();
        ggml_init_params ip = { (size_t)256*1024*1024, nullptr, true };
        ggml_context* ctx = ggml_init(ip);
        ggml_tensor* ids_t  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, max_len);
        ggml_tensor* pos_t  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, max_len);
        ggml_tensor* mask_t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, max_len, max_len);
        for (ggml_tensor* t : {ids_t, pos_t, mask_t}) ggml_set_input(t);
        ggml_tensor* h = ggml_cont(ctx, sa3::t5gemma_encode(ctx, TE, ids_t, pos_t, mask_t, tc));
        ggml_set_output(h);
        ggml_cgraph* gf = ggml_new_graph_custom(ctx, 8192, false);
        ggml_build_forward_expand(gf, h);
        profile_log(prof, "t5_build", wall_time_s() - tp);
        tp = wall_time_s();
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(TE.backend));
        ggml_gallocr_alloc_graph(alloc, gf);
        profile_log(prof, "t5_alloc", wall_time_s() - tp);
        tp = wall_time_s();
        ggml_backend_tensor_set(ids_t, ids_v.data(), 0, max_len*sizeof(int32_t));
        std::vector<int32_t> pos(max_len); for (int i = 0; i < max_len; i++) pos[i] = i;
        ggml_backend_tensor_set(pos_t, pos.data(), 0, max_len*sizeof(int32_t));
        std::vector<float> mb((size_t)max_len*max_len);
        for (int q = 0; q < max_len; q++) for (int k = 0; k < max_len; k++)
            mb[(size_t)q*max_len+k] = attn_v[k] ? 0.0f : -INFINITY;
        ggml_backend_tensor_set(mask_t, mb.data(), 0, mb.size()*sizeof(float));
        profile_log(prof, "t5_upload", wall_time_s() - tp);
        tp = wall_time_s();
        const bool t5_ok = compute_checked(TE.backend, gf, "T5 encode");
        profile_log(prof, "t5_compute", wall_time_s() - tp);
        if (!t5_ok) { ggml_gallocr_free(alloc); ggml_free(ctx); throw_backend_failure(); }
        tp = wall_time_s();
        ggml_backend_tensor_get(h, hidden.data(), 0, hidden.size()*sizeof(float));
        profile_log(prof, "t5_download", wall_time_s() - tp);
        ggml_gallocr_free(alloc); ggml_free(ctx);
        profile_log(prof, "t5_total", wall_time_s() - t_t5_total);
        return hidden;
    };

    // ---------- load CD (if separate) for conditioning ----------
    if (!paths_.cond.empty() && (!CD_ || !CD_->ctx))
        CD_ = std::make_unique<GgufModel>(load_gguf(paths_.cond.c_str(), backend_));
    throw_if_cancelled(params.should_cancel);

    // ---------- conditioning assembly (host): [T5 hidden (pad-substituted) | secs embed] ----------
    double t0 = wall_time_s();
    std::vector<float> pad_emb = tensor_to_host(CD(), "te.padding_embedding");
    const float secs = conditioned_secs;
    const float smin = CD().f32("t5g.secs_min"), smax = CD().f32("t5g.secs_max");
    const int sdim = (int)CD().u32("t5g.secs_dim");
    float sclamp = secs < smin ? smin : (secs > smax ? smax : secs);
    float snorm = (sclamp - smin) / (smax - smin);
    std::vector<float> ef; expo_features(snorm, ef, sdim, 0.5f, 10000.0f);
    std::vector<float> sw = tensor_to_host(CD(), "te.secs.weight");
    std::vector<float> sb = tensor_to_host(CD(), "te.secs.bias");
    {
        // stable_audio_3 adapts the seconds_total conditioner's projection along with the DiT
        // (koan carries a DoRA on it), and that projection is computed here. The request's DiT
        // adapters apply at their strengths; lane adapters stay on the DiT.
        std::vector<std::pair<std::string,float>> dit_files;
        for (const auto& ls : dit_loras_want) dit_files.push_back({ls.path, ls.strength});
        if (sa3::lora_apply_host_from_files(dit_files, "te.secs", sw, sdim, cond_dim))
            printf("lora: seconds_total conditioner adapted\n");
    }
    std::vector<float> secs_embed(cond_dim);
    for (int d = 0; d < cond_dim; d++) {
        float acc = sb[d];
        for (int i = 0; i < sdim; i++) acc += ef[i] * sw[(size_t)d*sdim + i];
        secs_embed[d] = acc;
    }
    // hidden (pad-substituted) + appended secs token -> cross-attn conditioning [cond_dim*ctx_len].
    auto assemble_cross = [&](std::vector<float> hidden, const std::vector<int32_t>& attn_v) {
        for (int p = 0; p < max_len; p++)
            if (!attn_v[p]) memcpy(&hidden[(size_t)p*cond_dim], pad_emb.data(), cond_dim*sizeof(float));
        std::vector<float> cb((size_t)cond_dim*ctx_len);
        memcpy(cb.data(), hidden.data(), (size_t)cond_dim*max_len*sizeof(float));
        memcpy(&cb[(size_t)cond_dim*max_len], secs_embed.data(), cond_dim*sizeof(float));
        return cb;
    };
    std::vector<float> crossb = assemble_cross(t5_encode(ids, attn), attn);
    throw_if_cancelled(params.should_cancel);
    // Automation lanes with their own prompt get their own cross-attn conditioning; encoded here
    // because T5 is freed before the DiT loads.
    std::map<std::string, std::vector<float>> lane_crossb;
    for (auto& ln : params.lora_lanes) {
        if (ln.prompt.empty() || ln.prompt == prompt || lane_crossb.count(ln.prompt)) continue;
        std::vector<int32_t> lids, lattn; tokenize(ln.prompt, lids, lattn);
        lane_crossb[ln.prompt] = assemble_cross(t5_encode(lids, lattn), lattn);
        throw_if_cancelled(params.should_cancel);
    }
    std::vector<float>& globb = secs_embed;
    // CFG: unconditioned cross-attn = the negative prompt (if given), else zeros (dit.py null_embed).
    std::vector<float> uncond_crossb;
    if (do_cfg) {
        if (!negative_prompt.empty()) {
            std::vector<int32_t> nids, nattn; tokenize(negative_prompt, nids, nattn);
            uncond_crossb = assemble_cross(t5_encode(nids, nattn), nattn);
            // stable_audio_3's CFG branch replaces the negative prompt's masked (padding) tokens
            // with the null embedding: torch.where(negative_cross_attn_mask, negative, 0). The
            // conditioned branch keeps the padding embedding (its mask is disabled), so only here.
            for (int p = 0; p < max_len; p++)
                if (!nattn[p]) memset(&uncond_crossb[(size_t)p*cond_dim], 0, cond_dim*sizeof(float));
            throw_if_cancelled(params.should_cancel);
        } else {
            uncond_crossb.assign((size_t)cond_dim*ctx_len, 0.0f);
        }
    }
    if (const char* dc_dir = getenv("SA3_DUMP_COND")) {
        FILE* f1 = fopen((std::string(dc_dir)+"/gen_cross.f32").c_str(), "wb");
        fwrite(crossb.data(), sizeof(float), crossb.size(), f1); fclose(f1);
        FILE* f2 = fopen((std::string(dc_dir)+"/gen_global.f32").c_str(), "wb");
        fwrite(globb.data(), sizeof(float), globb.size(), f2); fclose(f2);
    }
    const ParityIo parity;
    parity.get("cross.f32", crossb.data(), crossb.size());
    parity.get("global.f32", globb.data(), globb.size());
    parity.put("cross.f32", crossb.data(), crossb.size());
    parity.put("global.f32", globb.data(), globb.size());
    profile_log(prof, "conditioning", wall_time_s() - t0);

    // ---------- schedule (SA3 distribution shift; default = LogSNR rate=0) ----------
    // Apply distribution shift to the sigma_max-to-zero schedule, as upstream does.
    // The first shifted interior point can be higher than sigma_max for audio-to-audio.
    std::vector<float> sigmas = sa3::make_sa3_schedule(steps, sigma_max, schedule_frames,
                                                       dist_shift, ds_p1, ds_p2, ds_p3, ds_p4,
                                                       params.legacy_schedule);
    if (!params.sigmas.empty()) {
        if (std::fabs(params.sigmas[0] - sigma_max) > 1e-4f)
            throw std::invalid_argument("sigmas must start at the render's noise level");
        sigmas = params.sigmas;
    }

    // ---------- audio2audio: encode init audio -> latent z_init [latent, T] ----------
    // ---------- automation lanes ----------
    // A lone lora_envelope is one lane carrying every DiT adapter, with nothing shared.
    std::vector<GenParams::LoraLane> lanes = params.lora_lanes;
    if (lanes.empty() && !params.lora_envelope.empty() && !dit_loras_want.empty()) {
        lanes.push_back({dit_loras_want, params.lora_envelope, ""});
        dit_loras_want.clear();
    }
    std::vector<float> lane_peak;
    for (auto& ln : lanes) {
        float peak = 0.0f;
        for (auto& bp : ln.envelope) peak = std::max(peak, bp.second);
        for (auto& ls : ln.loras)
            if (sa3::lora_target_of(ls.path.c_str()) != "dit")
                throw std::runtime_error("lora lane: " + ls.path + " is not a DiT adapter");
        lane_peak.push_back(peak);
    }
    // Lanes that can never differ from the base pass are dropped up front: an all-zero curve, or
    // no adapters and no prompt of its own. A lane with only its own prompt automates the prompt.
    for (size_t k = lanes.size(); k-- > 0; )
        if (lane_peak[k] <= 0.0f ||
            (lanes[k].loras.empty() && (lanes[k].prompt.empty() || lanes[k].prompt == prompt))) {
            lanes.erase(lanes.begin() + k); lane_peak.erase(lane_peak.begin() + k);
        }
    // Layer mode is the one-pass alternative and only exists for a single lane on the request's
    // prompt with nothing shared: it folds the lane into the ordinary chain and scales it per token.
    const bool layer_mode = !lanes.empty() && params.lora_envelope_mode == "layer";
    if (layer_mode && (lanes.size() != 1 || !lanes[0].prompt.empty() || !dit_loras_want.empty()))
        throw std::runtime_error("lora envelope: layer mode takes one lane, no lane prompt and no shared DiT adapters");
    const bool use_env = layer_mode;
    const float env_peak = layer_mode ? lane_peak[0] : 0.0f;
    if (layer_mode) {
        dit_loras_want = lanes[0].loras;
        for (auto& ls : dit_loras_want) ls.strength *= env_peak;
    }
    const bool use_lanes = !lanes.empty() && !layer_mode;

    // The regenerated window [inpaint_f0, inpaint_f1) in latent frames, decided once: the init
    // encode can stop short of it, and the local conditioning below masks it.
    int inpaint_f0 = 0, inpaint_f1 = 0;
    if (inpaint) {
        auto ceil_div = [](int a, int b){ return (a + b - 1) / b; };
        const int sa = (int)(mask_start * 44100.0f);
        const int ea = inpaint_end < 0 ? T*ds : (int)(inpaint_end * 44100.0f);
        inpaint_f0 = std::max(0, std::min(T, ceil_div(sa, ds)));
        inpaint_f1 = std::max(inpaint_f0, std::min(T, ceil_div(ea, ds)));
    }
    // Match the host reference's round(samples / downsampling_ratio), with
    // at least one token for a positive source, independently of ceil-based
    // local-conditioning bounds. Encode enough for either kind of mask.
    const int prefix_tokens = params.fixed_prefix
        ? (int)std::min((double)T, std::max(1.0, std::nearbyint(std::nearbyint((double)mask_start * 44100.0) / ds)))
        : 0;

    std::vector<float> z_init;
    if (has_init) {
        if (!AE.ctx) AE = load_gguf(paths_.same.c_str(), backend_);
        ensure_ae_loras(AE);
        z_init.resize(N);
        // Inpaint reads z_init only where the mask keeps the input, so a window running to the end
        // of the canvas lets the encode stop early; rows past enc_T stay zero and are masked out.
        const bool chunk_path = encode_chunk_size > 0 && !sc.chunk;
        const int enc_T = inpaint
            ? init_encode_frames(T, std::max(inpaint_f0, prefix_tokens), inpaint_f1, chunk_path ? encode_chunk_size : 0,
                                 encode_overlap, sc.chunk ? 2 : 1)
            : T;
        if (enc_T < T)
            printf("init encode: %d of %d frames (%.2fs of %.2fs); the rest is regenerated\n",
                   enc_T, T, enc_T * (float)ds / 44100.0f, T * (float)ds / 44100.0f);
        const std::vector<float> zenc = encode_frames(init_audio.data(), init_L, enc_T, encode_chunk_size, encode_overlap,
                                                    {params.should_cancel, params.on_progress, release_all_for_frugal_cancel});
        std::copy(zenc.begin(), zenc.end(), z_init.begin());
    }

    std::vector<char> redo((size_t)T, 0);      // the frames `regenerate` covers
    for (const auto& [from, to] : params.regenerate)
        for (int t = std::max(0, from); t < std::min(T, to); t++) redo[(size_t)t] = 1;

    if (from_latent) {
        const int have = (int)std::min((size_t)T, params.latent_in.size() / (size_t)dc.io);
        z_init.assign((size_t)N, 0.0f);
        std::copy_n(params.latent_in.begin(), (size_t)have * dc.io, z_init.begin());
        // Regenerated frames are never read from z_init, so padding they cover needs no silence.
        if (std::find(redo.begin() + have, redo.end(), 0) != redo.end()) {
            // A zero latent is not silence. Pad with what audio2audio gets from its silent headroom.
            if (!AE.ctx) AE = load_gguf(paths_.same.c_str(), backend_);
            ensure_ae_loras(AE);
            const int mult = sc.chunk ? 2 : 1;
            const int sil_T = std::min(T, (T - have + kInitEncodeLookaheadFrames + mult - 1) / mult * mult);
            const std::vector<float> silence((size_t)sil_T * ds * (sc.out_channels / sc.patch_size), 0.0f);
            const std::vector<float> zsil = encode_frames(silence.data(), sil_T * ds, sil_T, encode_chunk_size, encode_overlap,
                                                          {params.should_cancel, params.on_progress, release_all_for_frugal_cancel});
            std::copy(zsil.end() - (ptrdiff_t)(T - have) * dc.io, zsil.end(), z_init.begin() + (ptrdiff_t)have * dc.io);
            printf("latent_in: %d of %d frames given, the rest is silence\n", have, T);
        }
    }

    if (sampler != sampling::Sampler::PingPong)
        printf("sampler: %s\n", sampling::sampler_name(sampler));

    // ---------- noise (audio2audio: noise = init*(1-sigma_max) + noise*sigma_max) ----------
    std::vector<float> host_x(N);
    // Fresh noise per step, for ping-pong only; the other samplers draw none, as upstream.
    const int noise_steps = sampler == sampling::Sampler::PingPong ? steps : 0;
    std::vector<float> stepnoise((size_t)noise_steps*N);
    std::vector<float> prefix_noise((size_t)prefix_tokens * dc.io);
    if (params.rng == "torch-cuda") {
        // torch draws [io, T] in C order; the latent here is time-major [T, io]
        sa3::TorchCudaRandn trng(seed, params.rng_cuda_blocks);
        std::vector<float> cm(N);
        auto draw = [&](float* dst, int frames) {
            trng.fill(cm.data(), N);
            for (int t = 0; t < frames; t++)
                for (int c = 0; c < dc.io; c++) dst[(size_t)t*dc.io + c] = cm[(size_t)c*T + t];
        };
        draw(host_x.data(), T);
        if (params.fixed_prefix) draw(prefix_noise.data(), prefix_tokens);   // randn_like(prefix data)
        for (int i = 0; i < noise_steps; i++) draw(stepnoise.data() + (size_t)i*N, T);
    } else {
        sa3::Rng rng(seed);
        rng.fill_normal(host_x.data(), N);
        rng.fill_normal(stepnoise.data(), stepnoise.size());
        if (params.fixed_prefix) rng.fill_normal(prefix_noise.data(), prefix_noise.size());
    }
    if (params.fixed_prefix) {
        sa3::sampling::rf_impose_prefix(host_x.data(), z_init.data(), prefix_noise.data(),
                                        prefix_noise.size(), sigmas.front());
    }
    if ((has_init && !inpaint) || renoise_latent)
        for (int j = 0; j < N; j++) host_x[j] = z_init[j]*(1.0f - sigma_max) + host_x[j]*sigma_max;
    // Held frames follow one fixed noise of their own, as stable_audio_3's hold callback does.
    std::vector<float> hold_noise;
    if (!params.hold_depth.empty()) {
        hold_noise.resize((size_t)N);
        sa3::Rng(seed ^ 0x5bd1e995u).fill_normal(hold_noise.data(), hold_noise.size());
        parity.put("hold_noise.f32", hold_noise.data(), hold_noise.size());
    }
    auto hold = [&](float t) {
        for (size_t f = 0; f < params.hold_depth.size(); f++) {
            if (params.hold_depth[f] >= t) continue;
            for (size_t j = f * (size_t)dc.io; j < (f + 1) * (size_t)dc.io; j++)
                host_x[j] = (1.0f - t) * z_init[j] + t * hold_noise[j];
        }
    };
    parity.put("noise0.f32", host_x.data(), host_x.size());
    parity.put("stepnoise.f32", stepnoise.data(), stepnoise.size());   // ping-pong only
    parity.put("sigmas.f32", sigmas.data(), sigmas.size());

    // ---------- inpaint: build local_add_cond = [mask(1) | z_init*mask(256)] ----------
    std::vector<float> localb;
    if (inpaint) {
        const int f0 = inpaint_f0, f1 = inpaint_f1;
        localb.assign((size_t)dc.local_dim * T, 0.0f);
        for (int t = 0; t < T; t++) {
            float m = (t >= f0 && t < f1) ? 0.0f : 1.0f;
            localb[(size_t)t*dc.local_dim + 0] = m;
            for (int c = 0; c < dc.io; c++)
                localb[(size_t)t*dc.local_dim + 1 + c] = z_init[(size_t)t*dc.io + c] * m;
        }
        printf("inpaint: regenerating frames [%d,%d) of %d (%.2f-%.2fs), keeping the rest\n",
               f0, f1, T, f0 * (float)ds / 44100.0f, f1 * (float)ds / 44100.0f);
    } else if (!params.regenerate.empty()) {
        localb.assign((size_t)dc.local_dim * T, 0.0f);
        for (int t = 0; t < T; t++) {
            if (redo[(size_t)t]) continue;
            localb[(size_t)t * dc.local_dim] = 1.0f;
            std::copy_n(&z_init[(size_t)t * dc.io], dc.io, &localb[(size_t)t * dc.local_dim + 1]);
        }
        printf("inpaint: regenerating %d of %d latent frames in %zu window(s)\n",
               (int)std::count(redo.begin(), redo.end(), 1), T, params.regenerate.size());
    } else if (dc.local_dim > 0 && !(getenv("SA3_LOCAL_ZEROS") && !strcmp(getenv("SA3_LOCAL_ZEROS"), "0"))) {
        // Run the local-cond block on an all-zero [mask | masked_input] (mask 0 = "generate
        // everything"), as stable_audio_3's generate() always does when nothing is inpainted. Zero
        // in is not zero out: each block's MLP still adds W2·silu(b1) + b2, and an adapter's DoRA
        // on those layers, to every frame. Skipping the block took the DiT off the distribution
        // it was trained on: per-step velocity against stable_audio_3 was 8-12% off on the base
        // model and with koan, 1.5-5% with it (docs/TORCH_PARITY.md). SA3_LOCAL_ZEROS=0 skips it,
        // for A/B against older output.
        localb.assign((size_t)dc.local_dim * T, 0.0f);
    }

    parity.put("local.f32", localb.data(), localb.size());

    // Free T5 (and AE if it was loaded for init audio) before DiT sampling.
    // DiT needs ~3.0 GB; with T5 (~1.2 GB) and/or AE (~1.6 GB) also resident,
    // a 4 GB card OOMs. The release_all_for_frugal_cancel paths and next-gen
    // reloads handle cancellation + subsequent requests respectively.
    if (!keep_models) {
        if ((has_init || from_latent) && AE.ctx) { AE.free(); ae_applied_.clear(); }   // init encode done
        TE.free();
        if (CD_) CD_->free();
    }
    if (params.should_cancel && params.should_cancel())
        throw_cancelled_after_frugal_cleanup();

    // Load DiT (if not already resident from a prior keep_models call).
    if (!DIT.ctx) DIT = load_gguf(paths_.dit.c_str(), backend_);
    throw_if_cancelled(params.should_cancel);

    // Lanes own their functional chains in dit_passes_ and start from a clean DiT base.
    std::vector<LoraSpec> shared_dit;
    if (use_lanes) shared_dit = std::move(dit_loras_want), dit_loras_want.clear();
    const bool env_needs_functional = use_env && !dit_loras_want.empty();
    // An unchanged chain can reuse resident adapters; switching away from a merged chain
    // requires a pristine base before applying the next one.
    auto prepare_dit_adapters = [&](const std::vector<LoraSpec>& want) {
        if (dit_loras_ == want && !(dit_merged_ && (env_needs_functional || dit_loras_.empty()))) return;
        throw_if_cancelled(params.should_cancel);
        if (dit_merged_) {                   // prior request BAKED adapters in -> reload a clean base
            DIT.free();
            DIT_ = load_gguf(paths_.dit.c_str(), backend_);
            dit_merged_ = false;
        }
        dit_functional_.free();              // functional adapters leave the base untouched
        dit_adapters_.clear();
        dit_loras_.clear();
        if (!want.empty()) {
            for (const auto& ls : want) dit_adapters_.push_back(sa3::load_lora(ls, DIT.backend));
            // A quantized base can only take the functional path: merging would have to read W
            // out and write W_eff back, and neither has a route for k-quant types. On an f16/f32
            // base the merge is still the default (it costs nothing per step); SA3_FUNCTIONAL_LORA
            // forces the functional path there too, for A/B against the merged reference.
            const bool quantized = dit_base_is_quantized(DIT);
            const char* fenv = getenv("SA3_FUNCTIONAL_LORA");
            const bool want_functional = quantized || env_needs_functional || (fenv && strcmp(fenv, "0") != 0);
            const bool family_ok = sa3::functional_lora_ok(dit_adapters_);
            if (want_functional && family_ok) {
                dit_functional_ = sa3::build_functional_lora(DIT, dit_adapters_, paths_.dit);
            }
            // A supported set with no active targets leaves the base untouched.
            bool identity = want_functional && family_ok && !dit_functional_.active;
            if (identity) dit_adapters_.clear();
            if (!dit_functional_.active && !identity) {
                if (env_needs_functional)
                    throw std::runtime_error(
                        "lora envelope: needs the functional adapter path, which takes the 'lora' "
                        "and 'dora-rows' families; this adapter set has to be merged");
                if (quantized)
                    throw std::runtime_error(
                        "lora: a quantized DiT (--encoding q4_k_m/q5_k_m/q8_0) supports the "
                        "'lora' and 'dora-rows' families (including -xs), any number of them; "
                        "'dora-cols'/'bora' must be merged, so use --encoding f16 for this set");
                dit_merged_ = true;  // reload before reuse if the in-place merge fails partway
                dit_merged_ = sa3::apply_loras(DIT, dit_adapters_);
                identity = !dit_merged_;
                dit_adapters_.clear();       // merged into W; nothing to keep resident
            }
            printf("lora: applied %zu DiT adapter(s) [%s]:\n", want.size(),
                   dit_functional_.active ? "functional" : identity ? "identity" : "merged");
            for (size_t i = 0; i < want.size(); i++)
                printf("  [%zu] %s  strength=%.2f\n", i, want[i].path.c_str(), want[i].strength);
        }
        dit_loras_ = want;
        if (params.should_cancel && params.should_cancel())
            throw_cancelled_after_frugal_cleanup();
    };
    const bool scheduled = std::any_of(dit_loras_want.begin(), dit_loras_want.end(),
                                      [](const LoraSpec& spec) { return spec.interval.restricted(); });
    auto prepare_interval_chain = [&](const std::vector<size_t>& indices) {
        std::vector<LoraSpec> want;
        want.reserve(indices.size());
        for (size_t i : indices) want.push_back(dit_loras_want[i]);
        prepare_dit_adapters(want);
    };
    std::vector<size_t> active_indices;
    if (scheduled) {
        active_indices = lora_active_indices(dit_loras_want, sigmas.front());
        prepare_interval_chain(active_indices);
    } else {
        prepare_dit_adapters(dit_loras_want);
    }
    if (use_lanes) {
        // pass 0 = shared adapters alone; pass k = shared + lane k at its peak
        std::vector<std::vector<LoraSpec>> want(1 + lanes.size(), shared_dit);
        for (size_t k = 0; k < lanes.size(); k++) {
            for (auto ls : lanes[k].loras) {
                ls.strength *= lane_peak[k];
                want[k+1].push_back(std::move(ls));
            }
        }
        bool same = dit_passes_.size() == want.size();
        for (size_t i = 0; same && i < want.size(); i++) same = dit_passes_[i].chain == want[i];
        if (!same) {
            // The old set goes first so both never sit in VRAM; the new one is published only once
            // every pass has loaded, so a failure leaves an empty cache that the next request rebuilds
            // instead of a key that matches a half-built set.
            free_dit_passes();
            std::vector<DitPass> fresh(want.size());
            try {
                for (size_t i = 0; i < want.size(); i++) {
                    DitPass& p = fresh[i];
                    for (const auto& ls : want[i]) p.adapters.push_back(sa3::load_lora(ls, DIT.backend));
                    if (!p.adapters.empty() && !sa3::functional_lora_ok(p.adapters))
                        throw std::runtime_error("lora lanes: every lane adapter must be a 'lora' or 'dora-rows' "
                                                 "family (the functional path)");
                    // A pass with no active targets runs the base weights.
                    if (!p.adapters.empty()) p.fl = sa3::build_functional_lora(DIT, p.adapters, paths_.dit);
                    p.chain = want[i];
                }
                throw_if_cancelled(params.should_cancel);
            } catch (...) {
                for (auto& p : fresh) p.fl.free();
                throw;
            }
            dit_passes_ = std::move(fresh);
        }
        printf("lora lanes: %zu lane(s) over %s\n", lanes.size(),
               shared_dit.empty() ? "the base model" : "the shared adapters");
        for (size_t k = 0; k < lanes.size(); k++) {
            printf("  lane %zu: peak %.2f, %zu point(s)%s", k, lane_peak[k], lanes[k].envelope.size(),
                   lanes[k].prompt.empty() ? "" : ", own prompt");
            for (auto& ls : lanes[k].loras) printf("  %s x%.2f", ls.path.c_str(), ls.strength);
            printf("\n");
        }
    } else if (!dit_passes_.empty()) {
        free_dit_passes();
    }

    // ---------- DiT sampling ----------
    const int S = dc.mem_tokens + T;
    const double t_dit_total = wall_time_s();
    ggml_context_ptr graph_context(ggml_init({(size_t)512 * 1024 * 1024, nullptr, true}));
    if (!graph_context) throw std::bad_alloc();
    ggml_context* dctx = graph_context.get();
    ggml_gallocr_ptr alloc_dit;
    ggml_tensor *x_in = nullptr, *tfeat = nullptr, *cross = nullptr, *glob = nullptr;
    ggml_tensor *pos_d = nullptr, *ones = nullptr, *local = nullptr;
    // Automation: a lane's breakpoints sampled at each latent frame's centre, relative to the peak
    // its chain was built at (see envelope_amount).
    const int spf = sc.patch_size * sc.output_seg;
    auto sample_envelope = [&](const std::vector<std::pair<float,float>>& bps, float peak) {
        const std::vector<std::pair<float,float>> pts = sorted_envelope(bps);
        std::vector<float> e(T);
        for (int i = 0; i < T; i++)
            e[i] = envelope_amount(pts, ((float)i + 0.5f) * (float)spf / 44100.0f) / peak;
        return e;
    };
    // layer mode: one pass, the per-token amount fed to every adapted layer (sa3::DitEnv)
    sa3::DitEnv denv;
    std::vector<float> envS, envT;
    if (env_needs_functional && dit_functional_.active) {
        envT = sample_envelope(lanes[0].envelope, env_peak);
        double mean = 0.0;
        for (float v : envT) mean += v;
        envS.assign(dc.mem_tokens, (float)(mean / std::max(1, T)));   // memory tokens carry the mean
        envS.insert(envS.end(), envT.begin(), envT.end());
        printf("lora envelope (layer): peak %.3f, frame amount %.3f..%.3f (x peak)\n", env_peak,
               *std::min_element(envT.begin(), envT.end()), *std::max_element(envT.begin(), envT.end()));
    }
    auto set_env = [&]() {
        if (!denv.eS) return;
        ggml_backend_tensor_set(denv.eS, envS.data(), 0, envS.size()*sizeof(float));
        ggml_backend_tensor_set(denv.eT, envT.data(), 0, envT.size()*sizeof(float));
    };
    // lanes: per lane an envelope input and, when the lane has its own prompt, a cross-attn input
    struct LaneIn {
        std::vector<float> eb, eb_avg;   // per-frame amount; the same, flat at its mean
        ggml_tensor* e = nullptr;
        ggml_tensor* cross = nullptr;
        const std::vector<float>* crossb = nullptr;
    };
    std::vector<LaneIn> lane_in;
    ggml_tensor* iso_mask = nullptr;                 // [S, S] F16 lane isolation bias (see GenParams)
    std::vector<ggml_fp16_t> iso_on, iso_off;
    float iso_sigma = 0.0f;                          // the current step's sigma (isolation, shared structure)
    auto set_lanes = [&](bool uncond) {
        const bool averaged = params.lane_average_until > 0.0f && iso_sigma > params.lane_average_until;
        if (iso_mask) {
            const auto& m = !averaged && iso_sigma > params.lane_isolation_until ? iso_on : iso_off;
            ggml_backend_tensor_set(iso_mask, m.data(), 0, m.size() * sizeof(ggml_fp16_t));
        }
        for (auto& li : lane_in) {
            const auto& eb = averaged ? li.eb_avg : li.eb;
            ggml_backend_tensor_set(li.e, eb.data(), 0, eb.size()*sizeof(float));
            if (!li.cross) continue;
            const std::vector<float>& cb = uncond ? uncond_crossb : *li.crossb;
            ggml_backend_tensor_set(li.cross, cb.data(), 0, cb.size()*sizeof(float));
        }
    };
    ggml_tensor* vel = nullptr;
    ggml_cgraph* gf_dit = nullptr;
    // Optional decoupled cross-attention control adapter (scalar or timeseries, [-1, 1] contract).
    sa3::GgufModel ctrl_model;
    sa3::ControlConfig ctrl_cfg;
    sa3::DitControl dit_ctrl;
    std::vector<float> ctrl_cond_buf, ctrl_uncond_buf;
    int ctrl_T = 0;
    if (!params.controls.empty()) {
        if (params.controls.size() > 1)
            throw std::invalid_argument("only one --control adapter is supported currently");
        if (use_lanes)
            throw std::invalid_argument("--control is not supported with --lane automation yet");
        const auto& cin = params.controls[0];
        ctrl_model = sa3::load_gguf(cin.path.c_str(), DIT.backend);
        ctrl_cfg = sa3::ControlConfig::from(ctrl_model);
        if (ctrl_cfg.mode == "timeseries") {
            sa3::encode_timeseries_control_tokens(ctrl_model, ctrl_cfg, cin, T,
                                                  ctrl_cond_buf, ctrl_uncond_buf, ctrl_T);
        } else {
            const float v = cin.values.empty() ? 0.0f : cin.values[0];
            sa3::encode_scalar_control_tokens(ctrl_model, ctrl_cfg, v, cin.raw_units,
                                              ctrl_cond_buf, ctrl_uncond_buf, ctrl_T);
        }
        dit_ctrl.W = &ctrl_model;
        dit_ctrl.gain = cin.gain;
        dit_ctrl.active = (ctrl_T > 0);
        printf("control: loaded %s (mode=%s, field=%s, T_ctrl=%d, gain=%.2f)\n",
               cin.path.c_str(), ctrl_cfg.mode.c_str(), ctrl_cfg.field.c_str(), ctrl_T, cin.gain);
    }
    auto build_dit_graph = [&]() {
        double tp_dit = wall_time_s();
        x_in  = ggml_new_tensor_2d(dctx, GGML_TYPE_F32, dc.io, T);
        tfeat = ggml_new_tensor_1d(dctx, GGML_TYPE_F32, dc.time_dim);
        cross = ggml_new_tensor_2d(dctx, GGML_TYPE_F32, cond_dim, ctx_len);
        glob  = ggml_new_tensor_1d(dctx, GGML_TYPE_F32, cond_dim);
        pos_d = ggml_new_tensor_1d(dctx, GGML_TYPE_I32, S);
        ones  = ggml_new_tensor_1d(dctx, GGML_TYPE_F32, 1);
        for (ggml_tensor* t : {x_in, tfeat, cross, glob, pos_d, ones}) ggml_set_input(t);
        if (dit_ctrl.active) {
            dit_ctrl.tokens = ggml_new_tensor_2d(dctx, GGML_TYPE_F32, ctrl_cfg.control_dim, ctrl_T);
            ggml_set_input(dit_ctrl.tokens);
        }
        if (!localb.empty()) { local = ggml_new_tensor_2d(dctx, GGML_TYPE_F32, dc.local_dim, T); ggml_set_input(local); }
        if (!envS.empty()) {
            denv.eS = ggml_new_tensor_2d(dctx, GGML_TYPE_F32, 1, S);
            denv.eT = ggml_new_tensor_2d(dctx, GGML_TYPE_F32, 1, T);
            ggml_set_input(denv.eS); ggml_set_input(denv.eT);
        }
        if (use_lanes) {
            auto map_of = [&](size_t i) { return dit_passes_[i].fl.active ? &dit_passes_[i].fl.map : nullptr; };
            lane_in.resize(lanes.size());
            for (size_t k = 0; k < lanes.size(); k++) {
                LaneIn& li = lane_in[k];
                li.eb = sample_envelope(lanes[k].envelope, lane_peak[k]);
                double mean = 0.0;
                for (float v : li.eb) mean += v;
                li.eb_avg.assign(li.eb.size(), (float)(mean / std::max<size_t>(1, li.eb.size())));
            }
            if (params.lane_isolation > 0.0f) {
                iso_mask = ggml_new_tensor_2d(dctx, GGML_TYPE_F16, S, S);
                ggml_set_input(iso_mask);
                const int mem = dc.mem_tokens;
                iso_on.assign((size_t)S * S, ggml_fp32_to_fp16(0.0f));
                iso_off = iso_on;
                for (int i = mem; i < S; i++) for (int j = mem; j < S; j++) {
                    float d = 0.0f;
                    for (auto& li : lane_in) d += std::fabs(li.eb[i - mem] - li.eb[j - mem]);
                    iso_on[(size_t)i * S + j] = ggml_fp32_to_fp16(-params.lane_isolation * d);   // row = query
                }
                printf("lane isolation: bias %.2f per unit of lane-mix distance while sigma > %.2f\n",
                       params.lane_isolation, params.lane_isolation_until);
            }
            ggml_tensor* v0 = sa3::dit_forward(dctx, DIT, x_in, tfeat, cross, glob, pos_d, ones, dc, local, map_of(0),
                                               false, nullptr, iso_mask, nullptr, n_valid);
            ggml_tensor* acc = v0;
            for (size_t k = 0; k < lanes.size(); k++) {
                LaneIn& li = lane_in[k];
                li.e = ggml_new_tensor_2d(dctx, GGML_TYPE_F32, 1, T);
                ggml_set_input(li.e);
                if (!lanes[k].prompt.empty() && lanes[k].prompt != prompt) {
                    li.crossb = &lane_crossb.at(lanes[k].prompt);
                    li.cross = ggml_new_tensor_2d(dctx, GGML_TYPE_F32, cond_dim, ctx_len);
                    ggml_set_input(li.cross);
                }
                ggml_tensor* vk = sa3::dit_forward(dctx, DIT, x_in, tfeat, li.cross ? li.cross : cross, glob,
                                                   pos_d, ones, dc, local, map_of(k + 1), false, nullptr, iso_mask,
                                                   nullptr, n_valid);
                acc = ggml_add(dctx, acc, ggml_mul(dctx, ggml_sub(dctx, vk, v0), li.e));   // broadcast over io
            }
            vel = ggml_cont(dctx, acc);
        } else {
            vel = ggml_cont(dctx, sa3::dit_forward(dctx, DIT, x_in, tfeat, cross, glob, pos_d, ones, dc, local,
                                                   dit_functional_.active ? &dit_functional_.map : nullptr,
                                                   false, denv.eS ? &denv : nullptr, nullptr,
                                                   dit_ctrl.active ? &dit_ctrl : nullptr, n_valid));
        }
        ggml_set_output(vel);
        gf_dit = ggml_new_graph_custom(dctx, 32768 * (1 + lane_in.size()), false);
        ggml_build_forward_expand(gf_dit, vel);
        profile_log(prof, "dit_build", wall_time_s() - tp_dit);
        tp_dit = wall_time_s();
        alloc_dit.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(DIT.backend)));
        if (!alloc_dit || !ggml_gallocr_alloc_graph(alloc_dit.get(), gf_dit))
            throw std::runtime_error("DiT sampling graph allocation failed");
        profile_log(prof, "dit_alloc", wall_time_s() - tp_dit);
    };
    build_dit_graph();
    // Optional LatCH Training-Free Guidance heads (loaded on DIT.backend, reused across steps).
    struct ActiveLatch {
        std::unique_ptr<sa3::LatchRunner> runner;
        std::vector<float> target;   // [out_channels * T] in model domain
        float weight = 1.0f;
        int start_step = 0;
        int end_step = 0;
        std::vector<float> scale;   // per-step window-normalized weights (latch_guided.py:_window_scale)
        std::string loss_type;
    };
    std::vector<ActiveLatch> latches;
    if (!params.latch_guides.empty()) {
        auto latch_memory = std::make_shared<sa3::LatchMemory>();
        for (const auto& gs : params.latch_guides) {
            ActiveLatch al;
            al.runner = std::make_unique<sa3::LatchRunner>();
            al.runner->load(gs.path, DIT.backend);
            al.runner->build(T, latch_memory);
            const auto& lc = al.runner->cfg;
            std::vector<float> mapped(gs.values.size());
            for (size_t k = 0; k < gs.values.size(); k++) {
                mapped[k] = gs.raw_units
                    ? ((lc.norm.standardized && lc.norm.raw_std > 1e-8f)
                        ? (gs.values[k] - lc.norm.raw_mean) / lc.norm.raw_std : gs.values[k])
                    : sa3::control::norm_to_model(gs.values[k], lc.norm);
            }
            al.target = sa3::latch_guide::guide_target(mapped, lc.out_channels, T);
            al.weight = gs.weight;
            // Match latch_guided.py: int(num_steps * start_pct), int(num_steps * end_pct)
            al.start_step = (int)(gs.start_pct * (float)steps);
            al.end_step = (int)(gs.end_pct * (float)steps);
            al.scale = sa3::latch_guide::window_scale(sigmas, al.start_step, al.end_step, "alpha");
            al.loss_type = gs.loss_override.empty() ? lc.loss_type : gs.loss_override;
            if (!sa3::latch_guide::is_known_loss(al.loss_type))   // fail before sampling, not in the middle of it
                throw std::invalid_argument("latch: unknown loss type '" + al.loss_type + "' for " + gs.path);
            printf("latch: loaded %s (feat=%s, C=%d, T=%d, loss=%s, steps=[%d,%d))\n",
                   gs.path.c_str(), lc.feature_name.c_str(), lc.out_channels, T,
                   al.loss_type.c_str(), al.start_step, al.end_step);
            latches.push_back(std::move(al));
        }
    }
    const float auto_gain = latches.empty() ? 0.0f : latches[0].runner->cfg.default_gain;
    const float latch_rho = (params.latch_rho < 0.0f) ? auto_gain : params.latch_rho;
    const float latch_mu  = (params.latch_mu  < 0.0f) ? auto_gain : params.latch_mu;
    if (!latches.empty()) {
        printf("latch: guidance rho=%.3f%s mu=%.3f%s (per-guide weight is relative)\n",
               latch_rho, (params.latch_rho < 0.0f ? " [auto]" : ""),
               latch_mu,  (params.latch_mu  < 0.0f ? " [auto]" : ""));
    }
    std::vector<float> l_pred, l_up, l_gx, l_gsum, l_z0, l_zin, l_vguided;
    std::mt19937 latch_rng((uint32_t)(params.seed ^ 0x9e3779b9u));
    std::normal_distribution<float> latch_nd(0.0f, 1.0f);
    auto eval_latch_grad = [&](const std::vector<float>& xin, float tval, int step_i, std::vector<float>& gsum) {
        gsum.assign(xin.size(), 0.0f);
        bool any = false;
        for (auto& al : latches) {
            if (step_i < al.start_step || step_i >= al.end_step) continue;
            const float st = (step_i >= 0 && (size_t)step_i < al.scale.size()) ? al.scale[(size_t)step_i] : 0.0f;
            const float w = al.weight * st;
            if (w == 0.0f) continue;
            any = true;
            const auto& lc = al.runner->cfg;
            al.runner->forward(xin, tval, l_pred);
            sa3::latch_guide::criterion_and_grad(al.loss_type, l_pred, al.target,
                                                 lc.out_channels, T, lc.huber_beta, l_up);
            for (float& u : l_up) u *= w;
            al.runner->backward_vjp(xin, tval, l_up, l_gx);
            for (size_t j = 0; j < gsum.size(); j++) gsum[j] += l_gx[j];
        }
        return any;
    };
    std::vector<int32_t> posb(S); for (int i = 0; i < S; i++) posb[i] = i;
    const float one = 1.0f;
    std::vector<float> tf, vbuf(N), vbuf_unc, vcfg;   // vbuf = conditioned velocity; vcfg = guided (CFG)
    sampling::RfDpmppState dpmpp;
    dpmpp.log_snr_clamp = 1e-10f;   // stable_audio_3's sample_flow_dpmpp
    double dit_upload = 0.0, dit_compute = 0.0, dit_download_update = 0.0;
    bool dit_cancelled = false;
    for (int i = 0; i < steps; i++) {
        if (params.should_cancel && params.should_cancel()) { dit_cancelled = true; break; }
        if (scheduled) {
            auto next = lora_active_indices(dit_loras_want, sigmas[i]);
            if (next != active_indices) {
                // The graph references the current weights and functional constants.
                // Release it before either can be replaced, and keep only one graph resident.
                alloc_dit.reset();
                ggml_reset(dctx);
                prepare_interval_chain(next);
                build_dit_graph();
                active_indices = std::move(next);
            }
        }
        double ts = wall_time_s();
        iso_sigma = sigmas[i];
        ggml_backend_tensor_set(cross, crossb.data(), 0, crossb.size()*sizeof(float));
        ggml_backend_tensor_set(glob,  globb.data(),  0, globb.size()*sizeof(float));
        ggml_backend_tensor_set(pos_d, posb.data(),   0, posb.size()*sizeof(int32_t));
        ggml_backend_tensor_set(ones,  &one, 0, sizeof(float));
        if (local) ggml_backend_tensor_set(local, localb.data(), 0, localb.size()*sizeof(float));
        if (dit_ctrl.active && dit_ctrl.tokens)
            ggml_backend_tensor_set(dit_ctrl.tokens, ctrl_cond_buf.data(), 0, ctrl_cond_buf.size()*sizeof(float));
        set_env();
        set_lanes(false);
        parity.get("step" + std::to_string(i) + "_x.f32", host_x.data(), host_x.size());
        if (!latches.empty()) hold(sigmas[i]);     // stable_audio_3's guided sampler calls back before the head
        // LatCH Seam 1: variance guidance on host_x at true t = sigmas[i] before DiT forward.
        if (!latches.empty() && latch_rho > 0.0f) {
            if (eval_latch_grad(host_x, sigmas[i], i, l_gsum)) {
                for (float& g : l_gsum) g *= latch_rho;
                sa3::latch_guide::soft_clip_step(l_gsum, host_x, params.latch_softclip);
                for (size_t j = 0; j < host_x.size(); j++) host_x[j] -= l_gsum[j];
            }
        }
        ggml_backend_tensor_set(x_in,  host_x.data(), 0, N*sizeof(float));
        expo_features(sigmas[i], tf, dc.time_dim, dc.time_min_freq, dc.time_max_freq);
        ggml_backend_tensor_set(tfeat, tf.data(), 0, tf.size()*sizeof(float));
        dit_upload += wall_time_s() - ts;
        ts = wall_time_s();
        if (!compute_checked(DIT.backend, gf_dit, "DiT sampling step")) break;
        dit_compute += wall_time_s() - ts;
        ts = wall_time_s();
        ggml_backend_tensor_get(vel, vbuf.data(), 0, N*sizeof(float));   // conditioned velocity
        const float tcur = sigmas[i], tnext = sigmas[i+1];
        const float* v_use = vbuf.data();
        // classifier-free guidance: run the unconditioned pass and combine (gated to the cfg interval)
        if (do_cfg && tcur >= cfg_interval_min && tcur <= cfg_interval_max) {
            dit_download_update += wall_time_s() - ts;
            ts = wall_time_s();
            // re-upload every input (the graph may consume/reuse input buffers between computes),
            // swapping only the cross-attn cond to the unconditioned branch.
            ggml_backend_tensor_set(x_in,  host_x.data(), 0, N*sizeof(float));
            ggml_backend_tensor_set(tfeat, tf.data(), 0, tf.size()*sizeof(float));
            ggml_backend_tensor_set(glob,  globb.data(), 0, globb.size()*sizeof(float));
            ggml_backend_tensor_set(pos_d, posb.data(), 0, posb.size()*sizeof(int32_t));
            ggml_backend_tensor_set(ones,  &one, 0, sizeof(float));
            if (local) ggml_backend_tensor_set(local, localb.data(), 0, localb.size()*sizeof(float));
            if (dit_ctrl.active && dit_ctrl.tokens)
                ggml_backend_tensor_set(dit_ctrl.tokens, ctrl_uncond_buf.data(), 0, ctrl_uncond_buf.size()*sizeof(float));
            set_env();
            set_lanes(true);
            ggml_backend_tensor_set(cross, uncond_crossb.data(), 0, uncond_crossb.size()*sizeof(float));
            if (!compute_checked(DIT.backend, gf_dit, "DiT sampling step (unconditioned)")) break;
            dit_compute += wall_time_s() - ts;
            ts = wall_time_s();
            vbuf_unc.resize(N); vcfg.resize(N);
            ggml_backend_tensor_get(vel, vbuf_unc.data(), 0, N*sizeof(float));
            sa3::cfg_combine(vcfg, vbuf, vbuf_unc, host_x, N, dc.io, T, tcur,
                             cfg_scale, apg_scale, cfg_rescale, cfg_norm_threshold, n_valid);
            v_use = vcfg.data();
        }
        parity.put("step" + std::to_string(i) + "_x.f32", host_x.data(), host_x.size());
        parity.put("step" + std::to_string(i) + "_v.f32", v_use, (size_t)N);
        // LatCH Seam 2: mean guidance on clean estimate z0 at t=0 before sampler step.
        if (!latches.empty() && latch_mu > 0.0f) {
            l_z0.resize((size_t)N);
            for (int j = 0; j < N; j++) l_z0[(size_t)j] = host_x[(size_t)j] - tcur * v_use[j];
            bool guided_any = false;
            for (int it = 0; it < std::max(1, params.latch_n_iter); it++) {
                l_zin.resize((size_t)N);
                if (params.latch_gamma > 0.0f) {
                    for (int j = 0; j < N; j++) l_zin[(size_t)j] = l_z0[(size_t)j] + params.latch_gamma * latch_nd(latch_rng);
                } else {
                    l_zin = l_z0;
                }
                if (!eval_latch_grad(l_zin, 0.0f, i, l_gsum)) break;
                guided_any = true;
                for (float& g : l_gsum) g *= latch_mu;
                sa3::latch_guide::soft_clip_step(l_gsum, l_z0, params.latch_softclip);
                for (int j = 0; j < N; j++) l_z0[(size_t)j] -= l_gsum[(size_t)j];
            }
            if (guided_any) {
                const float denom = std::max(tcur, 1e-6f);
                l_vguided.resize((size_t)N);
                for (int j = 0; j < N; j++) l_vguided[(size_t)j] = (host_x[(size_t)j] - l_z0[(size_t)j]) / denom;
                v_use = l_vguided.data();
            }
        }
        // Kept frames are re-noised as each reference sampler does: on the x the ODE step starts from,
        // but after ping-pong's re-noising.
        const bool pingpong = sampler == sampling::Sampler::PingPong;
        std::vector<float> x_model;
        if (sampler == sampling::Sampler::Dpmpp && latches.empty() && !params.hold_depth.empty()) x_model = host_x;
        if (!pingpong && latches.empty()) hold(tcur);
        sampling::rf_sampler_step(sampler, host_x.data(), v_use,
                                  noise_steps ? stepnoise.data() + (size_t)i*N : nullptr,
                                  (size_t)N, tcur, tnext, dpmpp,
                                  x_model.empty() ? nullptr : x_model.data());
        if (pingpong) hold(tnext);
        if (params.fixed_prefix)
            sa3::sampling::rf_impose_prefix(host_x.data(), z_init.data(), prefix_noise.data(),
                                            prefix_noise.size(), tnext);
        dit_download_update += wall_time_s() - ts;
        if (params.on_progress)   // sampling spans 0..0.9 of the overall bar; callback overrides the printf
            params.on_progress({"sampling", i+1, steps, 0.9f * (float)(i+1) / (float)steps});
        else
            printf("  step %d/%d  t=%.4f%s\n", i+1, steps, tcur,
                   (do_cfg && tcur >= cfg_interval_min && tcur <= cfg_interval_max) ? "  (cfg)" : "");
        if (params.should_cancel && params.should_cancel()) { dit_cancelled = true; break; }
    }
    profile_log(prof, "dit_upload", dit_upload);
    profile_log(prof, "dit_compute", dit_compute);
    profile_log(prof, "dit_get_update", dit_download_update);
    profile_log(prof, "dit_total", wall_time_s() - t_dit_total);
    alloc_dit.reset();
    latches.clear();                               // the decoder needs the room
    graph_context.reset();
    if (!keep_models) { DIT.free(); dit_loras_.clear(); dit_merged_ = false;
                       dit_functional_.free(); dit_adapters_.clear(); free_dit_passes(); }   // DiT gone -> next gen reloads a clean base
    if (!backend_error.empty())
        throw_backend_failure();
    if (dit_cancelled)
        throw_cancelled_after_frugal_cleanup();

    auto set_residency = [&]() {
        if (!keep_models) {
            AE.free(); ae_applied_.clear();
            if (CD_) CD_->free();
            nets_resident_ = false;      // frugal: free everything -> reload next call
        } else {
            nets_resident_ = true;       // resident: keep for next call, destructor frees
        }
    };
    if (!params.decode) {
        set_residency();
        GenResult r;
        r.sample_rate = 44100;
        r.latent_sample_size = T;
        r.conditioning_seconds_total = conditioned_secs;
        r.conditioning_latent_frames = schedule_frames;
        r.sampler = sampler;
        r.latent = std::move(host_x);
        r.latent_channels = dc.io;
        r.loudness = make_loudness_meta(params.loudness);
        if (params.on_progress) params.on_progress({"done", steps, steps, 1.0f});
        return r;
    }

    // Load SAME for decode. DiT was freed above when !keep_models, freeing ~3.0 GB for
    // SAME's ~1.6 GB. For keep_models=true, AE is already resident from the init-encode
    // phase or the prior generate() call.
    if (!AE.ctx) AE = load_gguf(paths_.same.c_str(), backend_);
    ensure_ae_loras(AE);
    throw_if_cancelled(params.should_cancel);

    parity.get("latent.f32", host_x.data(), host_x.size());
    parity.put("latent.f32", host_x.data(), host_x.size());
    LoudnessMeta loudness_meta = make_loudness_meta(params.loudness);
    std::vector<float> sampled_latent = host_x;
    apply_latent_loudness(host_x, params.loudness, loudness_meta);
    if (params.should_cancel && params.should_cancel())
        throw_cancelled_after_frugal_cleanup();

    // ---------- decode -> samples ----------
    int n_ch = 0, n_samp = 0;
    std::vector<float> ab = decode_frames(host_x.data(), T, decode_chunk_size, decode_overlap,
                                          {params.should_cancel, params.on_progress, release_all_for_frugal_cancel},
                                          n_ch, n_samp);

    set_residency();

    // Masked frames decode to garbage; stable_audio_3 mutes them. Only heard when the caller asks for
    // more output than the conditioned length plus headroom.
    if (n_valid > 0)
        for (int64_t from = (int64_t)n_valid * samples_per_frame, c = 0; c < n_ch; c++)
            for (int64_t i = from; i < n_samp; i++) ab[(size_t)(c*n_samp + i)] = 0.0f;

    // truncate the padded canvas back to the requested length (planar -> compact each channel)
    int out_n_samp = has_init && !inpaint ? init_src_n : eff_frames * sc.patch_size * sc.output_seg;
    if (params.target_n_samp > 0) out_n_samp = params.target_n_samp;
    if (out_n_samp != n_samp) {
        std::vector<float> tr((size_t)out_n_samp * n_ch, 0.0f);
        const int copy_n = std::min(out_n_samp, n_samp);
        for (int c = 0; c < n_ch; c++)
            memcpy(&tr[(size_t)c*out_n_samp], &ab[(size_t)c*n_samp], (size_t)copy_n*sizeof(float));
        ab = std::move(tr);
    }
    if (splice_source)
        splice_continuation_source(ab, out_n_samp, n_ch, init_audio.data(), init_src_n, init_L,
                                   n_ch, mask_start, 44100, params.splice, splice_meta);
    if (splice_meta.applied)
        printf("continue splice: kept 0-%.3fs, xfade %.0fms, gain %.3f\n",
               splice_meta.splice_end_seconds, splice_meta.xfade_applied * 1000.0f, splice_meta.gain);

    apply_audio_loudness(ab, params.loudness, loudness_meta);

    if (params.on_progress) params.on_progress({"done", steps, steps, 1.0f});

    GenResult r;
    r.samples = std::move(ab);
    r.n_samp = out_n_samp;
    r.n_ch = n_ch;
    r.sample_rate = 44100;
    r.loudness = loudness_meta;
    r.splice = splice_meta;
    r.prefix_latent_tokens = prefix_tokens;
    r.latent_sample_size = T;
    r.conditioning_seconds_total = conditioned_secs;
    r.conditioning_latent_frames = schedule_frames;
    r.sampler = sampler;
    r.latent = std::move(sampled_latent);
    r.latent_channels = dc.io;
    return r;
}

} // namespace sa3

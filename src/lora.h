// lora.h — runtime LoRA/DoRA adapters for sa3.cpp.
//
// Adapters are applied in WEIGHT SPACE: for every targeted base weight W0 we recompute
// an effective weight W_eff = f(W0; A,B,magnitude,strength) and register it as an override
// on the base GgufModel (so the existing graph uses it via W.get()). This is done once per
// strength setting (the transform doesn't depend on activations), which both matches the
// PyTorch parametrization and is far cheaper than a per-step graph op. Multiple adapters
// COMPOSE IN ORDER (each reads the previous adapter's W_eff) — DoRA is non-commutative.
//
// dora-rows (our ckpts): V = W0 + (alpha/rank)*strength*(B@A);
//                        W_eff = magnitude[:,None] * V / (rownorm(V, over in) + 1e-12).
// plain lora:            W_eff = W0 + (alpha/rank)*strength*(B@A).  (additive, commutative)
#pragma once

#include "lora_filter.h"
#include "dit.h"          // DitLora / DitLoraParam, for the functional (unmerged) path below
#include "lora_legacy.h"
#include "ggml.h"
#include "gguf_model.h"
#include "utf8_path.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace sa3 {

struct LoraInterval {
    float min = 0.0f;
    float max = 1.0f;

    bool valid() const { return 0.0f <= min && min <= max && max <= 1.0f; }
    bool contains(float sigma) const { return min <= sigma && sigma <= max; }
    bool restricted() const { return min != 0.0f || max != 1.0f; }
};

inline constexpr const char* kLoraIntervalError = "LoRA interval requires 0 <= min <= max <= 1";
inline constexpr const char* kLoraIntervalAutomationError = "LoRA intervals require generation without LoRA automation";

struct LoraSpec {
    std::string path;
    float strength = 1.0f;
    std::vector<std::string> excluded_layers = {};
    LoraInterval interval = {};

    // Resident weights depend on the applied chain. The scheduler selects that chain by interval.
    bool operator==(const LoraSpec& other) const {
        return path == other.path && strength == other.strength && excluded_layers == other.excluded_layers;
    }
};

inline std::vector<size_t> lora_active_indices(const std::vector<LoraSpec>& specs, float sigma) {
    std::vector<size_t> active;
    for (size_t i = 0; i < specs.size(); ++i) {
        if (specs[i].interval.contains(sigma)) active.push_back(i);
    }
    return active;
}

struct LoraAdapter {
    GgufModel   gguf;
    std::string type;       // "lora" | "dora-rows" | ...
    // Which network this adapts: "dit" (default), "decoder" or "encoder". Carried by the
    // checkpoint rather than chosen by a flag, so one --lora accepts any of them and a file
    // cannot be pointed at the wrong net by mistake. Absent means "dit", which is every adapter
    // published before the field existed.
    std::string target = "dit";
    int         rank = 0;
    float       alpha = 0.0f;
    float       strength = 1.0f;
    std::vector<std::string> excluded_layers;
};

inline bool lora_active_on(const LoraAdapter& a, const std::string& stem) {
    return a.strength != 0.0f && !lora_layer_excluded(stem, a.excluded_layers);
}

// True if this adapter belongs on the autoencoder rather than the DiT.
inline bool lora_targets_autoencoder(const LoraAdapter& a) {
    return a.target == "decoder" || a.target == "encoder";
}

// Read just `lora.target` from an adapter file: header and KV store only, no tensor data and no
// backend allocation. Routing has to happen before either base is chosen, and loading every
// adapter twice to find out where it goes is a waste an embedded host pays for.
inline std::string lora_target_of(const char* path) {
    ggml_context* ctx = nullptr;
    gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/&ctx };
    gguf_context* g = gguf_init_from_file(path, gp);
    if (!g) throw std::runtime_error("[lora] failed to open " + std::string(path));
    const int i = gguf_find_key(g, "lora.target");
    std::string t = i < 0 ? "dit" : gguf_get_val_str(g, i);
    gguf_free(g);
    if (ctx) ggml_free(ctx);
    if (t != "dit" && t != "decoder" && t != "encoder")
        throw std::runtime_error("[lora] " + std::string(path) + " declares lora.target '" + t +
                                 "'; expected dit, decoder or encoder");
    return t;
}

// Read just `lora.adapter_type`, resolving a legacy "dora" the way load_lora does but from tensor
// shapes alone, so a host can ask what an adapter is without loading it.
inline std::string lora_family_of(const char* path) {
    ggml_context* ctx = nullptr;
    gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/&ctx };
    gguf_context* g = gguf_init_from_file(path, gp);
    if (!g) throw std::runtime_error("[lora] failed to open " + std::string(path));
    const auto release = [&]() { gguf_free(g); if (ctx) ggml_free(ctx); };
    try {
        const int i = gguf_find_key(g, "lora.adapter_type");
        std::string type = i < 0 ? "lora" : gguf_get_val_str(g, i);
        if (type == "dora") {
            std::vector<LegacyDoraShape> shapes;
            const std::string suffix = ".magnitude";
            for (int k = 0; k < (int)gguf_get_n_tensors(g); k++) {
                const std::string name = gguf_get_tensor_name(g, k);
                if (name.size() < suffix.size() ||
                    name.compare(name.size()-suffix.size(), suffix.size(), suffix) != 0) continue;
                const std::string stem = name.substr(0, name.size()-suffix.size());
                ggml_tensor* A = ggml_get_tensor(ctx, (stem + ".lora_A").c_str());
                ggml_tensor* B = ggml_get_tensor(ctx, (stem + ".lora_B").c_str());
                ggml_tensor* m = ggml_get_tensor(ctx, name.c_str());
                if (!A || !B || !m) continue;
                shapes.push_back({A->ne[0], B->ne[1], ggml_nelements(m),
                                  m->ne[0] == 1 && m->ne[1] > 1 ? 1 : -1});
            }
            type = resolve_legacy_dora(shapes);
        }
        release();
        return type;
    } catch (...) {
        release();
        throw;
    }
}

inline LoraAdapter load_lora(const char* path, float strength = 1.0f, ggml_backend_t backend = nullptr) {
    LoraAdapter a;
    a.gguf = load_gguf(path, backend);   // load onto the base's backend so the GPU apply graph can read it
    int ti = gguf_find_key(a.gguf.gguf, "lora.adapter_type");
    a.type     = ti < 0 ? "lora" : gguf_get_val_str(a.gguf.gguf, ti);
    if (a.type == "dora") {
        // Also accept already-converted migration copies. Requiring users to
        // reimport would strand adapters whose original file is unavailable.
        std::vector<LegacyDoraShape> shapes;
        for (const auto& kv : a.gguf.tensors) {
            const std::string suffix = ".magnitude";
            if (kv.first.size() < suffix.size() ||
                kv.first.compare(kv.first.size()-suffix.size(), suffix.size(), suffix) != 0) continue;
            const auto stem = kv.first.substr(0, kv.first.size()-suffix.size());
            if (!a.gguf.has(stem + ".lora_A") || !a.gguf.has(stem + ".lora_B")) continue;
            auto* A = a.gguf.get(stem + ".lora_A");
            auto* B = a.gguf.get(stem + ".lora_B");
            auto* m = kv.second;
            shapes.push_back({A->ne[0], B->ne[1], ggml_nelements(m),
                              m->ne[0] == 1 && m->ne[1] > 1 ? 1 : -1});
        }
        // Square-only flattened magnitudes retain the legacy Gary/Python rows
        // default. Gary's previous trainer always used row-normalized DoRA.
        a.type = resolve_legacy_dora(shapes);
    }
    int gi = gguf_find_key(a.gguf.gguf, "lora.target");
    a.target   = gi < 0 ? "dit" : gguf_get_val_str(a.gguf.gguf, gi);
    if (a.target != "dit" && a.target != "decoder" && a.target != "encoder")
        throw std::runtime_error("[lora] " + std::string(path) + " declares lora.target '" +
                                 a.target + "'; expected dit, decoder or encoder");
    a.rank     = (int)a.gguf.u32("lora.rank");
    a.alpha    = a.gguf.f32("lora.alpha");
    a.strength = strength;
    return a;
}

inline LoraAdapter load_lora(const LoraSpec& spec, ggml_backend_t backend) {
    LoraAdapter adapter = load_lora(spec.path.c_str(), spec.strength, backend);
    adapter.excluded_layers = spec.excluded_layers;
    return adapter;
}

// Read any tensor (F32, F16, or a quantized type) into an F32 host buffer.
inline void read_to_f32(ggml_tensor* t, std::vector<float>& dst) {
    const int64_t n = ggml_nelements(t);
    dst.resize(n);
    if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(n);
        ggml_backend_tensor_get(t, tmp.data(), 0, n*sizeof(ggml_fp16_t));
        ggml_fp16_to_fp32_row(tmp.data(), dst.data(), n);
    } else if (ggml_is_quantized(t->type)) {
        // Pull the packed bytes down and unpack with the type's own reference dequantizer.
        // Asking ggml_backend_tensor_get for n floats would over-read the tensor (a Q4_K row
        // is ~0.56 bytes/element) and trip its bounds assert.
        const size_t nbytes = ggml_nbytes(t);
        std::vector<char> raw(nbytes);
        ggml_backend_tensor_get(t, raw.data(), 0, nbytes);
        const ggml_type_traits* tr = ggml_get_type_traits(t->type);
        const int64_t ne0 = t->ne[0], rows = n / ne0;
        const size_t row_bytes = ggml_row_size(t->type, ne0);
        for (int64_t r = 0; r < rows; r++)
            tr->to_float(raw.data() + (size_t)r*row_bytes, dst.data() + r*ne0, ne0);
    } else {
        ggml_backend_tensor_get(t, dst.data(), 0, n*sizeof(float));
    }
}
// Write an F32 host buffer into a tensor of t->type — keeps W_eff at the base dtype.
//
// F32/F16 are direct. A QUANTIZED target is re-packed with the type's own quantizer, which
// means W_eff is quantized a SECOND time: the base was quantized once from the original f32
// weights, and this rounds the adapted result again. That is a real cost, and it is why the
// DiT prefers the functional path below — there W is never rewritten at all.
//
// It is offered anyway because the autoencoder has no functional path: same_decode/same_encode
// fold W into mul_mat the same way the DiT does, but nothing hands them adapter tensors, so a
// quantized AE could otherwise carry no adapter whatsoever. Merging also suits the AE better
// than it suits the DiT — the AE is loaded and freed repeatedly within a single request, and a
// merged adapter costs no resident memory and no per-step work.
//
// Anything this cannot pack is a hard error rather than a short write. The old else-branch sent
// n*sizeof(float) into a Q4_K buffer (~0.56 bytes/element), writing ~7x the tensor's size --
// a heap overrun that would have reported as a successful merge.
inline void write_from_f32(ggml_tensor* t, const std::vector<float>& src) {
    const int64_t n = ggml_nelements(t);
    if (t->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(n);
        ggml_fp32_to_fp16_row(src.data(), tmp.data(), n);
        ggml_backend_tensor_set(t, tmp.data(), 0, n*sizeof(ggml_fp16_t));
    } else if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, src.data(), 0, n*sizeof(float));
    } else if (ggml_is_quantized(t->type)) {
        const int64_t ne0 = t->ne[0], rows = n / ne0;
        if (ggml_quantize_requires_imatrix(t->type))
            throw std::runtime_error(
                std::string("[lora] cannot merge into ") + ggml_type_name(t->type) +
                ": quantizing it needs an importance matrix. Use an f16 base for this set.");
        if (ne0 % (int64_t)ggml_blck_size(t->type) != 0)
            throw std::runtime_error(
                std::string("[lora] cannot merge into ") + ggml_type_name(t->type) +
                ": row length " + std::to_string(ne0) + " is not a multiple of its block size " +
                std::to_string(ggml_blck_size(t->type)) + ".");
        const size_t nbytes = ggml_nbytes(t);
        std::vector<char> raw(nbytes);
        const size_t wrote = ggml_quantize_chunk(t->type, src.data(), raw.data(), 0, rows, ne0, nullptr);
        if (wrote != nbytes)
            throw std::runtime_error("[lora] requantize produced " + std::to_string(wrote) +
                                     " bytes for a tensor holding " + std::to_string(nbytes));
        ggml_backend_tensor_set(t, raw.data(), 0, nbytes);
    } else {
        throw std::runtime_error(std::string("[lora] no write path for tensor type ") +
                                 ggml_type_name(t->type));
    }
}

// GPU/graph path handles additive lora + dora-rows (covers our DoRA adapters). The
// column-norm / -xs families stay on the host fallback (rare; no trained test adapters).
inline bool lora_graph_ok(const std::vector<LoraAdapter>& adapters) {
    for (auto& a : adapters) if (a.type != "lora" && a.type != "dora-rows") return false;
    return true;
}

// ...and only if the base is not quantized. The graph path reads W through ggml_cast and writes
// W_eff back through ggml_cpy, and neither has a k-quant route: see the note above the functional
// path below. The CPU backend implements f32 -> k-quant copies, so the graph path happens to
// survive there and this looked fine on CUDA/CPU; Metal implements CPY from F32 only to
// F32/F16/BF16/Q8_0/Q4_0/Q4_1/Q5_0/Q5_1/IQ4_NL/I32, so a Q4_K base aborts the graph with
// "unsupported op 'CPY'". apply_loras_host re-packs with the type's own quantizer and is the
// path meant for this, so choose on the base's dtype rather than the adapter type alone.
inline bool lora_base_needs_host(const GgufModel& base, const std::vector<std::string>& targets) {
    for (const std::string& wname : targets) {
        auto it = base.tensors.find(wname);
        if (it != base.tensors.end() && ggml_is_quantized(it->second->type)) return true;
    }
    return false;
}

// Build one ggml graph that recomputes every W_eff and run it on base.backend (GPU when CUDA).
//   delta = B@A ; V = W + (alpha/rank)*strength*delta ;
//   dora-rows: W_eff = magnitude[:,None] * V / ||V||_row  (= magnitude * rms_norm(V)/sqrt(in)).
// W_eff is written back IN-PLACE over the base weight (cast(W0) reads it once up front, the final
// ggml_cpy writes it last — no aliasing), so there's no second copy of the model in VRAM. Adapters
// must already be loaded on base.backend (load_lora(..., base.backend)).
inline void apply_loras_graph(GgufModel& base, std::vector<LoraAdapter>& adapters,
                              const std::vector<std::string>& targets) {
    // The merge graph grows with each active adapter on each weight. A fixed
    // 20 nodes per target only covered two DoRAs; three overflowed on real
    // models, even though small fixtures fit inside the extra 64 nodes.
    // Budget the cast/copy plus each chain member, with room for ggml views
    // and tensor metadata. Unmatched and zero-strength adapters add no ops.
    size_t nn = targets.size()*4 + 64;
    for (const auto& wname : targets) {
        const std::string stem = wname.substr(0, wname.size()-7);
        for (const auto& a : adapters) {
            if (!a.gguf.has(stem + ".lora_A") || !lora_active_on(a, stem)) continue;
            nn += a.type == "dora-rows" ? 12 : 8;
        }
    }
    ggml_init_params ip = { nn*ggml_tensor_overhead() + ggml_graph_overhead_custom(nn, false) + (1<<20), nullptr, true };
    ggml_context* ctx = ggml_init(ip);
    ggml_cgraph* gf = ggml_new_graph_custom(ctx, nn, false);
    for (auto& wname : targets) {
        std::string stem = wname.substr(0, wname.size()-7);
        ggml_tensor* W0 = base.tensors[wname];
        const int64_t in = W0->ne[0], out = W0->ne[1];
        ggml_tensor* Wc = ggml_cast(ctx, W0, GGML_TYPE_F32);                          // running weight [in,out] (f32 copy)
        for (auto& a : adapters) {
            if (!a.gguf.has(stem + ".lora_A") || !lora_active_on(a, stem)) continue;
            ggml_tensor* A = a.gguf.get(stem+".lora_A");                              // [in, rank]
            ggml_tensor* B = a.gguf.get(stem+".lora_B");                              // [rank, out]
            ggml_tensor* delta = ggml_mul_mat(ctx, ggml_cont(ctx, ggml_transpose(ctx, A)), B); // [in,out]
            ggml_tensor* V = ggml_add(ctx, Wc, ggml_scale(ctx, delta, (a.alpha/a.rank)*a.strength));
            if (a.type == "dora-rows") {
                ggml_tensor* mag = ggml_reshape_2d(ctx, a.gguf.get(stem+".magnitude"), 1, out); // [1,out]
                ggml_tensor* Vn = ggml_scale(ctx, ggml_rms_norm(ctx, V, 1e-12f), 1.0f/sqrtf((float)in));
                Wc = ggml_mul(ctx, Vn, mag);
            } else {
                Wc = V;                                                               // additive lora
            }
        }
        ggml_build_forward_expand(gf, ggml_cpy(ctx, Wc, W0));                         // write W_eff back over W0
    }
    ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(base.backend));
    ggml_gallocr_alloc_graph(alloc, gf);
    ggml_backend_graph_compute(base.backend, gf);
    ggml_gallocr_free(alloc); ggml_free(ctx);
}

// One adapter in a host-side chain: its family and scale, and a reader for its factors that
// returns false when the adapter does not carry the named tensor.
struct LoraHostTerm {
    std::string type;
    int   rank = 0;
    float alpha = 0.0f, strength = 1.0f;
    std::function<bool(const std::string& name, std::vector<float>& dst)> read;
    const std::vector<std::string>* excluded_layers = nullptr;
};

// W_eff of one target on the host, in place: w is row-major w[o*in+i] and each term composes
// over the previous one's result, in order (all 8 adapter families):
//   delta = B@A  (standard)  or  U@M_xs@V^T  (-xs);  V = W + (alpha/rank)*strength*delta;
//   then a per-type post-transform (additive / dora-rows / dora-cols / bora). Spec: lora_spec_test.py.
inline void lora_chain_host(std::vector<float>& w, int in, int out, const std::string& stem,
                            const std::vector<LoraHostTerm>& terms) {
    std::vector<float> A, B, U, Vm, M, mv, dl, Vb, mag, magc, inter, coln;
    auto need = [](const LoraHostTerm& a, const std::string& n, std::vector<float>& dst) {
        if (!a.read(n, dst)) throw std::runtime_error("[lora] missing tensor: " + n);
    };
    for (const LoraHostTerm& a : terms) {
        if (a.strength == 0.0f || (a.excluded_layers && lora_layer_excluded(stem, *a.excluded_layers)))
            continue;
        const bool xs = a.read(stem + ".M_xs", M);
        if (!xs && !a.read(stem + ".lora_A", A)) continue;                // not targeted
        const float sc = (a.alpha / a.rank) * a.strength;

        dl.assign((size_t)out*in, 0.0f);                                  // delta[o*in + i]
        if (xs) {                                                         // delta = U @ M_xs @ V^T
            need(a, stem+".U", U); need(a, stem+".V", Vm);
            const int rk = a.rank;
            mv.assign((size_t)rk*in, 0.0f);                               // mv[a,i] = sum_b M[a,b]*V[i,b]
            for (int aa = 0; aa < rk; aa++) for (int i = 0; i < in; i++) {
                float s = 0; const float* Mr = &M[(size_t)aa*rk]; const float* Vi = &Vm[(size_t)i*rk];
                for (int b = 0; b < rk; b++) s += Mr[b]*Vi[b]; mv[(size_t)aa*in+i] = s;
            }
            for (int o = 0; o < out; o++) { const float* Uo = &U[(size_t)o*rk]; float* dlo = &dl[(size_t)o*in];
                for (int aa = 0; aa < rk; aa++) { const float u = Uo[aa]; const float* mva = &mv[(size_t)aa*in];
                    for (int i = 0; i < in; i++) dlo[i] += u*mva[i]; } }
        } else {                                                          // delta = B @ A
            need(a, stem+".lora_B", B);
            const int rk = a.rank;
            for (int o = 0; o < out; o++) { const float* Bo = &B[(size_t)o*rk]; float* dlo = &dl[(size_t)o*in];
                for (int r = 0; r < rk; r++) { const float b = Bo[r]; const float* Ar = &A[(size_t)r*in];
                    for (int i = 0; i < in; i++) dlo[i] += b*Ar[i]; } }
        }
        Vb.resize((size_t)out*in);
        for (size_t k = 0; k < Vb.size(); k++) Vb[k] = w[k] + sc*dl[k];   // V = W + sc*delta

        const std::string& ty = a.type;
        if (ty == "lora" || ty == "lora-xs") {                            // additive
            w.swap(Vb);
        } else if (ty == "dora-rows" || ty == "dora-rows-xs") {           // row norm + magnitude[out]
            need(a, stem+".magnitude", mag);
            for (int o = 0; o < out; o++) { const float* Vo = &Vb[(size_t)o*in]; float* wo = &w[(size_t)o*in];
                double s = 0; for (int i = 0; i < in; i++) s += (double)Vo[i]*Vo[i];
                const float inv = mag[o]/(float)(std::sqrt(s)+1e-12);
                for (int i = 0; i < in; i++) wo[i] = Vo[i]*inv; }
        } else if (ty == "dora-cols" || ty == "dora-cols-xs") {           // col norm + magnitude[in]
            need(a, stem+".magnitude", mag);
            coln.assign(in, 0.0);
            for (int o = 0; o < out; o++) for (int i = 0; i < in; i++) coln[i] += Vb[(size_t)o*in+i]*Vb[(size_t)o*in+i];
            for (int i = 0; i < in; i++) coln[i] = std::sqrt(coln[i]) + 1e-12f;
            for (int o = 0; o < out; o++) for (int i = 0; i < in; i++) w[(size_t)o*in+i] = mag[i]*Vb[(size_t)o*in+i]/coln[i];
        } else if (ty == "bora" || ty == "bora-xs") {                     // row-norm*mag_r, then col-norm*mag_c
            need(a, stem+".magnitude_r", mag); need(a, stem+".magnitude_c", magc);
            inter.resize((size_t)out*in);
            for (int o = 0; o < out; o++) { const float* Vo = &Vb[(size_t)o*in];
                double s = 0; for (int i = 0; i < in; i++) s += (double)Vo[i]*Vo[i];
                const float invr = mag[o]/(float)(std::sqrt(s)+1e-12);
                for (int i = 0; i < in; i++) inter[(size_t)o*in+i] = Vo[i]*invr; }
            coln.assign(in, 0.0);
            for (int o = 0; o < out; o++) for (int i = 0; i < in; i++) coln[i] += inter[(size_t)o*in+i]*inter[(size_t)o*in+i];
            for (int i = 0; i < in; i++) coln[i] = std::sqrt(coln[i]) + 1e-12f;
            for (int o = 0; o < out; o++) for (int i = 0; i < in; i++) w[(size_t)o*in+i] = magc[i]*inter[(size_t)o*in+i]/coln[i];
        } else {
            throw std::runtime_error("[lora] unknown adapter_type '" + ty + "'");
        }
    }
}

inline std::vector<LoraHostTerm> lora_host_terms(std::vector<LoraAdapter>& adapters) {
    std::vector<LoraHostTerm> terms;
    for (auto& a : adapters)
        terms.push_back({a.type, a.rank, a.alpha, a.strength,
                         [&a](const std::string& n, std::vector<float>& dst) {
                             if (!a.gguf.has(n)) return false;
                             read_to_f32(a.gguf.get(n), dst);
                             return true;
                         }, &a.excluded_layers});
    return terms;
}

// Host fallback: compute W_eff per target with plain loops (all 8 adapter families), in place.
inline void apply_loras_host(GgufModel& base, std::vector<LoraAdapter>& adapters,
                             const std::vector<std::string>& targets) {
    const std::vector<LoraHostTerm> terms = lora_host_terms(adapters);
    std::vector<float> w;
    for (const std::string& wname : targets) {
        const std::string stem = wname.substr(0, wname.size()-7);
        ggml_tensor* W0 = base.tensors[wname];
        read_to_f32(W0, w);                                                  // w[o*in + i] (handles f16 base)
        lora_chain_host(w, (int)W0->ne[0], (int)W0->ne[1], stem, terms);
        write_from_f32(W0, w);                                               // write W_eff back over W0 (in place)
    }
}

// Adapt a weight that lives outside the adapters' own base gguf -- the seconds_total
// conditioner's projection "te.secs", which stable_audio_3 adapts alongside the DiT -- straight
// from the adapter files, reading only that target's tensors. w is row-major [out, in]. Returns
// whether any file carried the target; files converted before such targets were kept carry none
// and leave w as it was.
inline bool lora_apply_host_from_files(const std::vector<std::pair<std::string, float>>& files,
                                       const std::string& stem, std::vector<float>& w, int in, int out) {
    std::vector<gguf_context*> open;
    auto close_all = [&]() { for (gguf_context* g : open) gguf_free(g); };
    std::vector<LoraHostTerm> terms;
    try {
        for (const auto& fs : files) {
            gguf_init_params gp = { /*no_alloc=*/true, /*ctx=*/nullptr };
            gguf_context* g = gguf_init_from_file(fs.first.c_str(), gp);
            if (!g) throw std::runtime_error("[lora] failed to open " + fs.first);
            open.push_back(g);
            if (gguf_find_tensor(g, (stem + ".lora_A").c_str()) < 0 &&
                gguf_find_tensor(g, (stem + ".M_xs").c_str()) < 0) continue;
            const int ti = gguf_find_key(g, "lora.adapter_type");
            const int ri = gguf_find_key(g, "lora.rank"), ai = gguf_find_key(g, "lora.alpha");
            if (ri < 0 || ai < 0) throw std::runtime_error("[lora] " + fs.first + " has no lora.rank/lora.alpha");
            const std::string path = fs.first;
            LoraHostTerm t{ti < 0 ? "lora" : gguf_get_val_str(g, ti), (int)gguf_get_val_u32(g, ri),
                           gguf_get_val_f32(g, ai), fs.second,
                           [g, path](const std::string& n, std::vector<float>& dst) {
                               const int64_t id = gguf_find_tensor(g, n.c_str());
                               if (id < 0) return false;
                               if (gguf_get_tensor_type(g, id) != GGML_TYPE_F32)
                                   throw std::runtime_error("[lora] " + n + " in " + path + " is not f32");
                               const size_t bytes = gguf_get_tensor_size(g, id);
                               dst.resize(bytes / sizeof(float));
                               std::ifstream f(utf8_path(path), std::ios::binary);
                               f.seekg((std::streamoff)(gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id)));
                               f.read(reinterpret_cast<char*>(dst.data()), (std::streamsize)bytes);
                               if (!f) throw std::runtime_error("[lora] short read of " + n + " in " + path);
                               return true;
                           }};
            if (t.type == "dora") {                  // legacy name: the magnitude's length says which
                std::vector<float> m;
                const bool cols = t.read(stem + ".magnitude", m) && (int)m.size() == in && in != out;
                t.type = cols ? "dora-cols" : "dora-rows";
            }
            terms.push_back(std::move(t));
        }
        if (!terms.empty()) lora_chain_host(w, in, out, stem, terms);
    } catch (...) {
        close_all();
        throw;
    }
    close_all();
    return !terms.empty();
}

// An adapter targets `wname` only if its factors have the base weight's shape.
//
// Name matching alone is not enough, because the AE variants SHARE A NAMESPACE: SAME-L and
// SAME-S both name their blocks "ae.dec.<i>.<...>", so a SAME-L adapter lands on 25 of SAME-S's
// tensor names, 24 of them at a different width (e.g. ae.dec.0.ff.out is 4608x1536 on SAME-L and
// 2304x768 on SAME-S). That case does NOT crash on its own: the apply loops take `in`/`out` from
// the BASE, so they read the larger adapter at the wrong stride, stay inside its allocation, and
// write plausible garbage into 24 weights. The published guidance -- "loading this on SAME-S
// will not error, it will just sound wrong" -- is exactly this, and it is cheap to refuse.
//
// Checked against the factor shapes rather than a declared base_model string, so it also covers
// adapters converted before that key existed, and rank disagreeing with the metadata.
inline bool lora_target_shape_ok(const LoraAdapter& a, const std::string& stem, ggml_tensor* W,
                                 std::string& why) {
    const int64_t in = W->ne[0], out = W->ne[1];
    auto bad = [&](const std::string& m) { why = stem + ": " + m; return false; };
    if (a.gguf.has(stem + ".M_xs")) {
        ggml_tensor* U = a.gguf.get(stem + ".U");
        ggml_tensor* V = a.gguf.get(stem + ".V");
        if (!U || !V) return bad("-xs adapter is missing its U/V bases");
        if (V->ne[0] != a.rank || V->ne[1] != in) return bad("V is not [rank, in] for this weight");
        if (U->ne[0] != a.rank || U->ne[1] != out) return bad("U is not [rank, out] for this weight");
        return true;
    }
    ggml_tensor* A = a.gguf.get(stem + ".lora_A");
    ggml_tensor* B = a.gguf.get(stem + ".lora_B");
    if (!A || !B) return bad("adapter has lora_A without lora_B, or vice versa");
    if (A->ne[0] != in)  return bad("lora_A width " + std::to_string(A->ne[0]) +
                                    " != base in " + std::to_string(in));
    if (B->ne[1] != out) return bad("lora_B height " + std::to_string(B->ne[1]) +
                                    " != base out " + std::to_string(out));
    if (A->ne[1] != a.rank || B->ne[0] != a.rank)
        return bad("factors disagree with declared rank " + std::to_string(a.rank));
    return true;
}

// Apply `adapters` (in order) to `base`, updating every targeted weight in place. Dispatches to
// the GPU/graph path for additive+dora-rows, else the host fallback. Returns true if weights changed.
inline bool apply_loras(GgufModel& base, std::vector<LoraAdapter>& adapters) {
    std::vector<std::string> targets;
    for (auto& kv : base.tensors) {
        const std::string& wname = kv.first;
        if (wname.size() < 7 || wname.compare(wname.size()-7, 7, ".weight") != 0) continue;
        std::string stem = wname.substr(0, wname.size()-7);
        bool targeted = false;
        for (auto& a : adapters) {
            if (!a.gguf.has(stem + ".lora_A") && !a.gguf.has(stem + ".M_xs")) continue;
            if (!lora_active_on(a, stem)) continue;
            std::string why;
            if (!lora_target_shape_ok(a, stem, kv.second, why))
                throw std::runtime_error(
                    "[lora] adapter does not fit this base -- " + why +
                    ". SAME-L and SAME-S share tensor names, so an adapter for the other "
                    "variant matches by name and would silently corrupt these weights.");
            targeted = true;
        }
        if (targeted) targets.push_back(wname);
    }
    if (targets.empty()) return false;
    const bool host = !lora_graph_ok(adapters) || lora_base_needs_host(base, targets);
    if (host) apply_loras_host(base, adapters, targets);
    else apply_loras_graph(base, adapters, targets);
    return true;
}

// ---------------------------------------------------------------------------------------
// Functional (graph-time) adapters — the path that works over a QUANTIZED base.
//
// apply_loras above rewrites W in place, which needs to read W out and write W_eff back.
// Neither has a route for k-quant types: the graph path dies in ggml_cast (no q6_K->f32 cpy)
// and the host path cannot re-pack an f32 result into Q4_K storage. So a quantized base
// fundamentally cannot carry a merged adapter.
//
// Instead hand the adapter tensors to dit_lin (src/dit.h), which folds them into the graph:
//     y = W@x + scale·B@(A@x)                                    [+ dora row scale]
// W is only ever an argument to mul_mat, and quantized mul_mat is supported on every
// backend, so the base never has to be dequantized or rewritten. This is the same
// formulation the training graph already uses; inference simply passed dl = nullptr.
//
// Adapters COMPOSE, in the same order and with the same semantics as the merge path. Merging
// sequentially gives W_N where V_j = W_{j-1} + s_j·B_j@A_j and W_j = diag(d_j)·V_j for dora-rows,
// which expands exactly (no approximation) into
//     y = c_0 ⊙ (W@x) + Σ_k s_k · c_k ⊙ (B_k @ (A_k @ x)),
//     c_0 = Π_{dora j} d_j,   c_k = Π_{dora j, j >= k} d_j.
// Every d_j is constant at inference, so the c's are precomputed here and folded into the term
// tensors; see DitLoraParam::terms. A later dora rescaling earlier residuals is precisely why
// the chain does not commute, and the recursion below preserves that.
//
// Limits (both fall back to the merge path):
//   - the row-normalizing families only: "lora", "dora-rows" and their "-xs" variants.
//     "dora-cols"/"bora" normalize over `in`, so their scale factors onto the INPUT rather than
//     the output. Composing those functionally would need a column norm of the base weighted by
//     the row scales accumulated so far — chain-dependent, so unlike base_norm_sq it cannot be
//     cached per base — and cross terms of the form Σ_out W[o,i]·B[o,r], a contraction against
//     Wᵀ that quantized mul_mat does not support. They stay merged, hence f16/f32 only.
struct FunctionalLora {
    DitLora               map;
    ggml_context*         ctx = nullptr;   // owns the base_norm_sq constants
    ggml_backend_buffer_t buf = nullptr;
    bool active = false;
    void free() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
        ctx = nullptr; buf = nullptr; map.clear(); active = false;
    }
};

// base_norm_sq depends only on the base weights, never on the adapter, so it is the same for
// every LoRA ever loaded against a given model. Computing it means pulling every targeted
// weight to the host and summing squares, which costs seconds; cache it in a sidecar next to
// the gguf so only the first run pays. Keyed on the model's byte size, which changes for any
// re-conversion or re-quantization.
namespace normcache {

inline std::string path_for(const std::string& model_path) { return model_path + ".norms"; }

inline bool load(const std::string& model_path, std::map<std::string, std::vector<float>>& out) {
    std::error_code ec;
    const uintmax_t model_sz = std::filesystem::file_size(utf8_path(model_path), ec);
    if (ec) return false;
    std::ifstream f(utf8_path(path_for(model_path)), std::ios::binary);
    if (!f) return false;
    char magic[8] = {0};
    uint64_t src_sz = 0, n = 0;
    f.read(magic, 8);
    if (std::memcmp(magic, "SA3NORM1", 8) != 0) return false;
    f.read((char*)&src_sz, 8);
    if (!f || src_sz != (uint64_t)model_sz) return false;      // model changed -> recompute
    f.read((char*)&n, 8);
    if (!f || n > (1u << 20)) return false;
    for (uint64_t i = 0; i < n; i++) {
        uint32_t nl = 0; uint64_t cnt = 0;
        f.read((char*)&nl, 4);
        if (!f || nl == 0 || nl > 512) return false;
        std::string name(nl, '\0');
        f.read(&name[0], nl);
        f.read((char*)&cnt, 8);
        if (!f || cnt == 0 || cnt > (1u << 24)) return false;
        std::vector<float> v(cnt);
        f.read((char*)v.data(), (std::streamsize)(cnt*sizeof(float)));
        if (!f) return false;
        out[name] = std::move(v);
    }
    return true;
}

inline void save(const std::string& model_path, const std::map<std::string, std::vector<float>>& in) {
    std::error_code ec;
    const uintmax_t model_sz = std::filesystem::file_size(utf8_path(model_path), ec);
    if (ec) return;
    // Write to a temp then rename, so a killed run cannot leave a half-written cache that
    // would later be read as valid.
    const std::string tmp = path_for(model_path) + ".tmp";
    {
        std::ofstream f(utf8_path(tmp), std::ios::binary | std::ios::trunc);
        if (!f) return;
        const uint64_t src_sz = (uint64_t)model_sz, n = in.size();
        f.write("SA3NORM1", 8);
        f.write((const char*)&src_sz, 8);
        f.write((const char*)&n, 8);
        for (auto& kv : in) {
            const uint32_t nl = (uint32_t)kv.first.size();
            const uint64_t cnt = kv.second.size();
            f.write((const char*)&nl, 4);
            f.write(kv.first.data(), nl);
            f.write((const char*)&cnt, 8);
            f.write((const char*)kv.second.data(), (std::streamsize)(cnt*sizeof(float)));
        }
        if (!f) { f.close(); std::filesystem::remove(utf8_path(tmp), ec); return; }
    }
    std::filesystem::rename(utf8_path(tmp), utf8_path(path_for(model_path)), ec);
    if (ec) std::filesystem::remove(utf8_path(tmp), ec);
}

} // namespace normcache

// "-xs" families store the low-rank update as U @ M_xs @ Vᵗ instead of B @ A. That is still
// rank-r, so regrouping gives A_eff = (M_xs @ V)ᵗ and B_eff = U — the same term structure, one
// small [in,rank] product computed once below.
inline bool functional_lora_is_xs(const std::string& t) {
    return t.size() >= 3 && t.compare(t.size() - 3, 3, "-xs") == 0;
}

inline bool functional_lora_family_ok(const std::string& t) {
    return t == "lora" || t == "dora-rows" || t == "lora-xs" || t == "dora-rows-xs";
}

inline bool functional_lora_ok(const std::vector<LoraAdapter>& adapters) {
    if (adapters.empty()) return false;
    for (auto& a : adapters) if (!functional_lora_family_ok(a.type)) return false;
    return true;
}

// Build the dit_lin adapter map for the whole `adapters` chain over `base`. Adapter tensors must
// already live on base.backend (load_lora(..., base.backend)). Everything allocated here is a
// constant: the per-target base row scale, the row-scaled B' for each residual, and the -xs A_eff.
// The base weight W is read on the host only for base_norm_sq (cached in the sidecar); every other
// use of W is a mul_mat, which is what lets a quantized base carry adapters at all.
inline FunctionalLora build_functional_lora(GgufModel& base, std::vector<LoraAdapter>& adapters,
                                            const std::string& base_path = "") {
    FunctionalLora fl;
    if (!functional_lora_ok(adapters)) return fl;

    // One adapter's contribution to one target, in chain order.
    struct Entry {
        size_t ai = 0;                 // index into `adapters` -- the chain order
        bool   dora = false, xs = false;
        bool   scaled = false;         // a dora at this position or later rescales this residual
        float  scale = 1.0f;           // (alpha/rank) · strength
        ggml_tensor* Aeff = nullptr;   // persistent [in,rank], -xs only
        ggml_tensor* Bp   = nullptr;   // persistent [rank,out] B with its row scale baked in
    };
    struct Plan {
        std::string wname, stem;
        int64_t in = 0, out = 0;
        bool any_dora = false;
        std::vector<Entry> chain;
        std::vector<float> nsq0;             // host base_norm_sq, only when any_dora
        ggml_tensor* nsq0_t = nullptr;       // scratch upload of the above
        ggml_tensor* base_scale = nullptr;   // persistent [out], only when any_dora
    };

    // ---- plan every target: which adapters hit it, in order ----
    std::vector<Plan> plans;
    for (auto& kv : base.tensors) {
        const std::string& wname = kv.first;
        if (wname.size() < 7 || wname.compare(wname.size()-7, 7, ".weight") != 0) continue;
        const std::string stem = wname.substr(0, wname.size()-7);
        Plan pl;
        for (size_t ai = 0; ai < adapters.size(); ai++) {
            LoraAdapter& a = adapters[ai];
            Entry e;
            e.ai   = ai;
            e.xs   = functional_lora_is_xs(a.type);
            e.dora = a.type == "dora-rows" || a.type == "dora-rows-xs";
            if (!a.gguf.has(stem + (e.xs ? ".M_xs" : ".lora_A"))) continue;  // not targeted
            if (!lora_active_on(a, stem)) continue;
            // the rest of what the build reads, checked before anything below is allocated
            for (const char* suf : {".lora_B", ".U", ".V", ".magnitude"}) {
                const bool needed = std::strcmp(suf, ".magnitude") == 0 ? e.dora
                                  : std::strcmp(suf, ".lora_B") == 0 ? !e.xs : e.xs;
                if (needed && !a.gguf.has(stem + suf)) throw gguf_error("missing tensor: " + stem + suf);
            }
            e.scale = (a.alpha / a.rank) * a.strength;
            pl.chain.push_back(e);
            pl.any_dora = pl.any_dora || e.dora;
        }
        if (pl.chain.empty()) continue;
        // residual k carries the row scales of every dora at position >= k (suffix scan)
        for (size_t k = pl.chain.size(); k-- > 0; )
            pl.chain[k].scaled = pl.chain[k].dora ||
                                 (k + 1 < pl.chain.size() && pl.chain[k+1].scaled);
        pl.wname = wname; pl.stem = stem;
        pl.in = kv.second->ne[0]; pl.out = kv.second->ne[1];
        plans.push_back(std::move(pl));
    }
    if (plans.empty()) return fl;

    // ---- base_norm_sq, only if some adapter in some chain is dora ----
    // Depends only on the base weights, never on the adapter, so it is shared by every LoRA ever
    // loaded against this model and cached in the sidecar. A purely additive chain needs no norms
    // at all and skips this entirely.
    bool need_norms = false;
    for (auto& pl : plans) need_norms = need_norms || pl.any_dora;
    std::map<std::string, std::vector<float>> nsq_cache;
    bool cache_hit = false, cache_dirty = false;
    if (need_norms && !base_path.empty()) cache_hit = normcache::load(base_path, nsq_cache);
    for (auto& pl : plans) {
        if (!pl.any_dora) continue;
        auto it = nsq_cache.find(pl.wname);
        if (it != nsq_cache.end() && it->second.size() == (size_t)pl.out) { pl.nsq0 = it->second; continue; }
        // nsq0[o] = Σ_in W[o,i]² + in·eps, matching train_row_norm_sq. read_to_f32 dequantizes on
        // the host, so this works on a quantized base; it is also the expensive part (every
        // targeted weight pulled down), hence the cache.
        std::vector<float> w;  read_to_f32(base.tensors[pl.wname], w);
        pl.nsq0.assign((size_t)pl.out, 0.0f);
        for (int64_t o = 0; o < pl.out; o++) {
            double s = 0.0;
            const float* wo = &w[(size_t)o*pl.in];
            for (int64_t i = 0; i < pl.in; i++) s += (double)wo[i]*wo[i];
            pl.nsq0[(size_t)o] = (float)(s + (double)pl.in * 1e-12);
        }
        nsq_cache[pl.wname] = pl.nsq0;
        cache_dirty = true;
    }
    if (cache_dirty && !base_path.empty()) {
        normcache::save(base_path, nsq_cache);
        printf("lora: wrote base-norm cache %s\n", normcache::path_for(base_path).c_str());
    } else if (cache_hit) {
        printf("lora: base-norm cache hit (%zu tensors)\n", nsq_cache.size());
    }

    // ---- persistent constants: base_scale, B', -xs A_eff ----
    size_t ntensors = 0;
    for (auto& pl : plans) {
        if (pl.any_dora) ntensors++;
        for (auto& e : pl.chain) ntensors += (size_t)e.scaled + (size_t)e.xs;
    }
    // Scope guards: everything allocated from here on is released if a later step throws; the
    // persistent constants survive only a successful build.
    struct Guard { std::function<void()> f; ~Guard() { if (f) f(); } };
    Guard fl_guard{[&] { fl.free(); }};
    ggml_init_params ip = { (ntensors + 8)*ggml_tensor_overhead(), nullptr, true };
    fl.ctx = ggml_init(ip);
    for (auto& pl : plans) {
        if (pl.any_dora) pl.base_scale = ggml_new_tensor_1d(fl.ctx, GGML_TYPE_F32, pl.out);
        for (auto& e : pl.chain) {
            const int64_t rank = (int64_t)adapters[e.ai].rank;
            if (e.scaled) e.Bp   = ggml_new_tensor_2d(fl.ctx, GGML_TYPE_F32, rank, pl.out);
            if (e.xs)     e.Aeff = ggml_new_tensor_2d(fl.ctx, GGML_TYPE_F32, pl.in, rank);
        }
    }
    fl.buf = ggml_backend_alloc_ctx_tensors(fl.ctx, base.backend);

    // ---- scratch: upload nsq0 (dropped as soon as the row scales are computed) ----
    ggml_context* sctx = nullptr; ggml_backend_buffer_t sbuf = nullptr;
    Guard scratch_guard{[&] { if (sbuf) ggml_backend_buffer_free(sbuf); if (sctx) ggml_free(sctx); }};
    if (need_norms) {
        ggml_init_params sp = { (plans.size() + 8)*ggml_tensor_overhead(), nullptr, true };
        sctx = ggml_init(sp);
        for (auto& pl : plans)
            if (pl.any_dora) pl.nsq0_t = ggml_new_tensor_1d(sctx, GGML_TYPE_F32, pl.out);
        sbuf = ggml_backend_alloc_ctx_tensors(sctx, base.backend);
        for (auto& pl : plans)
            if (pl.any_dora)
                ggml_backend_tensor_set(pl.nsq0_t, pl.nsq0.data(), 0, pl.nsq0.size()*sizeof(float));
    }

    // ---- one-shot precompute, chunked so the graph's scratch stays bounded ----
    // Deliberately the same op sequence dit_lin's training path uses for the norm reduction, so
    // the constant folding cannot drift from the reference.
    size_t maxchain = 1;
    for (auto& pl : plans) maxchain = std::max(maxchain, pl.chain.size());
    const size_t per_target = 96 + 64*maxchain + 48*maxchain*maxchain*(1 + maxchain);
    const size_t chunk = std::max<size_t>(1, 8192 / per_target);

    // coefficient application: v · coef (when coef is a real [out] vector) · f
    auto coef_mul = [](ggml_context* c, ggml_tensor* v, ggml_tensor* coef, float f) {
        if (coef) v = ggml_mul(c, v, coef);
        return f == 1.0f ? v : ggml_scale(c, v, f);
    };

    // An adapter's factors may be F16, but they are the second operand of the products below, and
    // the CPU backend takes only F32 there next to a quantized or F32 first operand.
    auto as_f32 = [](ggml_context* c, ggml_tensor* t) {
        return t->type == GGML_TYPE_F32 ? t : ggml_cast(c, t, GGML_TYPE_F32);
    };

    for (size_t p0 = 0; p0 < plans.size(); p0 += chunk) {
        const size_t p1 = std::min(plans.size(), p0 + chunk);
        const size_t nn = per_target*(p1 - p0) + 64;
        ggml_init_params tp = { nn*ggml_tensor_overhead() + ggml_graph_overhead_custom(nn, false) + (1<<20),
                                nullptr, true };
        ggml_context* c = ggml_init(tp);
        ggml_gallocr_t alloc = nullptr;
        Guard chunk_guard{[&] { if (alloc) ggml_gallocr_free(alloc); ggml_free(c); }};
        ggml_cgraph* gf = ggml_new_graph_custom(c, nn, false);

        for (size_t pi = p0; pi < p1; pi++) {
            Plan& pl = plans[pi];
            ggml_tensor* wl = base.tensors[pl.wname];
            const int64_t out = pl.out;
            const size_t M = pl.chain.size();

            // A/B per residual. For -xs, regroup U @ M_xs @ Vᵗ into the same B @ A shape; the
            // computed value (not the persistent copy) is what feeds this graph, so the norm
            // reduction below depends on it properly.
            std::vector<ggml_tensor*> A(M), B(M);
            for (size_t k = 0; k < M; k++) {
                Entry& e = pl.chain[k];
                GgufModel& g = adapters[e.ai].gguf;
                if (e.xs) {
                    ggml_tensor* MV = ggml_mul_mat(c, g.get(pl.stem+".M_xs"), as_f32(c, g.get(pl.stem+".V"))); // [rank,in]
                    A[k] = ggml_cont(c, ggml_transpose(c, MV));                                     // [in,rank]
                    B[k] = as_f32(c, g.get(pl.stem+".U"));                                          // [rank,out]
                    ggml_build_forward_expand(gf, ggml_cpy(c, A[k], e.Aeff));
                } else {
                    A[k] = as_f32(c, g.get(pl.stem+".lora_A"));
                    B[k] = as_f32(c, g.get(pl.stem+".lora_B"));
                }
            }

            // Row-space quantities needed by the norms, all low-rank:
            //   T2[k][o] = W[o,:]·(B_k A_k)[o,:]          via mul_mat(W, A_k) -- W stays quantized
            //   G[k][l][o] = (B_k A_k)[o,:]·(B_l A_l)[o,:] via the rank x rank gram A_lᵗ A_k
            std::vector<ggml_tensor*> T2(M, nullptr);
            std::vector<std::vector<ggml_tensor*>> G(M, std::vector<ggml_tensor*>(M, nullptr));
            if (pl.any_dora) {
                for (size_t k = 0; k < M; k++) {
                    ggml_tensor* WtA = ggml_mul_mat(c, wl, A[k]);                     // [out,rank]
                    ggml_tensor* Bt  = ggml_cont(c, ggml_transpose(c, B[k]));         // [out,rank]
                    T2[k] = ggml_reshape_1d(c, ggml_sum_rows(c,
                        ggml_cont(c, ggml_transpose(c, ggml_mul(c, WtA, Bt)))), out);  // [out]
                }
                for (size_t k = 0; k < M; k++) for (size_t l = k; l < M; l++) {
                    ggml_tensor* gram = ggml_mul_mat(c, A[l], A[k]);                  // [rank_l,rank_k]
                    ggml_tensor* GB   = ggml_mul_mat(c, gram, B[l]);                   // [rank_k,out]
                    G[k][l] = ggml_reshape_1d(c, ggml_sum_rows(c, ggml_mul(c, B[k], GB)), out);
                    G[l][k] = G[k][l];
                }
            }

            // Walk the chain. b is the base coefficient, g[k] the coefficient on residual k;
            // null means 1.0, which keeps the single-adapter case emitting the same handful of
            // ops the dedicated row_scale path used to.
            ggml_tensor* b = nullptr;
            std::vector<ggml_tensor*> g(M, nullptr);
            for (size_t j = 0; j < M; j++) {
                if (!pl.chain[j].dora) continue;
                // ||V_j row o||² = b²·nsq0 + 2b·Σ_k h_k·T2_k + Σ_{k,l} h_k·h_l·G_kl, h_k = s_k·g_k,
                // over the adapters present so far. (The in·eps regulariser baked into nsq0 gets
                // carried along by b² rather than re-added; ~1e-12 relative, far below f16.)
                ggml_tensor* nsq = b ? ggml_mul(c, pl.nsq0_t, ggml_mul(c, b, b)) : pl.nsq0_t;
                for (size_t k = 0; k <= j; k++) {
                    ggml_tensor* t = coef_mul(c, T2[k], g[k], 2.0f*pl.chain[k].scale);
                    if (b) t = ggml_mul(c, t, b);
                    nsq = ggml_add(c, nsq, t);
                }
                for (size_t k = 0; k <= j; k++) for (size_t l = k; l <= j; l++) {
                    const float sc = pl.chain[k].scale*pl.chain[l].scale*(k == l ? 1.0f : 2.0f);
                    ggml_tensor* t = coef_mul(c, G[k][l], g[k], sc);
                    if (g[l]) t = ggml_mul(c, t, g[l]);
                    nsq = ggml_add(c, nsq, t);
                }
                ggml_tensor* mag = adapters[pl.chain[j].ai].gguf.get(pl.stem + ".magnitude");
                ggml_tensor* d   = ggml_div(c, mag, ggml_sqrt(c, nsq));               // [out]
                b = b ? ggml_mul(c, b, d) : d;
                for (size_t k = 0; k <= j; k++) g[k] = g[k] ? ggml_mul(c, g[k], d) : d;
            }

            if (pl.base_scale) ggml_build_forward_expand(gf, ggml_cpy(c, b, pl.base_scale));
            for (size_t k = 0; k < M; k++) {
                Entry& e = pl.chain[k];
                if (!e.Bp) continue;                     // coefficient 1 -> dit_lin reads B directly
                ggml_build_forward_expand(gf, ggml_cpy(c,
                    ggml_mul(c, B[k], ggml_reshape_2d(c, g[k], 1, out)), e.Bp));  // broadcast over rank
            }
        }

        alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(base.backend));
        ggml_gallocr_alloc_graph(alloc, gf);
        ggml_backend_graph_compute(base.backend, gf);
    }

    // ---- publish the per-target term lists dit_lin will walk ----
    for (auto& pl : plans) {
        DitLoraParam p;
        p.base_scale = pl.base_scale;
        p.in = pl.in;
        for (auto& e : pl.chain) {
            GgufModel& g = adapters[e.ai].gguf;
            DitLoraTerm t;
            t.A     = e.xs ? e.Aeff : g.get(pl.stem + ".lora_A");
            t.B     = e.Bp ? e.Bp   : g.get(pl.stem + (e.xs ? ".U" : ".lora_B"));
            t.scale = e.scale;
            p.terms.push_back(t);
        }
        fl.map[pl.wname] = p;
    }
    fl.active = true;
    fl_guard.f = nullptr;   // built: the caller owns the constants now
    return fl;
}

} // namespace sa3

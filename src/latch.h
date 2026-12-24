// latch.h -- Latent-Control Head (LatCH) inference + backward VJP graph in vanilla GGML.
//
// Zero custom ggml ops and zero ggml submodule patches:
//   - nn.LayerNorm is decomposed into autodiff-safe mean-centering + ggml_rms_norm.
//   - nn.GELU uses the autodiff-safe tanh approximation (max err ~2e-4, << TFG noise gamma=0.3).
//   - Attention uses explicit mul_mat + soft_max_ext + mul_mat (fully differentiable).
//   - adaln_zero heads precompute per-block (g1,b1,a1,g2,b2,a2) on the host (TimeConditioningCache),
//     eliminating t_embedder from the backward graph.
//
// Loss criteria live on the host (src/latch_guidance.h). The graph ends with:
//     vjp_loss = sum(pred * upstream_grad)
// so a single compiled fwd+bwd graph serves mse, smooth_l1, scalar_pooled, self_modulated,
// cosine, and cosine_self_modulated without graph rebuilds.
#pragma once

#include "control_adapter.h"   // read_tensor_f32
#include "control_signal.h"
#include "ggml.h"
#include "ggml-alloc.h"
#include "gguf_model.h"

#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace sa3 {

struct LatchConfig {
    std::string feature_name;
    std::string t_injection = "adaln_zero"; // "adaln_zero" | "film" | "concat"
    std::string loss_type = "smooth_l1";
    float huber_beta = 1.0f;       // smooth_l1's beta, as the head was trained
    int in_channels = 256;
    int out_channels = 1;
    int dim = 512;
    int depth = 8;
    int heads = 8;
    int head_dim = 64;
    int mlp_dim = 2048;
    int freq_dim = 256;
    float default_gain = 512.0f;   // auto rho/mu when unset (matches eval/head_meta.py; 512 for medium heads)
    control::ControlNorm norm;

    static LatchConfig from(const GgufModel& m) {
        LatchConfig c;
        auto get_str = [&](const char* k, const std::string& def) {
            int i = gguf_find_key(m.gguf, k);
            return i >= 0 ? std::string(gguf_get_val_str(m.gguf, i)) : def;
        };
        auto get_u32 = [&](const char* k, int def) {
            int i = gguf_find_key(m.gguf, k);
            return i >= 0 ? (int)gguf_get_val_u32(m.gguf, i) : def;
        };
        auto get_f32 = [&](const char* k, float def) {
            int i = gguf_find_key(m.gguf, k);
            return i >= 0 ? gguf_get_val_f32(m.gguf, i) : def;
        };
        auto get_bool = [&](const char* k, bool def) {
            int i = gguf_find_key(m.gguf, k);
            return i >= 0 ? (gguf_get_val_bool(m.gguf, i) != 0) : def;
        };

        c.feature_name      = get_str("latch.feature_name", "");
        c.t_injection       = get_str("latch.t_injection", "adaln_zero");
        c.loss_type         = get_str("latch.loss_type", "smooth_l1");
        c.huber_beta        = get_f32("latch.huber_beta", 1.0f);
        c.in_channels       = get_u32("latch.in_channels", 256);
        c.out_channels      = get_u32("latch.out_channels", 1);
        c.dim               = get_u32("latch.dim", 512);
        c.depth             = get_u32("latch.depth", 8);
        c.heads             = get_u32("latch.heads", 8);
        c.head_dim          = c.dim / c.heads;
        c.mlp_dim           = get_u32("latch.mlp_dim", c.dim * 4);
        c.freq_dim          = get_u32("latch.freq_dim", 256);

        c.norm.standardized = get_bool("latch.standardized", true);
        c.norm.raw_mean     = get_f32("latch.std_mean", 0.0f);
        c.norm.raw_std      = get_f32("latch.std_std", 1.0f);
        const float def_min = c.norm.standardized ? (c.norm.raw_mean - 2.0f * c.norm.raw_std) : -1.0f;
        const float def_max = c.norm.standardized ? (c.norm.raw_mean + 2.0f * c.norm.raw_std) :  1.0f;
        c.norm.norm_min     = get_f32("latch.norm_min", def_min);
        c.norm.norm_max     = get_f32("latch.norm_max", def_max);
        c.default_gain      = get_f32("latch.default_gain", 512.0f);
        return c;
    }
};

// Autodiff-safe LayerNorm without GGML_OP_NORM:
//   x_centered = x - mean_last_dim(x)
//   y = rms_norm(x_centered, eps)    (RMS over D of centered x == std over D!)
inline ggml_tensor* latch_layer_norm(ggml_context* ctx, ggml_tensor* x,
                                     ggml_tensor* weight, ggml_tensor* bias, float eps = 1e-6f) {
    ggml_tensor* mu = ggml_mean(ctx, x);                       // [1, T]
    ggml_tensor* xc = ggml_sub(ctx, x, ggml_repeat(ctx, mu, x));
    ggml_tensor* y  = ggml_rms_norm(ctx, xc, eps);
    if (weight) y = ggml_mul(ctx, y, ggml_repeat(ctx, weight, y));
    if (bias)   y = ggml_add(ctx, y, ggml_repeat(ctx, bias, y));
    return y;
}

// Autodiff-safe GELU (tanh approximation) without GGML_UNARY_OP_GELU.
inline ggml_tensor* latch_gelu_c(ggml_context* ctx, ggml_tensor* x, ggml_tensor* one_scalar) {
    const float k = 0.7978845608f;  // sqrt(2 / pi)
    ggml_tensor* x3 = ggml_mul(ctx, ggml_mul(ctx, x, x), x);
    ggml_tensor* inner = ggml_scale(ctx, ggml_add(ctx, x, ggml_scale(ctx, x3, 0.044715f)), k);
    ggml_tensor* one_x = ggml_repeat(ctx, one_scalar, x);
    return ggml_mul(ctx, ggml_scale(ctx, x, 0.5f), ggml_add(ctx, one_x, ggml_tanh(ctx, inner)));
}

// Host-side TimeConditioningCache for adaln_zero LatCH heads.
// Precomputes per-block 6*dim modulator vectors (g1, b1, a1, g2, b2, a2) for any scalar t in [0, 1].
struct LatchTimeCache {
    int dim = 0, depth = 0, freq_dim = 256;
    std::vector<float> te_w0, te_b0, te_w2, te_b2;
    std::vector<std::vector<float>> mod_w, mod_b; // per block [6*dim, dim], [6*dim]
    std::unordered_map<int, std::vector<float>> cache; // key = round(t * 1e6)

    void init(const GgufModel& m, const LatchConfig& c) {
        dim = c.dim; depth = c.depth; freq_dim = c.freq_dim;
        te_w0 = read_tensor_f32(m, "t_embedder.mlp.0.weight");
        te_b0 = read_tensor_f32(m, "t_embedder.mlp.0.bias");
        te_w2 = read_tensor_f32(m, "t_embedder.mlp.2.weight");
        te_b2 = read_tensor_f32(m, "t_embedder.mlp.2.bias");
        mod_w.resize((size_t)depth);
        mod_b.resize((size_t)depth);
        for (int l = 0; l < depth; l++) {
            const std::string p = "blocks." + std::to_string(l) + ".adaLN_mod.1.";
            mod_w[(size_t)l] = read_tensor_f32(m, p + "weight");
            mod_b[(size_t)l] = read_tensor_f32(m, p + "bias");
        }
    }

    const std::vector<float>& get(float t) {
        const int key = (int)std::llround((double)t * 1e6);
        auto it = cache.find(key);
        if (it != cache.end()) return it->second;

        // 1. Sinusoidal embedding matching latch.py:TimestepEmbedder
        const int half = freq_dim / 2;
        std::vector<float> emb((size_t)freq_dim);
        const float log_scale = std::log(10000.0f) / (float)std::max(1, half - 1);
        for (int i = 0; i < half; i++) {
            const float ang = t * std::exp(-(float)i * log_scale);
            emb[(size_t)i] = std::sin(ang);
            emb[(size_t)(half + i)] = std::cos(ang);
        }

        // 2. t_embedder MLP: Linear -> SiLU -> Linear
        std::vector<float> h((size_t)dim), t_emb((size_t)dim);
        for (int o = 0; o < dim; o++) {
            float acc = te_b0[(size_t)o];
            const float* w = te_w0.data() + (size_t)o * (size_t)freq_dim;
            for (int i = 0; i < freq_dim; i++) acc += w[i] * emb[(size_t)i];
            h[(size_t)o] = silu_f32(acc);
        }
        for (int o = 0; o < dim; o++) {
            float acc = te_b2[(size_t)o];
            const float* w = te_w2.data() + (size_t)o * (size_t)dim;
            for (int i = 0; i < dim; i++) acc += w[i] * h[(size_t)i];
            t_emb[(size_t)o] = silu_f32(acc); // adaLN_mod[0] = SiLU
        }

        // 3. Per-block modulators: [depth * 6 * dim]
        const int D6 = 6 * dim;
        std::vector<float> out((size_t)depth * (size_t)D6);
        for (int l = 0; l < depth; l++) {
            float* dst = out.data() + (size_t)l * (size_t)D6;
            const auto& mw = mod_w[(size_t)l];
            const auto& mb = mod_b[(size_t)l];
            for (int o = 0; o < D6; o++) {
                float acc = mb[(size_t)o];
                const float* w = mw.data() + (size_t)o * (size_t)dim;
                for (int i = 0; i < dim; i++) acc += w[i] * t_emb[(size_t)i];
                dst[o] = acc;
            }
        }
        return cache.emplace(key, std::move(out)).first->second;
    }
};

struct LatchRunner;

// The working memory of LatCH graphs. A backward pass keeps every layer's activations, more than a gigabyte for a
// medium head at 47 s, but heads run one after another, so all heads of a render can share one block.
struct LatchMemory {
    ggml_gallocr_t alloc = nullptr;
    const LatchRunner* owner = nullptr;      // whose graph lies in the block now

    LatchMemory() = default;
    LatchMemory(const LatchMemory&) = delete;
    LatchMemory& operator=(const LatchMemory&) = delete;
    ~LatchMemory() { if (alloc) ggml_gallocr_free(alloc); }
    size_t size() const { return alloc ? ggml_gallocr_get_buffer_size(alloc, 0) : 0; }
};

// Compiled forward+backward graph for a single adaln_zero LatCH head at sequence length T.
struct LatchRunner {
    GgufModel W;
    LatchConfig cfg;
    LatchTimeCache tcache;
    int T = 0;

    ggml_context* ctx = nullptr;
    std::shared_ptr<LatchMemory> memory;
    ggml_cgraph* gf_fwd = nullptr;
    ggml_cgraph* gf_bwd = nullptr;

    ggml_tensor* x_in = nullptr;         // [in_channels, T] (param + input)
    ggml_tensor* pos = nullptr;          // [T] I32
    ggml_tensor* one_scalar = nullptr;   // [1] = 1.0f
    ggml_tensor* mods = nullptr;         // [6*dim, depth] F32
    ggml_tensor* pred = nullptr;         // [out_channels, T] output
    ggml_tensor* up_grad = nullptr;      // [out_channels, T] input (upstream dL/dpred)
    ggml_tensor* vjp_loss = nullptr;     // scalar sum(pred * up_grad)
    ggml_tensor* grad_x = nullptr;       // [in_channels, T] output

    ~LatchRunner() { reset_graph(); }

    void reset_graph() {
        if (memory && memory->owner == this) memory->owner = nullptr;
        memory.reset();
        if (ctx) { ggml_free(ctx); ctx = nullptr; }
        gf_fwd = gf_bwd = nullptr;
    }

    void load(const std::string& path, ggml_backend_t backend) {
        W = sa3::load_gguf(path.c_str(), backend);
        cfg = LatchConfig::from(W);
        if (cfg.t_injection != "adaln_zero")
            throw std::runtime_error("latch.h: only t_injection='adaln_zero' is currently supported (got " + cfg.t_injection + ")");
        tcache.init(W, cfg);
    }

    // Lay this head's graph into the block, unless it is still there. Every tensor of `ctx` lives only in the block
    // (the weights have a context of their own), so another head's use of it leaves nothing to keep.
    void claim() {
        if (memory->owner == this) return;
        for (ggml_tensor* t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            t->data = nullptr;
            t->buffer = nullptr;
            t->extra = nullptr;
        }
        memory->owner = nullptr;
        if (!memory->alloc) memory->alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(W.backend));
        if (!memory->alloc || !ggml_gallocr_alloc_graph(memory->alloc, gf_bwd))
            throw std::runtime_error("latch.h: not enough memory for the steering graph");
        memory->owner = this;
    }

    // `shared`: the block to work in, together with other heads that run on the same backend; none: one of its own.
    void build(int latent_T, std::shared_ptr<LatchMemory> shared = nullptr) {
        reset_graph();
        memory = shared ? std::move(shared) : std::make_shared<LatchMemory>();
        T = latent_T;
        const int D = cfg.dim, H = cfg.heads, HD = cfg.head_dim;
        const float scale = 1.0f / std::sqrt((float)HD);

        ggml_init_params ip = { (size_t)256 * 1024 * 1024, nullptr, true };
        ctx = ggml_init(ip);
        if (!ctx) throw std::runtime_error("latch.h: ggml_init failed");

        x_in       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.in_channels, T);
        pos        = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
        one_scalar = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        mods       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 6 * D, cfg.depth);
        up_grad    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.out_channels, T);
        ggml_set_param(x_in);
        for (ggml_tensor* t : {x_in, pos, one_scalar, mods, up_grad}) ggml_set_input(t);

        ggml_tensor* h = ggml_add(ctx, ggml_mul_mat(ctx, W.get("latent_proj.weight"), x_in),
                                  ggml_repeat(ctx, W.get("latent_proj.bias"),
                                              ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T)));

        for (int l = 0; l < cfg.depth; l++) {
            const std::string p = "blocks." + std::to_string(l) + ".";
            const size_t base_off = (size_t)l * (size_t)(6 * D) * sizeof(float);
            auto mslice = [&](int idx) {
                return ggml_view_2d(ctx, mods, D, 1, mods->nb[1], base_off + (size_t)idx * (size_t)D * sizeof(float));
            };
            ggml_tensor *g1 = mslice(0), *b1 = mslice(1), *a1 = mslice(2);
            ggml_tensor *g2 = mslice(3), *b2 = mslice(4), *a2 = mslice(5);
            ggml_tensor* one_D = ggml_repeat(ctx, one_scalar, g1);

            // Attention path
            ggml_tensor* n1 = latch_layer_norm(ctx, h, nullptr, nullptr, 1e-6f);
            n1 = ggml_add(ctx, ggml_mul(ctx, n1, ggml_repeat(ctx, ggml_add(ctx, one_D, g1), n1)),
                          ggml_repeat(ctx, b1, n1));

            ggml_tensor* qkv = ggml_mul_mat(ctx, W.get(p + "attn.qkv.weight"), n1); // [3*D, T]
            auto qkv_sl = [&](int idx) {
                return ggml_reshape_3d(ctx, ggml_cont(ctx,
                    ggml_view_2d(ctx, qkv, D, T, qkv->nb[1], (size_t)idx * (size_t)D * sizeof(float))), HD, H, T);
            };
            ggml_tensor* q = ggml_rope_ext(ctx, qkv_sl(0), pos, nullptr, HD, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            ggml_tensor* k = ggml_rope_ext(ctx, qkv_sl(1), pos, nullptr, HD, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
            ggml_tensor* v = qkv_sl(2);

            ggml_tensor* qt = ggml_cont(ctx, ggml_permute(ctx, q, 0, 2, 1, 3)); // [HD, T, H]
            ggml_tensor* kt = ggml_cont(ctx, ggml_permute(ctx, k, 0, 2, 1, 3));
            ggml_tensor* vt = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3)); // [HD, H, T] -> [T, HD, H]
            ggml_tensor* kq = ggml_soft_max_ext(ctx, ggml_mul_mat(ctx, kt, qt), nullptr, scale, 0.0f);
            ggml_tensor* ao = ggml_mul_mat(ctx, vt, kq);                         // [HD, T, H]
            ao = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, ao, 0, 2, 1, 3)), D, T);
            ao = ggml_add(ctx, ggml_mul_mat(ctx, W.get(p + "attn.proj.weight"), ao),
                          ggml_repeat(ctx, W.get(p + "attn.proj.bias"), ao));
            h = ggml_add(ctx, ggml_cont(ctx, h), ggml_mul(ctx, ao, ggml_repeat(ctx, a1, ao)));

            // MLP path
            ggml_tensor* n2 = latch_layer_norm(ctx, h, nullptr, nullptr, 1e-6f);
            n2 = ggml_add(ctx, ggml_mul(ctx, n2, ggml_repeat(ctx, ggml_add(ctx, one_D, g2), n2)),
                          ggml_repeat(ctx, b2, n2));
            ggml_tensor* m = ggml_mul_mat(ctx, W.get(p + "mlp.0.weight"), n2);
            m = ggml_add(ctx, m, ggml_repeat(ctx, W.get(p + "mlp.0.bias"), m));
            m = latch_gelu_c(ctx, m, one_scalar);
            m = ggml_mul_mat(ctx, W.get(p + "mlp.2.weight"), m);
            m = ggml_add(ctx, m, ggml_repeat(ctx, W.get(p + "mlp.2.bias"), m));
            h = ggml_add(ctx, ggml_cont(ctx, h), ggml_mul(ctx, m, ggml_repeat(ctx, a2, m)));
        }

        h = latch_layer_norm(ctx, h, W.get("norm_final.weight"), W.get("norm_final.bias"), 1e-6f);
        pred = ggml_add(ctx, ggml_mul_mat(ctx, W.get("out_proj.weight"), h),
                        ggml_repeat(ctx, W.get("out_proj.bias"),
                                    ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cfg.out_channels, T)));
        ggml_set_output(pred);

        vjp_loss = ggml_sum(ctx, ggml_mul(ctx, pred, up_grad));
        ggml_set_loss(vjp_loss);
        ggml_set_output(vjp_loss);

        gf_fwd = ggml_new_graph_custom(ctx, 16384, false);
        ggml_build_forward_expand(gf_fwd, pred);

        gf_bwd = ggml_new_graph_custom(ctx, 32768, true);
        ggml_build_forward_expand(gf_bwd, vjp_loss);
        ggml_build_backward_expand(ctx, gf_bwd, nullptr);
        grad_x = ggml_graph_get_grad(gf_bwd, x_in);
        if (!grad_x) grad_x = ggml_graph_get_grad_acc(gf_bwd, x_in);
        if (!grad_x) throw std::runtime_error("latch.h: failed to obtain grad_x from backward graph");
        ggml_set_output(grad_x);

        claim();
    }

    // Forward-only prediction: x_host [in_channels, T] -> pred_out [out_channels, T].
    void forward(const std::vector<float>& x_host, float t, std::vector<float>& pred_out) {
        claim();
        std::vector<int32_t> pos_h((size_t)T);
        for (int i = 0; i < T; i++) pos_h[(size_t)i] = i;
        const float one = 1.0f;
        const auto& mod_h = tcache.get(t);
        ggml_backend_tensor_set(x_in, x_host.data(), 0, x_host.size() * sizeof(float));
        ggml_backend_tensor_set(pos, pos_h.data(), 0, pos_h.size() * sizeof(int32_t));
        ggml_backend_tensor_set(one_scalar, &one, 0, sizeof(float));
        ggml_backend_tensor_set(mods, mod_h.data(), 0, mod_h.size() * sizeof(float));
        ggml_backend_graph_compute(W.backend, gf_fwd);
        pred_out.resize((size_t)cfg.out_channels * (size_t)T);
        ggml_backend_tensor_get(pred, pred_out.data(), 0, pred_out.size() * sizeof(float));
    }

    // VJP backward pass given upstream dL/dpred: returns grad_x [in_channels, T].
    void backward_vjp(const std::vector<float>& x_host, float t,
                      const std::vector<float>& upstream_grad, std::vector<float>& grad_x_out) {
        claim();
        std::vector<int32_t> pos_h((size_t)T);
        for (int i = 0; i < T; i++) pos_h[(size_t)i] = i;
        const float one = 1.0f;
        const auto& mod_h = tcache.get(t);
        ggml_backend_tensor_set(x_in, x_host.data(), 0, x_host.size() * sizeof(float));
        ggml_backend_tensor_set(pos, pos_h.data(), 0, pos_h.size() * sizeof(int32_t));
        ggml_backend_tensor_set(one_scalar, &one, 0, sizeof(float));
        ggml_backend_tensor_set(mods, mod_h.data(), 0, mod_h.size() * sizeof(float));
        ggml_backend_tensor_set(up_grad, upstream_grad.data(), 0, upstream_grad.size() * sizeof(float));
        ggml_graph_reset(gf_bwd);
        ggml_backend_graph_compute(W.backend, gf_bwd);
        grad_x_out.resize((size_t)cfg.in_channels * (size_t)T);
        ggml_backend_tensor_get(grad_x, grad_x_out.data(), 0, grad_x_out.size() * sizeof(float));
    }
};

} // namespace sa3

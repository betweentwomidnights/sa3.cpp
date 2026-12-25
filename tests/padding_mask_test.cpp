// padding_mask_test: with n_valid set, the padded tail must have no influence on the valid frames.
// Self-attention is the only place where latent frames meet inside the DiT, and the guidance
// projection is the only place outside it, so the valid part has to equal a forward (and a guidance
// step) on a latent that ends at n_valid. This is what stable_audio_3 computes with its varlen
// attention path (models/transformer.py apply_attn, models/dit.py apg_project).
#include "dit.h"
#include "sa3_pipeline.h"
#include "rng.h"
#include "test_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

static int expect(bool ok, const char* msg) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", msg); return 1; }
    return 0;
}

static double max_abs_diff(const float* a, const float* b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; i++) m = std::max(m, (double)std::fabs(a[i] - b[i]));
    return m;
}

struct TinyDit {
    ggml_context* ctx = nullptr;
    sa3::GgufModel m;
    sa3::DitConfig c{};
    sa3::Rng rng{77};
    static constexpr int CTX_LEN = 5;

    ggml_tensor* put(const std::string& name, int64_t a, int64_t b, float sd) {
        ggml_tensor* t = b ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, b) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, a);
        for (int64_t i = 0; i < ggml_nelements(t); i++) ((float*)t->data)[i] = rng.normal() * sd;
        ggml_set_name(t, name.c_str());
        m.tensors[name] = t;
        return t;
    }

    explicit TinyDit(bool differential) {
        ggml_init_params ip = { 256 * 1024 * 1024, nullptr, false };
        ctx = ggml_init(ip);
        c.io = 4; c.dim = 16; c.depth = 2; c.heads = 2; c.head_dim = 8; c.cond_dim = 6; c.mem_tokens = 3;
        c.rot = 4; c.time_dim = 8; c.local_dim = 5; c.rope_base = 10000.0f;
        c.norm_eps = 1e-6f; c.qk_eps = 1e-6f; c.time_min_freq = 0.5f; c.time_max_freq = 10.0f;
        c.differential = differential;
        const int d = c.dim, inner = 24;
        put("dit.time_embed.0.weight", c.time_dim, d, 0.3f);  put("dit.time_embed.0.bias", d, 0, 0.1f);
        put("dit.time_embed.2.weight", d, d, 0.3f);           put("dit.time_embed.2.bias", d, 0, 0.1f);
        put("dit.global_embed.0.weight", c.cond_dim, d, 0.3f); put("dit.global_embed.2.weight", d, d, 0.3f);
        put("dit.gce.0.weight", d, d, 0.3f);                  put("dit.gce.0.bias", d, 0, 0.1f);
        put("dit.gce.2.weight", d, 6*d, 0.3f);                put("dit.gce.2.bias", 6*d, 0, 0.1f);
        put("dit.cond_embed.0.weight", c.cond_dim, d, 0.3f);  put("dit.cond_embed.2.weight", d, d, 0.3f);
        put("dit.pre_conv.weight", c.io, c.io, 0.2f);         put("dit.post_conv.weight", c.io, c.io, 0.2f);
        put("dit.proj_in.weight", c.io, d, 0.4f);             put("dit.proj_out.weight", d, c.io, 0.4f);
        put("dit.memory_tokens", d, c.mem_tokens, 0.5f);
        for (int l = 0; l < c.depth; l++) {
            const std::string p = "dit." + std::to_string(l) + ".";
            put(p+"ssg", 6*d, 0, 0.2f);
            for (const char* g : {"pre_norm.gamma", "cross_norm.gamma", "ff_norm.gamma"}) put(p+g, d, 0, 1.0f);
            for (const char* g : {"self.q_norm.gamma", "self.k_norm.gamma", "cross.q_norm.gamma", "cross.k_norm.gamma"})
                put(p+g, c.head_dim, 0, 1.0f);
            put(p+"self.qkv.weight", d, (differential ? 5 : 3)*d, 0.3f);  put(p+"self.out.weight", d, d, 0.3f);
            put(p+"cross.q.weight", d, (differential ? 2 : 1)*d, 0.3f);
            put(p+"cross.kv.weight", d, (differential ? 3 : 2)*d, 0.3f);  put(p+"cross.out.weight", d, d, 0.3f);
            put(p+"local.0.weight", c.local_dim, d, 0.3f);  put(p+"local.0.bias", d, 0, 0.1f);
            put(p+"local.2.weight", d, d, 0.3f);            put(p+"local.2.bias", d, 0, 0.1f);
            put(p+"ff.proj.weight", d, 2*inner, 0.3f);      put(p+"ff.proj.bias", 2*inner, 0, 0.1f);
            put(p+"ff.out.weight", inner, d, 0.3f);         put(p+"ff.out.bias", d, 0, 0.1f);
        }
        put("tfeat", c.time_dim, 0, 1.0f); put("cross_in", c.cond_dim, CTX_LEN, 1.0f); put("glob_in", c.cond_dim, 0, 1.0f);
    }
    ~TinyDit() { ggml_free(ctx); }

    // bias: optional [S, S] additive self-attention bias (the lane isolation input).
    std::vector<float> run(const std::vector<float>& x, const std::vector<float>& local, int T, int n_valid,
                           const std::vector<float>& bias = {}) {
        const int S = c.mem_tokens + T;
        ggml_tensor* xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.io, T);
        ggml_tensor* lt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.local_dim, T);
        ggml_tensor* pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, S);
        ggml_tensor* one = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        std::copy(x.begin(), x.begin() + (size_t)c.io*T, (float*)xt->data);
        std::copy(local.begin(), local.begin() + (size_t)c.local_dim*T, (float*)lt->data);
        for (int i = 0; i < S; i++) ((int32_t*)pos->data)[i] = i;
        ((float*)one->data)[0] = 1.0f;
        ggml_tensor* mask = nullptr;
        if (!bias.empty()) {
            mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, S, S);
            ggml_fp32_to_fp16_row(bias.data(), (ggml_fp16_t*)mask->data, (int64_t)S*S);
        }
        ggml_tensor* v = sa3::dit_forward(ctx, m, xt, m.get("tfeat"), m.get("cross_in"), m.get("glob_in"), pos, one, c,
                                          lt, nullptr, false, nullptr, mask, nullptr, n_valid);
        ggml_cgraph* g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, v);
        sa3_test_compute(g);
        return std::vector<float>((float*)v->data, (float*)v->data + (size_t)c.io*T);
    }
};

static int test_dit(bool differential) {
    int fails = 0;
    TinyDit d(differential);
    const int T = 10, V = 7;
    std::vector<float> x((size_t)d.c.io*T), local((size_t)d.c.local_dim*T);
    for (float& f : x) f = d.rng.normal();
    for (float& f : local) f = d.rng.normal();
    const size_t valid = (size_t)d.c.io*V;

    const auto full   = d.run(x, local, T, 0);
    const auto masked = d.run(x, local, T, V);
    const auto shorter = d.run(x, local, V, 0);
    fails += expect(max_abs_diff(masked.data(), shorter.data(), valid) < 1e-5, "masked forward == forward ending at n_valid");
    fails += expect(max_abs_diff(full.data(), shorter.data(), valid) > 1e-3, "without the mask the tail does leak (test has teeth)");

    auto x2 = x;
    for (size_t i = valid; i < x2.size(); i++) x2[i] += 3.0f;
    const auto masked2 = d.run(x2, local, T, V);
    fails += expect(max_abs_diff(masked.data(), masked2.data(), valid) == 0.0, "tail content cannot reach the valid frames");
    for (float f : masked) fails += expect(std::isfinite(f), "tail output is finite");

    // Masked frames get no self-attention and no feed-forward update (transformer.py passes the varlen
    // metadata to both), so with those two output projections zeroed the tail must not change.
    std::vector<std::vector<float>> saved;
    const char* outs[] = {"self.out.weight", "ff.out.weight", "ff.out.bias"};
    for (int l = 0; l < d.c.depth; l++) for (const char* o : outs) {
        ggml_tensor* t = d.m.get("dit." + std::to_string(l) + "." + o);
        float* p = (float*)t->data;
        saved.emplace_back(p, p + ggml_nelements(t));
        std::fill(p, p + ggml_nelements(t), 0.0f);
    }
    const auto no_update = d.run(x, local, T, V);
    size_t si = 0;
    for (int l = 0; l < d.c.depth; l++) for (const char* o : outs) {
        const auto& s = saved[si++];
        std::copy(s.begin(), s.end(), (float*)d.m.get("dit." + std::to_string(l) + "." + o)->data);
    }
    fails += expect(max_abs_diff(masked.data() + valid, no_update.data() + valid, masked.size() - valid) < 1e-6,
                    "tail gets no self-attention or feed-forward update");
    fails += expect(max_abs_diff(masked.data(), no_update.data(), valid) > 1e-3, "zeroed projections do matter for valid frames");

    fails += expect(max_abs_diff(full.data(), d.run(x, local, T, T).data(), full.size()) == 0.0, "n_valid == T is no mask");

    // Lane isolation passes an [S, S] bias; the mask has to use its valid corner.
    auto bias_of = [&](int t) {
        const int S = d.c.mem_tokens + t;
        std::vector<float> b((size_t)S*S);
        for (int i = 0; i < S; i++) for (int j = 0; j < S; j++) b[(size_t)i*S + j] = -0.25f * (float)((i*3 + j) % 5);
        return b;
    };
    fails += expect(max_abs_diff(d.run(x, local, T, V, bias_of(T)).data(), d.run(x, local, V, 0, bias_of(V)).data(), valid) < 1e-5,
                    "mask and self-attention bias combine");
    return fails;
}

// A fine-tune trained in bf16 carries a rounded rotary table (inv_freq), and was trained with it. The
// file then holds dit.rope_factors = exact / stored per frequency. Reference: factors that turn one rope
// base into another must equal a model built with that other base.
static int test_rope_factors() {
    int fails = 0;
    TinyDit d(true);
    const int T = 10;
    std::vector<float> x((size_t)d.c.io*T), local((size_t)d.c.local_dim*T);
    for (float& f : x) f = d.rng.normal();
    for (float& f : local) f = d.rng.normal();
    const auto plain = d.run(x, local, T, 0);
    const float base = d.c.rope_base, other = 700.0f;
    d.c.rope_base = other;
    const auto want = d.run(x, local, T, 0);
    d.c.rope_base = base;
    ggml_tensor* f = d.put("dit.rope_factors", d.c.rot / 2, 0, 0.0f);
    for (int i = 0; i < d.c.rot / 2; i++) {
        const float e = -2.0f * (float)i / (float)d.c.rot;
        ((float*)f->data)[i] = std::pow(base, e) / std::pow(other, e);
    }
    const auto got = d.run(x, local, T, 0);
    fails += expect(max_abs_diff(got.data(), want.data(), got.size()) < 1e-5, "dit.rope_factors replaces the rotary table");
    fails += expect(max_abs_diff(plain.data(), want.data(), got.size()) > 1e-3, "the rotary table matters here");
    return fails;
}

static int test_cfg() {
    int fails = 0;
    const int io = 4, T = 9, V = 6, N = io*T, NV = io*V;
    sa3::Rng rng(5);
    std::vector<float> c(N), u(N), x(N);
    for (int i = 0; i < N; i++) { c[i] = rng.normal(); u[i] = rng.normal(); x[i] = rng.normal(); }
    std::vector<float> cs(c.begin(), c.begin()+NV), us(u.begin(), u.begin()+NV), xs(x.begin(), x.begin()+NV);
    for (float apg : {0.0f, 0.4f, 1.0f}) for (float thr : {0.0f, 1.5f}) {
        std::vector<float> a(N), b(NV);
        sa3::cfg_combine(a, c, u, x, N, io, T, 0.6f, 7.0f, apg, 0.3f, thr, V);
        sa3::cfg_combine(b, cs, us, xs, NV, io, V, 0.6f, 7.0f, apg, 0.3f, thr);
        fails += expect(max_abs_diff(a.data(), b.data(), NV) < 1e-5, "guidance on the valid frames ignores the tail");
    }
    // Full APG: the orthogonal part is masked to zero in the tail, so the tail stays the conditioned velocity.
    std::vector<float> a(N);
    sa3::cfg_combine(a, c, u, x, N, io, T, 0.6f, 7.0f, 1.0f, 0.0f, 0.0f, V);
    fails += expect(max_abs_diff(a.data()+NV, c.data()+NV, N-NV) < 1e-5, "APG tail is unguided");
    return fails;
}

static int test_valid_frames() {
    int fails = 0;
    // stable_audio_3: ceil(int(sec*sr)/4096) + int(headroom*sr/4096), capped at the canvas.
    fails += expect(sa3::padding_valid_frames(10.0f, 6.0f, 4096, 174) == 172, "10 s + 6 s");
    fails += expect(sa3::padding_valid_frames(47.0f, 6.0f, 4096, 572) == 571, "47 s + 6 s");
    fails += expect(sa3::padding_valid_frames(10.0f, 0.0f, 4096, 108) == 108, "no headroom");
    fails += expect(sa3::padding_valid_frames(380.0f, 6.0f, 4096, 4096) == 4096, "capped at the canvas");
    return fails;
}

int main() {
    int fails = test_dit(true) + test_dit(false) + test_rope_factors() + test_cfg() + test_valid_frames();
    if (fails) { std::fprintf(stderr, "%d failure(s)\n", fails); return 1; }
    std::printf("padding_mask_test: ok\n");
    return 0;
}

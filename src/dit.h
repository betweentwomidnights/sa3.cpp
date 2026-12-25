// dit.h — the Stable Audio 3 medium DiffusionTransformer (rf_denoiser / ARC) in GGML.
// Continuous transformer: project_in + 64 memory tokens, 24 blocks of
// [adaLN-zero -> differential self-attn (partial RoPE, RMS qk-norm)
//  -> differential cross-attn (to T5Gemma+seconds cond) -> adaLN-zero -> SwiGLU FF],
// then project_out, with zero-init residual 1x1 pre/post convs. Predicts velocity.
// Timestep ExpoFourierFeatures are computed host-side and passed as `t_feat`.
#pragma once

#include "control_adapter.h"
#include "ggml.h"
#include "gguf_model.h"
#include "nn.h"

#include <cmath>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace sa3 {

struct DitConfig {
    int io, dim, depth, heads, head_dim, cond_dim, mem_tokens, rot, time_dim, local_dim;
    float rope_base, norm_eps, qk_eps, time_min_freq, time_max_freq;
    bool differential;   // medium=true (5x qkv), small=false (3x qkv)

    static DitConfig from(const GgufModel& m) {
        DitConfig c;
        int dk = gguf_find_key(m.gguf, "dit.differential");
        c.differential = (dk < 0) ? true : (gguf_get_val_u32(m.gguf, dk) != 0);
        int lk = gguf_find_key(m.gguf, "dit.local_dim");
        c.local_dim = (lk < 0) ? 0 : (int)gguf_get_val_u32(m.gguf, lk);   // 257 inpaint, 0 if absent
        c.io         = m.u32("dit.io");
        c.dim        = m.u32("dit.dim");
        c.depth      = m.u32("dit.depth");
        c.heads      = m.u32("dit.heads");
        c.head_dim   = m.u32("dit.head_dim");
        c.cond_dim   = m.u32("dit.cond_dim");
        c.mem_tokens = m.u32("dit.mem_tokens");
        c.rot        = m.u32("dit.rot");
        c.time_dim   = m.u32("dit.time_dim");
        c.rope_base  = m.f32("dit.rope_base");
        c.norm_eps   = m.f32("dit.norm_eps");
        c.qk_eps     = m.f32("dit.qk_eps");
        c.time_min_freq = m.f32("dit.time_min_freq");
        c.time_max_freq = m.f32("dit.time_max_freq");
        return c;
    }
};

// Functional LoRA/DoRA application, used by the training graph (see functional-lora-speed-plan)
// and by inference over a quantized base (see build_functional_lora in lora.h). A DitLora maps a
// weight-tensor name -> its adapter tensors. When `dl` is null or has no entry for `name`, dit_lin
// is byte-identical to nn::linear: mul_mat(W,x) then optional bias. When an entry exists, the
// adapter is applied FUNCTIONALLY as small rank-sized matmuls, which serves both callers: autodiff
// never forms a full [in,out] weight gradient (the out_prod that made the materialized-
// effective-weight path ~27x slower than PyTorch), and W is only ever a mul_mat argument, so it
// never has to be dequantized or rewritten.

// One low-rank residual in a composed chain: scale · B @ (A @ x). See DitLoraParam::terms.
struct DitLoraTerm {
    ggml_tensor* A = nullptr;            // [in, rank]
    ggml_tensor* B = nullptr;            // [rank, out]
    float scale = 1.0f;                  // (alpha/rank) · strength
};

struct DitLoraParam {
    // ---- training: one adapter, norms recomputed every step because A and B move ----
    ggml_tensor* A = nullptr;            // [in, rank]   trainable
    ggml_tensor* B = nullptr;            // [rank, out]  trainable
    ggml_tensor* magnitude = nullptr;    // dora-rows [out] trainable, else null
    ggml_tensor* base_norm_sq = nullptr; // dora-rows [out] constant (Σ_in W² + in·eps), else null
    float scale = 1.0f;                  // alpha / rank
    bool  dora = false;                  // apply dora-rows column normalization
    int64_t in = 0;                      // input dim (reference / eps bookkeeping)

    // ---- inference: a composed chain of N adapters, all row scales precomputed ----
    // Sequentially merging adapters 1..N (each reading the previous effective weight, which is
    // what apply_loras does) is EXACTLY equivalent to
    //     y = base_scale ⊙ (W@x) + Σ_k scale_k · B'_k @ (A_k @ x)
    // where the dora row scales are folded in as constants: with d_j the row scale of dora
    // adapter j, the base carries the product of every d_j, and residual k carries the product
    // of the d_j for adapters at position >= k (so a later dora rescales earlier residuals,
    // which is exactly why the chain does not commute). Each B'_k is B_k with its constant
    // row scale already baked in, so the per-step graph costs one broadcast multiply total
    // rather than one per adapter. All of it is constant because W, A, B and magnitude are
    // frozen at inference — build_functional_lora computes it once. Empty for training.
    std::vector<DitLoraTerm> terms;
    ggml_tensor* base_scale = nullptr;   // [out] constant, or null for 1.0 (no dora in the chain)
};
using DitLora = std::map<std::string, DitLoraParam>;

// LoRA strength automation: a per-token amount e in [0,1] for the adapter chain, so the adapter
// strength can follow a curve over the timeline inside ONE sampling run instead of crop ->
// continue at a new strength -> crop. The chain in DitLora is built at the curve's peak; every
// adapted layer then outputs  y0 + e ⊙ (y1 - y0)  per token, where y0 is the base layer and y1
// the adapted one. For a plain LoRA that is exactly the layer at strength e·peak (the residual is
// linear in strength); for dora-rows it interpolates the row rescale, exact at e = 0 and e = 1.
// Adapted layers that are not per-token (the time/global/gce embeds -> adaLN, cond_embed ->
// cross-attn context) run twice, base and adapted, and the adaLN modulation and cross-attention
// output are mixed per token the same way. At e ≡ 1 the graph reproduces the ordinary adapted run;
// at e ≡ 0 the ordinary base run.
struct DitEnv {
    ggml_tensor* eS = nullptr;   // [1, mem+T] block tokens (memory tokens carry the curve's mean)
    ggml_tensor* eT = nullptr;   // [1, T]     latent frames
};

// y = mul_mat(W,x) [+ functional adapter] [+ bias]. See DitLora above. `x` is [in, seq].
// With `e` ([1, seq], see DitEnv) the adapter's contribution is scaled per token.
inline ggml_tensor* dit_lin(ggml_context* ctx, const GgufModel& W, const std::string& name,
                            ggml_tensor* x, ggml_tensor* bias, const DitLora* dl,
                            ggml_tensor* e = nullptr) {
    ggml_tensor* w = W.get(name);
    const DitLoraParam* p = nullptr;
    if (dl) {
        auto it = dl->find(name);
        if (it != dl->end()) p = &it->second;
    }
    // The frozen base stays in its stored precision even when adapted (training): the mul_mat
    // backward computes grad w.r.t. x via out_prod(src0=W, …), and out_prod handles f16 src0 by
    // converting per-op into a transient buffer. An explicit in-graph f32 cast here would instead
    // stay live from its forward use until its backward use — for ~228 adapted targets that held a
    // full f32 copy of the DiT (~5.8 GB) resident mid-graph and pushed the training working set
    // past VRAM into driver sysmem paging (the 25x slowdown).
    ggml_tensor* wl = w;
    ggml_tensor* y = ggml_mul_mat(ctx, wl, x);                 // [out, seq]
    ggml_tensor* const y0 = y;                                 // the base layer, for DitEnv
    if (p && !p->terms.empty()) {
        // Inference: a precomputed chain of N adapters. See DitLoraParam::terms — every dora
        // row scale is already folded into base_scale and into each B'_k, so composing adapters
        // costs nothing here beyond the residuals themselves.
        if (p->base_scale) y = ggml_mul(ctx, y, p->base_scale);  // broadcast over seq
        for (const DitLoraTerm& t : p->terms) {
            ggml_tensor* ax  = ggml_mul_mat(ctx, t.A, x);        // [rank, seq]
            ggml_tensor* bax = ggml_mul_mat(ctx, t.B, ax);       // [out, seq]
            y = ggml_add(ctx, y, ggml_scale(ctx, bax, t.scale));
        }
    } else if (p) {
        // LoRA applied functionally: y += scale · B @ (A @ x)  (== mul_mat(W + s·A@B, x)).
        ggml_tensor* ax  = ggml_mul_mat(ctx, p->A, x);          // [rank, seq]
        ggml_tensor* bax = ggml_mul_mat(ctx, p->B, ax);         // [out, seq]
        y = ggml_add(ctx, y, ggml_scale(ctx, bax, p->scale));
        if (p->dora) {
            // dora-rows: multiply each output row by magnitude[out] / ||(W+s·A@B)_col[out]||.
            // The per-out scalar factors out of the matmul, so it scales the LoRA output above.
            // norm_sq[out] = base_norm_sq + 2s·term2 + s²·term3, with (over rank r):
            //   term2[o] = Σ_r (Wᵀ A)[o,r] · B[r,o]
            //   term3[o] = Σ_r B[r,o] · (AᵀA · B)[r,o]
            // computed without ever materializing W + s·A@B.
            const float s = p->scale;
            const int64_t out = y->ne[0];
            ggml_tensor* WtA = ggml_mul_mat(ctx, wl, p->A);                          // [out, rank]
            ggml_tensor* Bt  = ggml_cont(ctx, ggml_transpose(ctx, p->B));            // [out, rank]
            ggml_tensor* t2  = ggml_sum_rows(ctx,
                ggml_cont(ctx, ggml_transpose(ctx, ggml_mul(ctx, WtA, Bt))));        // [1, out]
            ggml_tensor* AtA  = ggml_mul_mat(ctx, p->A, p->A);                        // [rank, rank]
            ggml_tensor* AtAB = ggml_mul_mat(ctx, AtA, p->B);                         // [rank, out]
            ggml_tensor* t3   = ggml_sum_rows(ctx, ggml_mul(ctx, p->B, AtAB));        // [1, out]
            ggml_tensor* nsq = ggml_add(ctx,
                ggml_add(ctx, p->base_norm_sq,
                              ggml_scale(ctx, ggml_reshape_1d(ctx, t2, out), 2.0f * s)),
                ggml_scale(ctx, ggml_reshape_1d(ctx, t3, out), s * s));              // [out]
            ggml_tensor* scale_vec = ggml_div(ctx, p->magnitude, ggml_sqrt(ctx, nsq)); // [out]
            y = ggml_mul(ctx, y, scale_vec);                                          // broadcast over seq
        }
    }
    if (e && y != y0) y = ggml_add(ctx, y0, ggml_mul(ctx, ggml_sub(ctx, y, y0), e));
    if (bias) y = ggml_add(ctx, y, bias);
    return y;
}

// dual-softmax differential attention; q,k,v,qd,kd already in [head_dim, S, n_head].
inline ggml_tensor* dit_diff_attn(ggml_context* ctx, ggml_tensor* q, ggml_tensor* k, ggml_tensor* v,
                                  ggml_tensor* qd, ggml_tensor* kd, int dim, float scale,
                                  ggml_tensor* mask = nullptr) {
    ggml_tensor* o = ggml_sub(ctx, nn::sdpa(ctx, q, k, v, mask, scale),
                                   nn::sdpa(ctx, qd, kd, v, mask, scale)); // [hd, Sq, nh]
    o = ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3));                     // [hd, nh, Sq]
    return ggml_reshape_2d(ctx, o, dim, o->ne[2]);
}

// One DiT block. x:[dim,S]; context:[dim,Ctx]; gcond:[6*dim] adaLN signal; ones:[1]=1.0.
// local_cond:[local_dim,T] (inpaint) or nullptr — projected per-block and added to the T real tokens.
// self_mask: optional additive self-attention bias [S, S] (F16), e.g. the lane isolation bias.
// n_valid: latent frames that are not padding (0 = all). Frames past it are left out of self-attention
// and get no feed-forward update.
// autodiff_safe expands broadcasts and view operands for ggml backward; keep it false for inference
// so generation retains the original, validated graph and its backend fusion/numerical behavior.
inline ggml_tensor* dit_block(ggml_context* ctx, const GgufModel& W, const std::string& p,
                              ggml_tensor* x, ggml_tensor* context, ggml_tensor* gcond,
                              ggml_tensor* pos, ggml_tensor* ones, const DitConfig& c,
                              ggml_tensor* local_cond = nullptr, const DitLora* dl = nullptr,
                              bool autodiff_safe = false, const DitEnv* env = nullptr,
                              ggml_tensor* gcond0 = nullptr, ggml_tensor* context0 = nullptr,
                              ggml_tensor* self_mask = nullptr, const DitControl* ctrl = nullptr,
                              int n_valid = 0) {
    const int dim = c.dim, hd = c.head_dim, nh = c.heads;
    const int64_t S = x->ne[1];
    const float scale = 1.0f / sqrtf((float)hd);
    // DitEnv: gcond/context are the ADAPTED conditioning, gcond0/context0 the base (see DitEnv).
    ggml_tensor* eS = env ? env->eS : nullptr;
    ggml_tensor* eT = env ? env->eT : nullptr;

    // adaLN-zero: (per-layer ssg) + gcond, split into 6 modulation vectors [dim]
    ggml_tensor* ssg = ggml_add(ctx, W.get(p+"ssg"), gcond);     // [6*dim]
    auto mod = [&](int i){ return ggml_view_1d(ctx, ssg, dim, (size_t)i*dim*sizeof(float)); };
    std::function<ggml_tensor*(int)> modv = mod;
    if (env) {
        // per-token modulation [6*dim, S]: base + e ⊙ (adapted - base)
        ggml_tensor* d  = ggml_reshape_2d(ctx, ggml_sub(ctx, gcond, gcond0), 6*dim, 1);
        ggml_tensor* dS = ggml_mul(ctx, ggml_repeat(ctx, d, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 6*dim, S)), eS);
        ssg = ggml_add(ctx, dS, ggml_add(ctx, W.get(p+"ssg"), gcond0));            // [6*dim, S]
        modv = [&, ssg](int i){
            return ggml_cont(ctx, ggml_view_2d(ctx, ssg, dim, S, ssg->nb[1], (size_t)i*dim*sizeof(float)));
        };
    }
    ggml_tensor *sc_a=modv(0),*sh_a=modv(1),*g_a=modv(2),*sc_f=modv(3),*sh_f=modv(4),*g_f=modv(5);
    auto modulate = [&](ggml_tensor* h, ggml_tensor* sc, ggml_tensor* sh){
        if (!autodiff_safe)
            return ggml_add(ctx, ggml_mul(ctx, h, ggml_add(ctx, sc, ones)), sh);
        ggml_tensor* onev = ggml_repeat(ctx, ones, sc);
        ggml_tensor* scale = ggml_repeat(ctx, ggml_add(ctx, sc, onev), h);
        ggml_tensor* shift = ggml_repeat(ctx, sh, h);
        ggml_tensor* hc = ggml_cont(ctx, h);
        return ggml_add(ctx, ggml_mul(ctx, hc, scale), shift);  // h*(1+sc)+sh
    };
    auto gate = [&](ggml_tensor* h, ggml_tensor* g){
        if (!autodiff_safe)
            return ggml_mul(ctx, h, ggml_sigmoid(ctx, ggml_add(ctx, ggml_neg(ctx, g), ones)));
        ggml_tensor* onev = ggml_repeat(ctx, ones, g);
        ggml_tensor* denom = ggml_add(ctx, ggml_exp(ctx, ggml_sub(ctx, g, onev)), onev);
        ggml_tensor* hc = ggml_cont(ctx, h);
        return ggml_div(ctx, hc, ggml_repeat(ctx, denom, hc)); // *sigmoid(1-g)
    };
    auto heads = [&](ggml_tensor* a, int64_t n){ return ggml_reshape_3d(ctx, ggml_cont(ctx, a), hd, nh, n); };
    auto qknorm = [&](ggml_tensor* a, const std::string& g){ return nn::rms_norm(ctx, a, W.get(g), c.qk_eps); };
    auto toAttn = [&](ggml_tensor* a){ return ggml_cont(ctx, ggml_permute(ctx, a, 0, 2, 1, 3)); };

    auto sl = [&](ggml_tensor* t, int i){ return ggml_view_2d(ctx, t, dim, t->ne[1], t->nb[1], (size_t)i*dim*sizeof(float)); };
    auto single_attn = [&](ggml_tensor* qa, ggml_tensor* ka, ggml_tensor* va, ggml_tensor* mask){  // q,k,v [hd,seq,nh]
        ggml_tensor* o = nn::sdpa(ctx, qa, ka, va, mask, scale);
        o = ggml_cont(ctx, ggml_permute(ctx, o, 0, 2, 1, 3));
        return ggml_reshape_2d(ctx, o, dim, o->ne[2]);
    };

    // --- self-attention with adaLN + partial RoPE (differential or standard) ---
    ggml_tensor* res = x;
    ggml_tensor* h = modulate(nn::rms_norm(ctx, x, W.get(p+"pre_norm.gamma"), c.norm_eps), sc_a, sh_a);
    ggml_tensor* qkv = dit_lin(ctx, W, p+"self.qkv.weight", h, nullptr, dl, eS); // [3 or 5 *dim, S]
    ggml_tensor* q = qknorm(heads(sl(qkv,0),S), p+"self.q_norm.gamma");
    ggml_tensor* k = qknorm(heads(sl(qkv,1),S), p+"self.k_norm.gamma");
    ggml_tensor* v = heads(sl(qkv,2),S);
    // Only in files whose checkpoint stores a rotary table that differs from the exact one, i.e. a
    // fine-tune trained in half precision (convert_dit.py).
    const auto rf = W.tensors.find("dit.rope_factors");
    ggml_tensor* rope_f = rf == W.tensors.end() ? nullptr : rf->second;
    auto rope = [&](ggml_tensor* a){ return nn::rope_neox(ctx, a, pos, c.rot, c.rope_base, rope_f); };
    q = rope(q); k = rope(k);
    // Padding mask: the padded frames are always the tail, so attention over the first M tokens is the
    // mask. The tail neither gives nor receives self-attention, as in stable_audio_3's varlen path.
    const int64_t M = n_valid > 0 ? std::min<int64_t>(S, c.mem_tokens + n_valid) : S;
    auto toSelf = [&](ggml_tensor* a){   // [hd, nh, S] -> [hd, M, nh]
        return toAttn(M == S ? a : ggml_view_3d(ctx, a, hd, nh, M, a->nb[1], a->nb[2], 0));
    };
    if (self_mask && M < S)
        self_mask = ggml_cont(ctx, ggml_view_2d(ctx, self_mask, M, M, self_mask->nb[1], 0));
    ggml_tensor* o;
    if (c.differential) {
        ggml_tensor* qd = qknorm(heads(sl(qkv,3),S), p+"self.q_norm.gamma");
        ggml_tensor* kd = qknorm(heads(sl(qkv,4),S), p+"self.k_norm.gamma");
        qd = rope(qd); kd = rope(kd);
        o = dit_diff_attn(ctx, toSelf(q),toSelf(k),toSelf(v),toSelf(qd),toSelf(kd), dim, scale, self_mask);
    } else {
        o = single_attn(toSelf(q), toSelf(k), toSelf(v), self_mask);
    }
    if (M < S) o = ggml_pad(ctx, o, 0, (int)(S - M), 0, 0);   // zeros for the tail
    o = dit_lin(ctx, W, p+"self.out.weight", o, nullptr, dl, eS);
    x = ggml_add(ctx, autodiff_safe ? ggml_cont(ctx, res) : res, gate(o, g_a));

    // --- cross-attention (no adaLN, no RoPE), kv from context ---
    ggml_tensor* hc = nn::rms_norm(ctx, x, W.get(p+"cross_norm.gamma"), c.norm_eps);
    auto cross_attn = [&](ggml_tensor* cx, const DitLora* cdl) {
    const int64_t Ctx = cx->ne[1];
    ggml_tensor* qf = dit_lin(ctx, W, p+"cross.q.weight", hc, nullptr, cdl);  // [1 or 2 *dim, S]
    ggml_tensor* kv = dit_lin(ctx, W, p+"cross.kv.weight", cx, nullptr, cdl); // [2 or 3 *dim, Ctx]
    ggml_tensor* cq = qknorm(heads(sl(qf,0),S), p+"cross.q_norm.gamma");
    ggml_tensor* ck = qknorm(heads(sl(kv,0),Ctx), p+"cross.k_norm.gamma");
    ggml_tensor* oc;
    if (c.differential) {
        ggml_tensor* cqd = qknorm(heads(sl(qf,1),S),   p+"cross.q_norm.gamma");
        ggml_tensor* ckd = qknorm(heads(sl(kv,1),Ctx), p+"cross.k_norm.gamma");
        ggml_tensor* cv  = heads(sl(kv,2),Ctx);
        oc = dit_diff_attn(ctx, toAttn(cq),toAttn(ck),toAttn(cv),toAttn(cqd),toAttn(ckd), dim, scale);
    } else {
        ggml_tensor* cv = heads(sl(kv,1),Ctx);
        oc = single_attn(toAttn(cq), toAttn(ck), toAttn(cv), nullptr);
    }
    return dit_lin(ctx, W, p+"cross.out.weight", oc, nullptr, cdl);
    };
    ggml_tensor* oc = cross_attn(context, dl);
    if (env) {   // attention is not linear in the adapter: run base and adapted, mix per token
        ggml_tensor* oc0 = cross_attn(context0, nullptr);
        oc = ggml_add(ctx, oc0, ggml_mul(ctx, ggml_sub(ctx, oc, oc0), eS));
    }
    if (ctrl && ctrl->active && ctrl->W && ctrl->tokens && ctrl->gain != 0.0f) {
        // Decoupled cross-attention control branch (matches sa3_control/adapters.py):
        // reuses base cross.q (first half if differential) + cross.q_norm + cross.k_norm,
        // runs standard (non-differential) SDPA against ctrl->tokens [control_dim, T_ctrl].
        const std::string cp = "ctrl." + p.substr(4);   // "dit.<l>." -> "ctrl.<l>."
        const int64_t Tctrl = ctrl->tokens->ne[1];
        ggml_tensor* qf_c = dit_lin(ctx, W, p+"cross.q.weight", hc, nullptr, dl);
        ggml_tensor* cq_c = qknorm(heads(sl(qf_c, 0), S), p+"cross.q_norm.gamma");
        ggml_tensor* fk   = ggml_mul_mat(ctx, ctrl->W->get(cp+"to_k.weight"), ctrl->tokens);
        ggml_tensor* fv   = ggml_mul_mat(ctx, ctrl->W->get(cp+"to_v.weight"), ctrl->tokens);
        ggml_tensor* ck_c = qknorm(heads(fk, Tctrl), p+"cross.k_norm.gamma");
        ggml_tensor* cv_c = heads(fv, Tctrl);
        ggml_tensor* o_ctrl = single_attn(toAttn(cq_c), toAttn(ck_c), toAttn(cv_c), nullptr);
        o_ctrl = ggml_mul_mat(ctx, ctrl->W->get(cp+"to_out.weight"), o_ctrl);
        oc = ggml_add(ctx, oc, ggml_scale(ctx, o_ctrl, ctrl->gain));
    }
    x = ggml_add(ctx, autodiff_safe ? ggml_cont(ctx, x) : x, oc);

    // --- inpaint local conditioning (per block, after cross-attn): add to the T real tokens only ---
    // le = Linear(local_dim->dim) -> SiLU -> Linear(dim->dim); memory tokens (first mem_tokens) get +0.
    if (local_cond) {
        ggml_tensor* le = dit_lin(ctx, W, p+"local.0.weight", local_cond, W.get(p+"local.0.bias"), dl, eT); // [dim,T]
        le = ggml_silu(ctx, le);
        le = dit_lin(ctx, W, p+"local.2.weight", le, W.get(p+"local.2.bias"), dl, eT);                      // [dim,T]
        const int64_t Tt = local_cond->ne[1];
        ggml_tensor* xm = ggml_cont(ctx, ggml_view_2d(ctx, x, dim, c.mem_tokens, x->nb[1], 0));                    // [dim,mem]
        ggml_tensor* xt = ggml_cont(ctx, ggml_view_2d(ctx, x, dim, Tt, x->nb[1], (size_t)c.mem_tokens*x->nb[1]));  // [dim,T]
        x = ggml_concat(ctx, xm, ggml_add(ctx, autodiff_safe ? ggml_cont(ctx, xt) : xt, le), 1);                 // [dim,mem+T]
    }

    // --- SwiGLU feed-forward with adaLN ---
    res = x;
    ggml_tensor* f = modulate(nn::rms_norm(ctx, x, W.get(p+"ff_norm.gamma"), c.norm_eps), sc_f, sh_f);
    f = dit_lin(ctx, W, p+"ff.proj.weight", f, W.get(p+"ff.proj.bias"), dl, eS); // [2*inner, S]
    const int inner = f->ne[0] / 2;
    ggml_tensor* val  = ggml_view_2d(ctx, f, inner, S, f->nb[1], 0);
    ggml_tensor* glu  = ggml_view_2d(ctx, f, inner, S, f->nb[1], (size_t)inner*sizeof(float));
    f = ggml_mul(ctx, ggml_cont(ctx, val), ggml_silu(ctx, ggml_cont(ctx, glu)));
    f = dit_lin(ctx, W, p+"ff.out.weight", f, W.get(p+"ff.out.bias"), dl, eS);
    if (M < S)   // padded frames get no feed-forward update either
        f = ggml_pad(ctx, ggml_cont(ctx, ggml_view_2d(ctx, f, dim, M, f->nb[1], 0)), 0, (int)(S - M), 0, 0);
    return ggml_add(ctx, autodiff_safe ? ggml_cont(ctx, res) : res, gate(f, g_f));
}

// MLP: linear(0) -> SiLU -> linear(2), optional biases. prefix like "dit.time_embed."
inline ggml_tensor* mlp_silu(ggml_context* ctx, const GgufModel& W, const std::string& p,
                             ggml_tensor* x, bool bias, const DitLora* dl = nullptr) {
    ggml_tensor* h = dit_lin(ctx, W, p+"0.weight", x, bias ? W.get(p+"0.bias") : nullptr, dl);
    h = ggml_silu(ctx, h);
    return dit_lin(ctx, W, p+"2.weight", h, bias ? W.get(p+"2.bias") : nullptr, dl);
}

// Head of the DiT (everything before the block stack): conditioning signals + x projection +
// memory-token concat. x0 is the block-0 input [dim, mem+T]; context [dim,Ctx] and gcond [6*dim]
// are the shared tensors every block consumes. Split out of dit_forward so the checkpointed
// training backward can rebuild the head as its own graph; inference behavior is unchanged.
struct DitHeadOut {
    ggml_tensor* x0 = nullptr;
    ggml_tensor* context = nullptr;
    ggml_tensor* gcond = nullptr;
    ggml_tensor* context0 = nullptr;   // DitEnv only: the same two signals without the adapter
    ggml_tensor* gcond0 = nullptr;
};

inline DitHeadOut dit_head(ggml_context* ctx, const GgufModel& W, ggml_tensor* x_in,
                           ggml_tensor* t_feat, ggml_tensor* cross, ggml_tensor* glob,
                           const DitConfig& c, const DitLora* dl = nullptr,
                           bool autodiff_safe = false, const DitEnv* env = nullptr) {
    DitHeadOut h;
    // conditioning signals
    auto cond = [&](const DitLora* cdl, ggml_tensor*& gcond, ggml_tensor*& context) {
        ggml_tensor* te = mlp_silu(ctx, W, "dit.time_embed.", t_feat, true, cdl);      // [dim]
        ggml_tensor* g  = mlp_silu(ctx, W, "dit.global_embed.", glob, false, cdl);     // [dim]
        g = ggml_add(ctx, g, te);
        gcond = mlp_silu(ctx, W, "dit.gce.", g, true, cdl);                            // [6*dim]
        context = mlp_silu(ctx, W, "dit.cond_embed.", cross, false, cdl);              // [dim, Ctx]
    };
    cond(dl, h.gcond, h.context);
    if (env) cond(nullptr, h.gcond0, h.context0);
    ggml_tensor* eT = env ? env->eT : nullptr;

    // x path: residual pre-conv, project in, prepend memory tokens
    ggml_tensor* x = ggml_add(ctx, dit_lin(ctx, W, "dit.pre_conv.weight", x_in, nullptr, dl, eT), x_in); // [io,T]
    x = dit_lin(ctx, W, "dit.proj_in.weight", x, nullptr, dl, eT);                // [dim, T]
    if (!autodiff_safe) {
        h.x0 = ggml_concat(ctx, W.get("dit.memory_tokens"), x, 1);
        return h;
    }
    ggml_tensor* full = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.dim, c.mem_tokens + x->ne[1]);
    full = ggml_set(ctx, full, W.get("dit.memory_tokens"), full->nb[1], full->nb[2], full->nb[3], 0);
    x = ggml_set(ctx, full, x, full->nb[1], full->nb[2], full->nb[3], (size_t)c.mem_tokens * full->nb[1]); // [dim, mem+T]
    h.x0 = ggml_cont(ctx, x);
    return h;
}

// Tail of the DiT (everything after the block stack): drop memory tokens, project out,
// residual post-conv. x is the final block output [dim, mem+T]; returns velocity [io, T].
inline ggml_tensor* dit_tail(ggml_context* ctx, const GgufModel& W, ggml_tensor* x,
                             const DitConfig& c, const DitLora* dl = nullptr,
                             bool autodiff_safe = false, const DitEnv* env = nullptr) {
    const int64_t T = x->ne[1] - c.mem_tokens;
    ggml_tensor* eT = env ? env->eT : nullptr;
    x = ggml_cont(ctx, ggml_view_2d(ctx, x, c.dim, T, x->nb[1], (size_t)c.mem_tokens * x->nb[1])); // [dim,T]
    x = dit_lin(ctx, W, "dit.proj_out.weight", x, nullptr, dl, eT);               // [io, T]
    x = ggml_add(ctx, dit_lin(ctx, W, "dit.post_conv.weight", x, nullptr, dl, eT),
                 autodiff_safe ? ggml_cont(ctx, x) : x);
    return x;
}

// Full DiT forward. x:[io,T]; t_feat:[time_dim]; cross:[cond_dim,Ctx]; glob:[cond_dim];
// pos:[mem+T]; ones:[1]=1.0. local_cond:[local_dim,T] for inpaint, or nullptr. Returns velocity [io, T].
inline ggml_tensor* dit_forward(ggml_context* ctx, const GgufModel& W, ggml_tensor* x_in,
                                ggml_tensor* t_feat, ggml_tensor* cross, ggml_tensor* glob,
                                ggml_tensor* pos, ggml_tensor* ones, const DitConfig& c,
                                ggml_tensor* local_cond = nullptr, const DitLora* dl = nullptr,
                                bool autodiff_safe = false, const DitEnv* env = nullptr,
                                ggml_tensor* self_mask = nullptr, const DitControl* ctrl = nullptr,
                                int n_valid = 0) {
    if (!dl) env = nullptr;   // nothing to automate
    DitHeadOut h = dit_head(ctx, W, x_in, t_feat, cross, glob, c, dl, autodiff_safe, env);
    ggml_tensor* x = h.x0;
    for (int l = 0; l < c.depth; l++)
        x = dit_block(ctx, W, "dit." + std::to_string(l) + ".", x, h.context, h.gcond, pos, ones, c,
                      local_cond, dl, autodiff_safe, env, h.gcond0, h.context0, self_mask, ctrl, n_valid);
    return dit_tail(ctx, W, x, c, dl, autodiff_safe, env);
}

} // namespace sa3

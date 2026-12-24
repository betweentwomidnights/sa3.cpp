// lora_f16_adapter_test: an adapter stored in F16 must run through build_functional_lora like its
// F32 twin, over quantized and float bases. The F32 twin holds the same F16-rounded values, so the
// two differ only by what each kernel does with the stored type.
#include "lora.h"
#include "test_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include "rng.h"
#include <string>
#include <vector>

static int fails = 0;

static void expect(bool ok, const std::string& msg) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", msg.c_str()); fails++; }
}

// k-quants need row lengths that are a multiple of 256.
static const int64_t kIn = 512, kOut = 64, kSeq = 5;
static const std::string kStem = "dit.0.self.qkv";

struct TensorSpec { std::string name; int64_t ne0, ne1; ggml_type type; std::vector<float> data; };

static void build_model(sa3::GgufModel& m, ggml_backend_t backend, const std::vector<TensorSpec>& specs) {
    ggml_init_params ip = { (specs.size() + 4) * ggml_tensor_overhead(), nullptr, true };
    m.ctx = ggml_init(ip);
    m.backend = backend;
    m.owns_backend = false;
    for (const auto& s : specs) {
        ggml_tensor* t = ggml_new_tensor_2d(m.ctx, s.type, s.ne0, s.ne1);
        ggml_set_name(t, s.name.c_str());
        m.tensors[s.name] = t;
    }
    m.buf = ggml_backend_alloc_ctx_tensors(m.ctx, m.backend);
    for (const auto& s : specs) sa3::write_from_f32(m.tensors[s.name], s.data);
}

static std::vector<float> randn(sa3::Rng& rng, int64_t n, float scale) {
    std::vector<float> v((size_t)n);
    for (auto& x : v) x = rng.normal() * scale;
    return v;
}

static void round_to_f16(std::vector<float>& v) {
    for (auto& x : v) x = ggml_fp16_to_fp32(ggml_fp32_to_fp16(x));
}

static std::vector<TensorSpec> adapter_specs(const std::string& type, int64_t rank, ggml_type factors,
                                             const std::vector<float>& w, uint32_t seed) {
    sa3::Rng rng(seed);
    std::vector<TensorSpec> out;
    auto factor = [&](const char* suffix, int64_t ne0, int64_t ne1) {
        TensorSpec s{ kStem + suffix, ne0, ne1, factors, randn(rng, ne0 * ne1, 0.1f) };
        round_to_f16(s.data);
        out.push_back(std::move(s));
    };
    if (sa3::functional_lora_is_xs(type)) {
        factor(".U", rank, kOut);
        factor(".V", rank, kIn);
        factor(".M_xs", rank, rank);
    } else {
        factor(".lora_A", kIn, rank);
        factor(".lora_B", rank, kOut);
    }
    if (type.rfind("dora-rows", 0) == 0) {
        // 1-D tensors stay F32 in a shrunk adapter
        TensorSpec mag{ kStem + ".magnitude", kOut, 1, GGML_TYPE_F32, std::vector<float>((size_t)kOut) };
        for (int64_t o = 0; o < kOut; o++) {
            double s = 0;
            for (int64_t i = 0; i < kIn; i++) s += (double)w[o*kIn + i] * w[o*kIn + i];
            mag.data[(size_t)o] = (float)std::sqrt(s) * 1.15f;
        }
        out.push_back(std::move(mag));
    }
    return out;
}

// Output of one adapted layer. An empty chain gives the base layer.
static std::vector<float> run(ggml_backend_t backend, ggml_type base_type, ggml_type factors,
                              const std::vector<std::string>& chain,
                              const std::vector<float>& w, const std::vector<float>& x) {
    const std::string wname = kStem + ".weight";
    sa3::GgufModel base;
    build_model(base, backend, { { wname, kIn, kOut, base_type, w } });

    std::vector<sa3::LoraAdapter> adapters(chain.size());
    for (size_t i = 0; i < chain.size(); i++) {
        const int rank = 4 + 4*(int)i;
        build_model(adapters[i].gguf, backend, adapter_specs(chain[i], rank, factors, w, 70u + (uint32_t)i));
        adapters[i].type = chain[i];
        adapters[i].rank = rank;
        adapters[i].alpha = (float)rank;
        adapters[i].strength = 0.8f;
    }
    sa3::FunctionalLora fl;
    if (!chain.empty()) {
        fl = sa3::build_functional_lora(base, adapters, "");
        expect(fl.active, "functional path engaged");
    }

    ggml_init_params ip = { 256*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context* c = ggml_init(ip);
    ggml_tensor* xt = ggml_new_tensor_2d(c, GGML_TYPE_F32, kIn, kSeq);
    ggml_set_input(xt);
    ggml_tensor* y = sa3::dit_lin(c, base, wname, xt, nullptr, fl.active ? &fl.map : nullptr);
    ggml_cgraph* g = ggml_new_graph(c);
    ggml_build_forward_expand(g, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, backend);
    ggml_backend_tensor_set(xt, x.data(), 0, x.size()*sizeof(float));
    expect(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS, "graph compute");
    std::vector<float> out((size_t)(kOut*kSeq));
    ggml_backend_tensor_get(y, out.data(), 0, out.size()*sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(c);
    fl.free();
    for (auto& a : adapters) a.gguf.free();
    base.free();
    return out;
}

static double rel_diff(const std::vector<float>& a, const std::vector<float>& ref) {
    double num = 0, den = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        num += ((double)a[i] - ref[i]) * ((double)a[i] - ref[i]);
        den += (double)ref[i] * ref[i];
    }
    return std::sqrt(num / den);
}

int main() {
    sa3::Rng rng(4242);
    const std::vector<float> w = randn(rng, kIn*kOut, 0.05f), x = randn(rng, kIn*kSeq, 0.5f);
    const std::vector<std::vector<std::string>> chains = {
        { "lora" }, { "lora-xs" }, { "dora-rows" }, { "dora-rows-xs" },
        { "lora", "dora-rows" }, { "dora-rows", "lora" }, { "dora-rows", "dora-rows-xs" },
    };

    for (const Sa3TestBackend& b : sa3_test_backends()) {
        for (ggml_type base_type : { GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_F32 }) {
            const std::vector<float> plain = run(b.backend, base_type, GGML_TYPE_F32, {}, w, x);
            for (const auto& chain : chains) {
                std::string label = std::string(b.name) + " " + ggml_type_name(base_type);
                for (const auto& t : chain) label += " " + t;
                std::printf("  %-44s ", label.c_str());   // a bad operand type aborts: name the case first
                std::fflush(stdout);
                const std::vector<float> f32 = run(b.backend, base_type, GGML_TYPE_F32, chain, w, x);
                const std::vector<float> f16 = run(b.backend, base_type, GGML_TYPE_F16, chain, w, x);
                const double d = rel_diff(f16, f32), effect = rel_diff(f32, plain);
                std::printf("f16 vs f32 %.2e   adapter effect %.2e\n", d, effect);
                expect(d < 2e-3, label + ": an F16 adapter must match its F32 twin");
                expect(effect > 0.05, label + ": the adapter must change the output");
            }
        }
    }

    if (fails) { std::fprintf(stderr, "%d failure(s)\n", fails); return 1; }
    std::printf("OK\n");
    return 0;
}

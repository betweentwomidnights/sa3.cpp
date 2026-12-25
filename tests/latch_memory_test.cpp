// latch_memory_test.cpp -- steering heads that share one block of graph memory give the same numbers as
// heads with a block each, in any order, and hold one block between them.
#include "../src/latch.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>

static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); std::exit(1); }
    std::printf("  %s ok\n", what);
}

// A small head with random weights. `out` and `depth` may differ, so that the two graphs differ in size.
static std::string make_head(const std::filesystem::path& path, int seed, int out, int depth) {
    const int in = 8, D = 16, M = 32, F = 16;
    ggml_init_params ip = { (size_t)16 * 1024 * 1024, nullptr, false };
    ggml_context* ctx = ggml_init(ip);
    gguf_context* g = gguf_init_empty();
    std::mt19937 rng((uint32_t)seed);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    auto add = [&](const std::string& name, int a, int b) {
        ggml_tensor* t = b ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, a, b) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, a);
        ggml_set_name(t, name.c_str());
        for (int64_t i = 0; i < ggml_nelements(t); i++) ((float*)t->data)[i] = nd(rng);
        gguf_add_tensor(g, t);
    };
    gguf_set_val_u32(g, "latch.in_channels", in);  gguf_set_val_u32(g, "latch.out_channels", (uint32_t)out);
    gguf_set_val_u32(g, "latch.dim", D);           gguf_set_val_u32(g, "latch.depth", (uint32_t)depth);
    gguf_set_val_u32(g, "latch.heads", 2);         gguf_set_val_u32(g, "latch.mlp_dim", M);
    gguf_set_val_u32(g, "latch.freq_dim", F);
    add("latent_proj.weight", in, D);              add("latent_proj.bias", D, 0);
    add("t_embedder.mlp.0.weight", F, D);          add("t_embedder.mlp.0.bias", D, 0);
    add("t_embedder.mlp.2.weight", D, D);          add("t_embedder.mlp.2.bias", D, 0);
    for (int l = 0; l < depth; l++) {
        const std::string p = "blocks." + std::to_string(l) + ".";
        add(p + "attn.qkv.weight", D, 3 * D);
        add(p + "attn.proj.weight", D, D);         add(p + "attn.proj.bias", D, 0);
        add(p + "mlp.0.weight", D, M);             add(p + "mlp.0.bias", M, 0);
        add(p + "mlp.2.weight", M, D);             add(p + "mlp.2.bias", D, 0);
        add(p + "adaLN_mod.1.weight", D, 6 * D);   add(p + "adaLN_mod.1.bias", 6 * D, 0);
    }
    add("norm_final.weight", D, 0);                add("norm_final.bias", D, 0);
    add("out_proj.weight", D, out);                add("out_proj.bias", out, 0);
    if (!gguf_write_to_file(g, path.string().c_str(), false)) { std::fprintf(stderr, "cannot write %s\n", path.string().c_str()); std::exit(1); }
    gguf_free(g);
    ggml_free(ctx);
    return path.string();
}

struct Answer { std::vector<float> pred, grad; };

static Answer ask(sa3::LatchRunner& head, const std::vector<float>& x, float t) {
    Answer a;
    head.forward(x, t, a.pred);
    std::vector<float> up(a.pred.size());
    for (size_t i = 0; i < up.size(); i++) up[i] = a.pred[i] - 0.3f;
    head.backward_vjp(x, t, up, a.grad);
    return a;
}

int main() {
    std::printf("latch_memory_test\n");
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    check(backend != nullptr, "cpu backend");
    const auto dir = std::filesystem::temp_directory_path() / "sa3-latch-memory-test";
    std::filesystem::create_directories(dir);
    {
        const int T = 24;
        // the second is the larger one, so the shared block has to grow after the first head has used it
        const std::string paths[3] = { make_head(dir / "a.gguf", 1, 1, 2), make_head(dir / "b.gguf", 2, 3, 4),
                                       make_head(dir / "c.gguf", 3, 1, 2) };
        sa3::LatchRunner own[3], sharing[3];
        auto memory = std::make_shared<sa3::LatchMemory>();
        for (int i = 0; i < 3; i++) {
            own[i].load(paths[i], backend);     own[i].build(T);
            sharing[i].load(paths[i], backend); sharing[i].build(T, memory);
        }
        std::mt19937 rng(9);
        std::normal_distribution<float> nd;
        std::vector<float> x((size_t)8 * T);
        for (float& v : x) v = nd(rng);

        bool same = true, alive = true;
        for (int i : { 0, 1, 2, 1, 0, 0, 2, 1 }) {
            const float t = 0.1f + 0.2f * (float)i;
            const Answer want = ask(own[i], x, t), got = ask(sharing[i], x, t);
            same = same && want.pred == got.pred && want.grad == got.grad;
            for (float v : want.grad) alive = alive && std::isfinite(v);
        }
        check(alive, "finite gradients");
        check(same, "sharing gives the same numbers");

        // two heads in turn inside one evaluation: forward A, forward B, backward A
        std::vector<float> pa, pb, ga, ga2, up;
        sharing[0].forward(x, 0.5f, pa);
        up.assign(pa.size(), 1.0f);
        sharing[1].forward(x, 0.5f, pb);
        sharing[0].backward_vjp(x, 0.5f, up, ga);
        own[0].backward_vjp(x, 0.5f, up, ga2);
        check(ga == ga2, "a head picks up after another one used the memory");

        size_t biggest = 0, sum = 0;
        for (auto& h : own) { biggest = std::max(biggest, h.memory->size()); sum += h.memory->size(); }
        std::printf("  one block each %zu bytes, shared %zu\n", sum, memory->size());
        check(memory->size() == biggest, "the shared block is as large as the largest head needs");
    }
    ggml_backend_free(backend);
    std::filesystem::remove_all(dir);
    return 0;
}

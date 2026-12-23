// Owner: WINTERMUTE (created 2026-12-23)
// sa3-latch-probe -- run one LatCH head on a given latent, for comparison with PyTorch
// (tools/latch_parity.py).
//
//   sa3-latch-probe --model head.gguf --x x.npy --target target.npy --t 0.5 --out DIR [--loss NAME]
//
// x is (T, in_channels), target (T, out_channels), both float32. Writes DIR/pred.npy (T, C),
// DIR/up.npy (dL/dpred, T, C), DIR/grad.npy (dL/dx, T, in_channels) and prints the loss.
// --backend gpu runs on the GPU the engine would pick (default: cpu).
#include "latch.h"
#include "latch_guidance.h"
#include "npy.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::string model, x_path, target_path, out_dir, loss_override, device = "cpu";
    float t = 0.0f;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--model") model = argv[i+1];
        else if (a == "--x") x_path = argv[i+1];
        else if (a == "--target") target_path = argv[i+1];
        else if (a == "--t") t = std::strtof(argv[i+1], nullptr);
        else if (a == "--out") out_dir = argv[i+1];
        else if (a == "--loss") loss_override = argv[i+1];
        else if (a == "--backend") device = argv[i+1];    // cpu, or gpu: the engine's own choice
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (model.empty() || x_path.empty() || target_path.empty() || out_dir.empty()) {
        std::fprintf(stderr, "usage: %s --model G --x X.npy --target Y.npy --t T --out DIR [--loss NAME]\n", argv[0]);
        return 2;
    }
    try {
        ggml_backend_load_all();
        ggml_backend_t backend = device == "gpu" ? sa3::make_backend()
                                                 : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (!backend) { std::fprintf(stderr, "no backend\n"); return 1; }
        {
            sa3::LatchRunner head;
            head.load(model, backend);
            const sa3::npy::Array x = sa3::npy::read(x_path);
            const sa3::npy::Array target = sa3::npy::read(target_path);
            if (x.fortran_order || target.fortran_order || x.shape.size() != 2 || target.shape.size() != 2 ||
                (int)x.shape[1] != head.cfg.in_channels || (int)target.shape[1] != head.cfg.out_channels ||
                x.shape[0] != target.shape[0])
                throw std::runtime_error("x must be (T, in_channels) and target (T, out_channels), C order");
            const int T = (int)x.shape[0];
            const int C = head.cfg.out_channels;
            head.build(T);

            std::vector<float> pred, up, grad;
            head.forward(x.data, t, pred);
            const std::string loss = loss_override.empty() ? head.cfg.loss_type : loss_override;
            const float value = sa3::latch_guide::criterion_and_grad(loss, pred, target.data, C, T, 1.0f, up);
            head.backward_vjp(x.data, t, up, grad);

            const std::filesystem::path dir(out_dir);
            std::filesystem::create_directories(dir);
            sa3::npy::write(dir / "pred.npy", pred.data(), (uint64_t)T, (uint64_t)C, false);
            sa3::npy::write(dir / "up.npy", up.data(), (uint64_t)T, (uint64_t)C, false);
            sa3::npy::write(dir / "grad.npy", grad.data(), (uint64_t)T, (uint64_t)head.cfg.in_channels, false);
            std::printf("loss %s %.9g\n", loss.c_str(), value);
        }
        ggml_backend_free(backend);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "sa3-latch-probe: %s\n", e.what());
        return 1;
    }
    return 0;
}

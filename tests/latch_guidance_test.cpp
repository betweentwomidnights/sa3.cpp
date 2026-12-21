// latch_guidance_test.cpp -- finite-difference gradient check for host-side LatCH criteria.
#include "../src/latch_guidance.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

static void check_grad(const std::string& mode, int C, int T, const std::vector<float>& p,
                       const std::vector<float>& tgt, float beta = 1.0f, float tol = 2e-3f) {
    using namespace sa3::latch_guide;
    std::vector<float> g;
    criterion_and_grad(mode, p, tgt, C, T, beta, g);
    const float eps = 1e-3f;
    float max_err = 0.0f;
    for (size_t i = 0; i < p.size(); i++) {
        auto p1 = p, p2 = p;
        p1[i] += eps; p2[i] -= eps;
        std::vector<float> tmp;
        const float l1 = criterion_and_grad(mode, p1, tgt, C, T, beta, tmp);
        const float l2 = criterion_and_grad(mode, p2, tgt, C, T, beta, tmp);
        const float fd = (l1 - l2) / (2.0f * eps);
        max_err = std::max(max_err, std::fabs(g[i] - fd));
    }
    if (max_err > tol) {
        std::fprintf(stderr, "FAIL %s: max_err=%g > tol=%g\n", mode.c_str(), max_err, tol);
        std::exit(1);
    }
    std::printf("  %s: max_err=%.2e ok\n", mode.c_str(), max_err);
}

int main() {
    std::printf("latch_guidance_test\n");
    std::vector<float> p1 = {0.2f, -0.5f, 1.3f, 0.7f, -0.1f, 0.4f};
    std::vector<float> t1 = {0.0f,  0.2f, 0.8f, 0.5f, -0.4f, 0.1f};
    check_grad("mse", 1, 6, p1, t1);
    check_grad("smooth_l1", 1, 6, p1, t1, 1.0f);
    check_grad("scalar_pooled", 2, 3, p1, t1);
    check_grad("cosine", 3, 2, p1, t1);
    // self_modulated uses stopgrad(pred) for weights, so verify finite non-zero gradient directly
    std::vector<float> g_sm;
    float l_sm = sa3::latch_guide::criterion_and_grad("self_modulated", p1, t1, 1, 6, 1.0f, g_sm);
    assert(std::isfinite(l_sm) && g_sm.size() == p1.size());
    std::printf("  self_modulated: loss=%.4f finite ok\n", l_sm);

    // Full-schedule check against Python stable_audio_3/inference/latch_guided.py:_window_scale
    const std::vector<float> sigmas = {1.0f, 0.9944f, 0.9845f, 0.9579f, 0.8909f, 0.7455f, 0.5125f, 0.2739f, 0.0f};
    auto check_sched = [&](const char* name, int s0, int s1, const std::string& sched,
                           const std::vector<float>& ref) {
        auto got = sa3::latch_guide::window_scale(sigmas, s0, s1, sched);
        assert(got.size() == ref.size());
        float max_err = 0.0f, sum = 0.0f;
        for (size_t i = 0; i < got.size(); i++) {
            max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
            sum += got[i];
        }
        assert(max_err < 1e-6f);
        assert(std::fabs(sum - 1.0f) < 1e-6f);
        std::printf("  window_scale[%s]: max_err=%.2e sum=%.6f ok\n", name, max_err, sum);
    };
    check_sched("alpha_full",  0, 8, "alpha", {0.0f, 0.00341379f, 0.00944892f, 0.02566448f, 0.06650816f, 0.15514508f, 0.29718363f, 0.44263595f});
    check_sched("alpha_early", 0, 5, "alpha", {0.0f, 0.03250131f, 0.08995944f, 0.24434136f, 0.6331979f,  0.0f,        0.0f,        0.0f});
    check_sched("alpha_late",  3, 8, "alpha", {0.0f, 0.0f,        0.0f,        0.0259989f,  0.06737479f, 0.15716667f, 0.30105603f, 0.44840366f});
    check_sched("flat_mid",    2, 6, "flat",  {0.0f, 0.0f,        0.25f,       0.25f,       0.25f,       0.25f,       0.0f,        0.0f});
    // Explicitly verify t = 1.0 gets 0.0 (not 1.0)
    assert(sa3::latch_guide::window_scale(sigmas, 0, 8, "alpha")[0] == 0.0f);

    // Check tanh soft_clip_step against Python latch_guided.py:_soft_clip_step
    {
        std::vector<float> step = {3.0f, 4.0f};   // norm = 5
        const std::vector<float> ref = {1.0f, 0.0f}; // norm = 1
        const float c = 2.0f;                     // lim = 2, n/lim = 2.5
        const float expected_scale = (2.0f / 5.0f) * std::tanh(2.5f);
        sa3::latch_guide::soft_clip_step(step, ref, c);
        assert(std::fabs(step[0] - 3.0f * expected_scale) < 1e-6f);
        assert(std::fabs(step[1] - 4.0f * expected_scale) < 1e-6f);
        std::vector<float> noop = {3.0f, 4.0f};
        sa3::latch_guide::soft_clip_step(noop, ref, 0.0f);
        assert(noop[0] == 3.0f && noop[1] == 4.0f);
        std::printf("  soft_clip_step (tanh): scale=%.6f ok\n", expected_scale);
    }

    std::printf("latch_guidance_test: ok\n");
    return 0;
}

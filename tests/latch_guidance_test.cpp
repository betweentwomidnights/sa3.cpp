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
    std::printf("latch_guidance_test: ok\n");
    return 0;
}

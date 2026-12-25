// control_signal_test.cpp -- unit test for rate-agnostic [-1, 1] control signal mapping
// and arbitrary-length curve resampling (src/control_signal.h).
#include "../src/control_signal.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

static bool approx(float a, float b, float eps = 1e-5f) {
    return std::fabs(a - b) <= eps;
}

int main() {
    using namespace sa3::control;

    // 1. [-1, 1] -> raw -> standardized mapping (onset_density example)
    ControlNorm n;
    n.norm_min = 2.0f;
    n.norm_max = 12.0f;
    n.raw_mean = 6.835f;
    n.raw_std = 1.080f;
    n.standardized = true;

    assert(approx(norm_to_raw(-1.0f, n), 2.0f));
    assert(approx(norm_to_raw( 0.0f, n), 7.0f));
    assert(approx(norm_to_raw( 1.0f, n), 12.0f));
    assert(approx(norm_to_raw(-5.0f, n), 2.0f));   // clamped
    assert(approx(norm_to_raw( 5.0f, n), 12.0f));  // clamped
    assert(approx(norm_to_model(0.0f, n), (7.0f - 6.835f) / 1.080f, 1e-4f));
    assert(approx(raw_to_norm(norm_to_raw(0.37f, n), n), 0.37f, 1e-5f));

    // 2. Arbitrary-length curve resampling (N=1 constant, N=3 ramp -> T=5, multichannel)
    std::vector<float> out;
    resample_1d_to_T(std::vector<float>{0.5f}.data(), 1, 8, out);
    assert(out.size() == 8);
    for (float v : out) assert(approx(v, 0.5f));

    const float ramp[3] = {-1.0f, 0.0f, 1.0f};
    resample_1d_to_T(ramp, 3, 5, out);
    assert(approx(out[0], -1.0f));
    assert(approx(out[1], -0.5f));
    assert(approx(out[2],  0.0f));
    assert(approx(out[3],  0.5f));
    assert(approx(out[4],  1.0f));

    // 3. Multichannel [C=2, N=2] -> [2, 4]
    const float mc[4] = {0.0f, 1.0f, -1.0f, 1.0f};
    resample_mc_to_T(mc, 2, 2, 4, out);
    assert(out.size() == 8);
    assert(approx(out[0], 0.0f) && approx(out[3], 1.0f));
    assert(approx(out[4], -1.0f) && approx(out[7], 1.0f));
    assert(approx(out[5], -1.0f / 3.0f, 1e-4f));

    // 4. Sigma window gain envelope
    assert(approx(sigma_window_gain(0.5f, 0.2f, 0.8f, 0.1f), 1.0f));
    assert(approx(sigma_window_gain(0.1f, 0.2f, 0.8f, 0.1f), 0.0f));
    assert(approx(sigma_window_gain(0.25f, 0.2f, 0.8f, 0.1f), 0.5f));
    assert(approx(sigma_window_gain(0.75f, 0.2f, 0.8f, 0.1f), 0.5f));

    std::printf("control_signal_test: ok\n");
    return 0;
}

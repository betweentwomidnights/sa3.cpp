// strength_curve_test.cpp -- the strength scale, the hold it gives per step, and putting kept audio back.
#include "sa3_pipeline.h"

#include <cstdio>

// Not assert(): Release builds define NDEBUG and would compile the checks away.
#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond); return 1; } } while (0)

static bool near(float a, float b, float by = 1e-4f) { return std::fabs(a - b) <= by; }

int main() {
    // The model's own 8-step schedule: a strength of k/5 frees exactly k steps.
    const std::vector<float> sigmas = sa3::make_sa3_schedule(8, 1.0f, 128, "LogSNR", 2000.0f, -6.2f, 0.0f, 2.0f);
    CHECK(sigmas.size() == 9 && sigmas.front() == 1.0f && sigmas.back() == 0.0f);
    for (int k = 1; k <= 4; ++k)
        for (int step = 0; step < 8; ++step)
            CHECK(near(sa3::strength_hold(k / 5.0f, sigmas, step), step < 8 - k ? 1.0f : 0.0f, 1e-3f));
    for (int step = 0; step <= 8; ++step) {
        CHECK(sa3::strength_hold(0.0f, sigmas, step) == 0.0f && sa3::strength_hold(1.0f, sigmas, step) == 0.0f);
        CHECK(sa3::strength_hold(0.5f, sigmas, step) >= sa3::strength_hold(0.6f, sigmas, step));
    }
    CHECK(sa3::strength_hold(0.999f, sigmas, 2) > 0.99f && sa3::strength_hold(0.999f, sigmas, 3) < 0.01f);
    CHECK(sa3::strength_hold(0.001f, sigmas, 8) == 0.0f);                 // the last step is always free
    CHECK(near(sa3::strength_hold(0.3f, sigmas, 6), 0.5f, 1e-1f));        // between two levels: half held on one step
    CHECK(near(sa3::strength_hold(0.5f, {1.0f, 0.0f}, 0), 0.3629f));       // one step: the whole schedule is that step
    const std::vector<float> repeated = {1.0f, 1.0f, 0.5f, 0.5f, 0.0f};
    CHECK(sa3::strength_hold(0.5f, repeated, 0) == 1.0f && near(sa3::strength_hold(0.5f, repeated, 1), 0.7259f));

    // where a continuation ends
    using Curve = sa3::StrengthCurve;
    CHECK(sa3::strength_curve_end(Curve{{0.f, 0.f}, {4.f, 0.f}, {4.f, 1.f}, {8.f, 1.f}, {8.f, 0.f}, {20.f, 0.f}}) == 8.0f);
    CHECK(sa3::strength_curve_end(Curve{{0.f, 0.5f}}) == 0.0f && sa3::strength_curve_end(Curve{{0.f, 0.f}, {30.f, 0.f}}) == 0.0f);
    CHECK(sa3::strength_curve_end(Curve{{2.f, 1.f}, {6.f, 0.f}}) == 6.0f);

    // what is refused
    sa3::GenParams p;
    CHECK(sa3::strength_curve_error(p, false).empty());
    p.strength_curve = {{0.f, 0.f}, {4.f, 1.f}};
    CHECK(sa3::strength_curve_error(p, true).empty() && !sa3::strength_curve_error(p, false).empty());
    p.inpaint_start = 2.0f;
    CHECK(!sa3::strength_curve_error(p, true).empty());
    p.inpaint_start = -1.0f;
    for (std::pair<float, float> bad : {std::pair{-1.0f, 0.5f}, std::pair{1.0f, 1.1f}, std::pair{1.0f, -0.1f}, std::pair{1.0f, NAN}, std::pair{INFINITY, 1.0f}}) {
        p.strength_curve = {bad};
        CHECK(!sa3::strength_curve_error(p, true).empty());
    }

    // kept audio: frames of 10000 samples, 0-1 and 4 kept, output cut inside frame 4; the source ends at 35000
    const int n = 48000, stride = 50000, half = (int)std::lround(sa3::kKeptFadeSeconds * 44100.0f);
    std::vector<float> audio((size_t)n * 2, -1.0f), source((size_t)stride * 2, 1.0f);
    for (int s = 0; s < stride; ++s) source[(size_t)stride + s] = 2.0f;
    sa3::paste_kept_source(audio, n, 2, source.data(), 35000, stride, {1, 1, 0, 0, 1}, 10000);
    CHECK(audio[0] == 1.0f && audio[20000 - half - 1] == 1.0f && audio[(size_t)n] == 2.0f);      // no fade at the clip's start
    CHECK(near(audio[19999], -1.0f) && near(audio[20000 - half / 2], 0.0f, 1e-2f));
    for (int s = 20000; s < 40000; ++s) CHECK(audio[s] == -1.0f && audio[(size_t)n + s] == -1.0f);
    CHECK(near(audio[40000], -1.0f) && audio[n - 1] == 0.0f);                                    // silence past the source
    std::vector<float> all((size_t)n * 2, -1.0f);
    sa3::paste_kept_source(all, n, 2, source.data(), n, stride, {1, 1, 1, 1, 1}, 10000);
    CHECK(std::all_of(all.begin(), all.begin() + n, [](float v) { return v == 1.0f; }));

    printf("strength_curve_test: ok\n");
    return 0;
}

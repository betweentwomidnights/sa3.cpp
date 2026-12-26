#include "sa3_pipeline.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

static int fails = 0;

static void expect(bool ok, const std::string& message) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", message.c_str()); ++fails; }
}

int main() {
    std::printf("sampling_schedule_test\n");

    // Training conditions on seconds_total = ceil(n_samples / sr), whole seconds only, and the
    // schedule's effective length is ceil(int(seconds_total * sr) / 4096). A whole-second request
    // keeps exactly what it had; a fractional one rounds up (sa3.cpp#108).
    const auto one_second = sa3::text2music_duration(44100, 12, 4096);
    expect(one_second.schedule_frames == 11, "1 s schedule length must use the seconds, not SAME-S even alignment");
    expect(one_second.seconds_total == 1.0f, "1 s conditions on 1 s");
    const auto two_seconds = sa3::text2music_duration(88200, 22, 4096);
    expect(two_seconds.schedule_frames == 22 && two_seconds.seconds_total == 2.0f,
           "2 s conditions on 2 s over 22 frames");
    struct Case { int samples; float seconds; int frames; };
    for (const Case c : {Case{66150, 2.0f, 22}, Case{97020, 3.0f, 33}, Case{110250, 3.0f, 33},
                         Case{88201, 3.0f, 33}, Case{1, 1.0f, 11}}) {
        const auto d = sa3::text2music_duration(c.samples, 0, 4096);
        expect(d.seconds_total == c.seconds && d.schedule_frames == c.frames,
               std::to_string(c.samples) + " samples must condition on " + std::to_string((int)c.seconds) +
               " whole seconds over " + std::to_string(c.frames) + " frames, not " +
               std::to_string(d.seconds_total) + " over " + std::to_string(d.schedule_frames));
    }
    // --frames 22 is 2.043 s of audio: training would call that 3 s, not 2.043.
    const auto frames_only = sa3::text2music_duration(0, 22, 4096);
    expect(frames_only.seconds_total == 3.0f && frames_only.schedule_frames == 33,
           "--frames conditions on whole seconds covering its frames");
    // The canvas a 1.5 s request generates on covers its 2 conditioned seconds even with no tail.
    expect(sa3::text2music_canvas_frames(two_seconds.seconds_total, 0.0f, 4096) == 22,
           "a 2 s canvas with no tail is 22 frames");

    const auto transform_length = sa3::transform_duration(330750, 4096, 1);
    expect(transform_length.schedule_frames == 87, "transform schedule must include the 0.5 s margin");
    expect(std::fabs(transform_length.seconds_total - 8.0f) < 1e-7f,
           "transform conditioner must include the 0.5 s margin");
    expect(transform_length.canvas_samples == 151 * 4096,
           "transform canvas must include 6 s of hidden headroom");
    const auto small_transform_length = sa3::transform_duration(330750, 4096, 2);
    expect(small_transform_length.canvas_samples == 152 * 4096,
           "SAME-S transform canvas must align to an even latent frame count");

    const std::vector<std::string> shifts = {"LogSNR", "Flux", "Full", "None"};
    const std::vector<float> starts = {0.01f, 0.5f, 0.85f, 1.0f};

    for (const auto& shift : shifts) {
        float p1 = 0.f, p2 = 0.f, p3 = 0.f, p4 = 0.f;
        sa3::dist_shift_defaults(shift, p1, p2, p3, p4);
        for (float sigma_max : starts) {
            for (int steps : {1, 2, 8, 16}) {
                const auto schedule = sa3::make_sa3_schedule(steps, sigma_max, 128,
                                                             shift, p1, p2, p3, p4);
                const std::string tag = shift + " sigma=" + std::to_string(sigma_max)
                                      + " steps=" + std::to_string(steps);
                expect(schedule.size() == (size_t)steps + 1, tag + ": wrong size");
                expect(std::fabs(schedule.front() - sigma_max) < 1e-7f, tag + ": wrong start");
                expect(schedule.back() == 0.0f, tag + ": wrong end");
                for (size_t i = 1; i < schedule.size(); ++i) {
                    expect(std::isfinite(schedule[i]), tag + ": non-finite timestep");
                    expect(schedule[i] >= 0.0f && schedule[i] <= 1.0f,
                           tag + ": timestep is out of range");
                }
            }
        }
    }

    // PyTorch builds linspace(sigma_max, 0) before LogSNR shift. Its first interior
    // point can rise above sigma_max, and ping-pong must accept that schedule.
    float p1 = 0.f, p2 = 0.f, p3 = 0.f, p4 = 0.f;
    sa3::dist_shift_defaults("LogSNR", p1, p2, p3, p4);
    const auto transform = sa3::make_sa3_schedule(8, 0.5f, 128, "LogSNR", p1, p2, p3, p4);
    expect(transform[1] > transform[0], "transform LogSNR must shift the scaled timestep");
    const float logsnr = p4 - (0.5f * 7.0f / 8.0f) * (p4 - p2);
    expect(std::fabs(transform[1] - 1.0f / (1.0f + std::exp(logsnr))) < 1e-6f,
           "transform LogSNR must match the upstream first interior timestep");
    const auto legacy = sa3::make_sa3_schedule(8, 0.5f, 128, "LogSNR", p1, p2, p3, p4, true);
    expect(legacy[1] < legacy[0], "legacy schedule must remain descending");
    const float old_logsnr = p4 - (7.0f / 8.0f) * (p4 - p2);
    const float old_first = 0.5f / (1.0f + std::exp(old_logsnr));
    expect(std::fabs(legacy[1] - old_first) < 1e-6f,
           "legacy schedule must preserve the former shift-then-scale calculation");
    float x = 0.25f, velocity = 0.1f, noise = -0.4f;
    sa3::sampling::rf_pingpong_step(&x, &velocity, &noise, 1, transform[0], transform[1]);
    const float expected = (1.0f - transform[1]) * (0.25f - transform[0] * velocity)
                         + transform[1] * noise;
    expect(std::fabs(x - expected) < 1e-6f, "ping-pong must accept an upward first timestep");

    // Fixed-prefix continuation follows one clean/noise path at every step,
    // independently of model velocity and fresh step noise. The rest of the
    // canvas follows the ordinary ping-pong update without being overwritten.
    {
        const float clean[] = {2.f, -3.f, 4.f, -5.f};
        const float fixed_noise[] = {-1.f, 2.f, -3.f, 4.f};
        std::vector<float> canvas = {99.f, 99.f, 99.f, 99.f, 6.f, -7.f};
        sa3::sampling::rf_impose_prefix(canvas.data(), clean, fixed_noise, 4, 1.f);
        expect(canvas == std::vector<float>({-1.f, 2.f, -3.f, 4.f, 6.f, -7.f}),
               "initial prefix is fixed noise and generated suffix is untouched");
        const float velocity[] = {100.f, -100.f, 200.f, -200.f, 1.f, -2.f};
        const float fresh_noise[] = {9.f, 9.f, 9.f, 9.f, 3.f, 4.f};
        sa3::sampling::rf_pingpong_step(canvas.data(), velocity, fresh_noise, canvas.size(), 1.f, .25f);
        sa3::sampling::rf_impose_prefix(canvas.data(), clean, fixed_noise, 4, .25f);
        expect(canvas == std::vector<float>({1.25f, -1.75f, 2.25f, -2.75f, 4.5f, -2.75f}),
               "intermediate prefix uses fixed trajectory; suffix uses model and fresh noise");
        sa3::sampling::rf_pingpong_step(canvas.data(), velocity, fresh_noise, canvas.size(), .25f, 0.f);
        sa3::sampling::rf_impose_prefix(canvas.data(), clean, fixed_noise, 4, 0.f);
        expect(canvas == std::vector<float>({2.f, -3.f, 4.f, -5.f, 4.25f, -2.25f}),
               "final prefix is exactly clean; generated suffix is not pinned");
        bool rejected = false;
        try { sa3::sampling::rf_impose_prefix(canvas.data(), clean, fixed_noise, 4, INFINITY); }
        catch (const std::invalid_argument&) { rejected = true; }
        expect(rejected, "non-finite prefix timesteps are rejected");
    }
    {   // Re-noising from 0.8: the shifted schedule rises on its first step, and stable_audio_3 follows it.
        float x[2] = {1.0f, -2.0f};
        const float v[2] = {0.5f, 1.0f};
        sa3::sampling::rf_euler_step(x, v, 2, 0.8f, 0.9f);
        expect(std::fabs(x[0] - 1.05f) < 1e-6f && std::fabs(x[1] + 1.9f) < 1e-6f, "Euler follows a rising first step");
        int refused = 0;
        for (float bad : {-0.1f, 1.1f, NAN})
            try { sa3::sampling::rf_euler_step(x, v, 2, 0.8f, bad); } catch (const std::invalid_argument&) { refused++; }
        expect(refused == 3, "Euler refuses timesteps outside 0..1");
    }

    // Init encode for inpaint: a continuation of a 4 s source by 30 s (+6 s ending) is a 431-frame
    // canvas whose window runs to the end. The encode must cover the kept frames and stop well
    // short of the canvas, and anything keeping input after its window must encode it all.
    {
        const int T = 431, keep = 40;   // 4 s source, mask pulled back into it
        const int chunked = sa3::init_encode_frames(T, keep, T, 128, 32, 1);
        expect(chunked == 128, "a short kept region must stop at the first tile edge");
        const int mono_l = sa3::init_encode_frames(T, keep, T, 0, 0, 1);
        expect(mono_l == keep + sa3::kInitEncodeLookaheadFrames,
               "a monolithic encode must cover the kept frames plus the lookahead");
        const int mono_s = sa3::init_encode_frames(T, 41, T, 0, 0, 2);
        expect(mono_s % 2 == 0 && mono_s >= 41 + sa3::kInitEncodeLookaheadFrames,
               "SAME-S needs an even frame count");
        expect(sa3::init_encode_frames(T, keep, 300, 128, 32, 1) == T,
               "input kept after the window needs the whole canvas");
        expect(sa3::init_encode_frames(T, T, T, 128, 32, 1) == T, "nothing regenerated, nothing saved");
        expect(sa3::init_encode_frames(60, 50, 60, 0, 0, 1) == 60, "never more than the canvas");
    }

    // The chunked saving is only safe if every kept frame is written by the same tile, fed the same
    // audio, as in the full canvas's plan: the stitch keeps the last write, so compare owners.
    {
        auto owners = [](int total, int size, int overlap) {
            std::vector<int> owner((size_t)total, -1);
            for (const sa3::ChunkTile& tl : sa3::plan_chunks(total, size, overlap))
                for (int t = tl.left; t < tl.right; t++) owner[(size_t)(tl.out + t)] = tl.src;
            return owner;
        };
        int checked = 0;
        for (int T = 128; T <= 700; T++) {
            const std::vector<int> full = owners(T, 128, 32);
            for (int keep = 0; keep <= T; keep += 3) {
                const int e = sa3::init_encode_frames(T, keep, T, 128, 32, 1);
                if (e == T) continue;
                expect(e >= 128 && e < T, "a chunked early stop must be a whole plan inside the canvas");
                const std::vector<int> part = owners(e, 128, 32);
                for (int t = 0; t < keep; t++)
                    if (part[(size_t)t] != full[(size_t)t]) {
                        expect(false, "kept frame " + std::to_string(t) + " of T=" + std::to_string(T) +
                                      " (keep " + std::to_string(keep) + ", encode " + std::to_string(e) +
                                      ") comes from a different tile");
                        break;
                    }
                ++checked;
            }
        }
        expect(checked > 1000, "the early stop must actually apply across ordinary continuations");
        std::printf("init encode: %d early stops checked tile-for-tile\n", checked);
    }

    // Samplers against the reference implementations: the expected values come from running
    // stable_audio_3's and stable-audio-tools' own functions on v = 0.5x + 0.3 - t in float64.
    {
        using sa3::sampling::Sampler;
        auto integrate = [](Sampler sampler, float clamp, const std::vector<float>& sigmas) {
            std::vector<float> x = {1.0f, -2.0f, 0.25f}, v(3);
            sa3::sampling::RfDpmppState dpmpp;
            dpmpp.log_snr_clamp = clamp;
            for (size_t i = 0; i + 1 < sigmas.size(); ++i) {
                for (size_t j = 0; j < 3; ++j) v[j] = 0.5f * x[j] + 0.3f - sigmas[i];
                sa3::sampling::rf_sampler_step(sampler, x.data(), v.data(), nullptr, 3,
                                               sigmas[i], sigmas[i + 1], dpmpp);
            }
            return x;
        };
        auto matches = [](const std::vector<float>& got, const std::vector<double>& want) {
            for (size_t j = 0; j < want.size(); ++j)
                if (!(std::fabs(got[j] - want[j]) < 2e-6)) return false;
            return true;
        };
        const std::vector<float> full = {1.0f, 0.9f, 0.6f, 0.3f, 0.0f};
        const std::vector<float> rising = {0.85f, 0.9f, 0.5f, 0.2f, 0.0f};   // a shifted init-noise start
        expect(matches(integrate(Sampler::Euler, 0.0f, full), {0.832957500, -0.917298750, 0.395393438}),
               "Euler must match stable_audio_3");
        expect(matches(integrate(Sampler::Euler, 0.0f, rising), {0.828070000, -1.053830000, 0.357595000}),
               "Euler must accept a rising first step");
        expect(matches(integrate(Sampler::Dpmpp, 1e-10f, full), {0.803837255, -0.966273708, 0.361309514}),
               "DPM++ must match stable_audio_3 from t=1");
        expect(matches(integrate(Sampler::Dpmpp, 0.0f, full), {0.805010388, -0.964300710, 0.362682614}),
               "unclamped DPM++ must match stable-audio-tools from t=1");
        expect(matches(integrate(Sampler::Dpmpp, 1e-10f, rising), {0.748813268, -1.191079463, 0.263840085}),
               "DPM++ must accept a rising first step");
        const std::vector<float> still = integrate(Sampler::Dpmpp, 1e-10f, {1.0f, 0.9f, 0.9f, 0.6f, 0.3f, 0.0f});
        expect(matches(still, {0.803837255, -0.966273708, 0.361309514}), "a repeated timestep must change nothing");

        bool threw = false;
        try { integrate(Sampler::Dpmpp3mSde, 0.0f, full); } catch (const std::logic_error&) { threw = true; }
        expect(threw, "a V-prediction sampler must not integrate rectified-flow velocities");
    }

    // Sampler names and the default each model gets.
    {
        using sa3::sampling::Sampler;
        for (Sampler s : {Sampler::Auto, Sampler::Euler, Sampler::Dpmpp, Sampler::PingPong,
                          Sampler::Dpmpp2mSde, Sampler::Dpmpp3mSde})
            expect(sa3::sampling::parse_sampler(sa3::sampling::sampler_name(s)) == s,
                   std::string("sampler name round-trip: ") + sa3::sampling::sampler_name(s));
        for (const char* bad : {"eular", "", "Euler"}) {
            bool threw = false;
            try { (void)sa3::sampling::parse_sampler(bad); } catch (const std::invalid_argument&) { threw = true; }
            expect(threw, std::string("unknown sampler must be rejected: '") + bad + "'");
        }
        bool threw = false;
        try { sa3::require_rf_sampler(Sampler::Dpmpp2mSde); } catch (const std::invalid_argument&) { threw = true; }
        expect(threw, "SA3 must reject the SDE samplers");

        // Which samplers each objective takes. Ping-pong is for ARC-distilled models only.
        auto accepts = [](Sampler s, const char* objective) {
            try { return sa3::sampling::resolve_sampler(s, objective) == s; }
            catch (const std::invalid_argument&) { return false; }
        };
        expect(accepts(Sampler::PingPong, "rf_denoiser"), "a distilled model takes ping-pong");
        expect(!accepts(Sampler::PingPong, "rectified_flow"), "a base model must reject ping-pong");
        expect(!accepts(Sampler::PingPong, "v"), "a V-prediction model must reject ping-pong");
        for (const char* objective : {"rf_denoiser", "rectified_flow"}) {
            expect(accepts(Sampler::Euler, objective) && accepts(Sampler::Dpmpp, objective),
                   std::string(objective) + " takes Euler and DPM++");
            expect(!accepts(Sampler::Dpmpp2mSde, objective) && !accepts(Sampler::Dpmpp3mSde, objective),
                   std::string(objective) + " must reject the SDE samplers");
        }
        expect(accepts(Sampler::Dpmpp2mSde, "v") && accepts(Sampler::Dpmpp3mSde, "v") &&
               !accepts(Sampler::Euler, "v"), "V-prediction takes only the SDE samplers");
        for (const char* objective : {"rf_denoiser", "rectified_flow", "v"})
            expect(sa3::sampling::resolve_sampler(Sampler::Auto, objective) ==
                   sa3::sampling::default_sampler(objective), "auto must resolve to the objective's default");

        sa3::GgufModel dit;
        dit.gguf = gguf_init_empty();
        auto model_default = [&] { return sa3::sampling::default_sampler(sa3::sa3_dit_objective(dit)); };
        expect(model_default() == Sampler::PingPong, "a distilled DiT defaults to ping-pong");
        gguf_set_val_bool(dit.gguf, "dit.training_base", false);
        expect(model_default() == Sampler::PingPong, "training_base=false defaults to ping-pong");
        gguf_set_val_bool(dit.gguf, "dit.training_base", true);
        expect(model_default() == Sampler::Euler, "a base DiT defaults to Euler");
        gguf_set_val_str(dit.gguf, "dit.objective", "rf_denoiser");
        expect(model_default() == Sampler::PingPong, "dit.objective decides when present");
        dit.free();
    }

    if (fails) { std::fprintf(stderr, "%d failure(s)\n", fails); return 1; }
    std::printf("OK\n");
    return 0;
}

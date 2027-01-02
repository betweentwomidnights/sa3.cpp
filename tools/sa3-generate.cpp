// sa3-generate: standalone text2music. prompt string -> WAV, no PyTorch in the loop.
// tokenize -> T5Gemma encode -> conditioning assembly (learned padding + seconds)
// -> ping-pong sampler over the DiT -> SAME-L decode -> WAV.
#include "gguf_model.h"
#include "tokenizer.h"
#include "t5gemma.h"
#include "dit.h"
#include "same_ae.h"
#include "lora.h"
#include "sa3_pipeline.h"
#include "npy.h"
#include "prompt_pool.h"
#include "env.h"
#include "rng.h"
#include "wav.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

// (expo_features / wall_time_s / profile_* / tensor_to_host / set_swa_bias moved to sa3_pipeline.h)

// "sec:amount,sec:amount,..." -> breakpoints
static bool parse_envelope(const std::string& spec, std::vector<std::pair<float,float>>& out, const char* flag) {
    for (size_t at = 0; at < spec.size(); ) {
        size_t comma = spec.find(',', at); if (comma == std::string::npos) comma = spec.size();
        const std::string bp = spec.substr(at, comma - at);
        const size_t colon = bp.find(':');
        if (colon == std::string::npos) { fprintf(stderr, "%s: '%s' is not sec:amount\n", flag, bp.c_str()); return false; }
        out.push_back({(float)atof(bp.substr(0, colon).c_str()), (float)atof(bp.substr(colon + 1).c_str())});
        at = comma + 1;
    }
    return true;
}

static bool parse_layer_filter(sa3::LoraSpec& adapter, const char* filter, const char* flag) {
    try {
        adapter.excluded_layers = sa3::compile_lora_filter(filter);
        return true;
    } catch (const std::invalid_argument& e) {
        fprintf(stderr, "%s: %s\n", flag, e.what());
        return false;
    }
}

int main(int argc, char** argv) {
    sa3::load_dotenv();   // ./.env -> SA3_* defaults (real env wins); must precede every getenv below
    const bool prof = sa3::profile_enabled();
    const double t_total0 = sa3::wall_time_s();
    const char* tok_p = nullptr; const char* t5_p = nullptr; const char* dit_p = nullptr; const char* same_p = nullptr;
    const char* cond_p = nullptr;            // per-variant conditioner sidecar gguf (optional; falls back to --t5 if bundled)
    const char* model_variant = nullptr;     // --model: resolve the 5 base ggufs by naming convention
    const char* encoding = "f16";            // --encoding f16|f32|q4_k_m|q5_k_m|q5_k|q8_0 (which DiT precision --model picks)
    const char* t5_encoding = "";            // --t5-encoding: text encoder precision; "" = auto (prefers F16)
    const char* ae_encoding = "";            // --ae-encoding: autoencoder precision; "" = auto (prefers F32)
    const char* env_md = getenv("SA3_MODELS_DIR");
    const char* models_dir = (env_md && *env_md) ? env_md : "models";  // --models-dir / SA3_MODELS_DIR
    const char* env_ad = getenv("SA3_ADAPTERS_DIR");
    const char* adapters_dir = (env_ad && *env_ad) ? env_ad : nullptr; // --adapters-dir / SA3_ADAPTERS_DIR (else = models_dir)
    std::string prompt = "Upbeat funk groove with slap bass, bright horns, tight drums";
    const char* wav_p = "song.wav";
    const char* latent_out_p = nullptr;   // --latent-out: the sampled latent as .npy (256, frames)
    const char* audio_out_p = nullptr;    // --audio-out: the audio as float .npy (2, samples)
    const char* latent_in_p = nullptr;    // --latent-in: a latent .npy to start from
    const char* cond_out_p = nullptr;     // --cond-out: the text conditioning as .npy (256, 768)
    const char* cond_in_p = nullptr;      // --cond-in: such a file in place of a prompt
    std::vector<const char*> lane_cond_p; // --lane-cond-in, one per lane
    const char* encode_prompt_p = nullptr;  // --encode-prompt: a prompt to turn into conditioning (no generation)
    sa3::CondSample sample;               // --cond-sample: conditioning drawn from --pool in place of a prompt
    bool sample_set = false;
    long long sample_seed = -1;           // --sample-seed; negative = the render's
    bool prompt_set = false;
    std::vector<std::pair<int, int>> regenerate;   // --regenerate FROM:TO (latent frames)
    std::vector<float> hold_depth, sigmas;         // --hold-depth, --sigmas
    bool decode = true;                   // --no-decode: stop at the latent
    const char* decode_p = nullptr;       // --decode: a latent .npy to turn into audio (no generation)
    const char* encode_p = nullptr;       // --encode: a float audio .npy (channels, samples) at 44.1 kHz to turn into a latent
    sa3::StrengthCurve strength_curve;             // --strength-curve: how much of --init or --latent-in each moment keeps
    std::vector<std::pair<float,float>> lora_envelope;   // --lora-envelope: strength automation
    std::string lora_envelope_mode = "velocity";         // --lora-envelope-mode velocity|layer
    std::vector<sa3::GenParams::LoraLane> lanes;          // --lane ... (see usage)
    float lane_isolation = 0.0f, lane_isolation_until = 0.9f, lane_average_until = 0.0f;
    const char* init_p = nullptr;            // audio2audio / inpaint: source WAV (encoded to z_init)
    float init_noise_level = 0.85f;          // sigma_max for audio2audio (1.0 == text2music)
    float inpaint_start = -1.0f, inpaint_end = -1.0f;   // inpaint: regenerate this [start,end] sec region
    std::vector<sa3::LoraSpec> lora_specs;   // applied in flag order
    bool keep_models = false;        // --keep-models: don't free TE/DIT early (keep all resident)
    int encode_chunk_size = 0, encode_overlap = 32;     // outer SAME-L encode tiling; 0 = monolithic
    int decode_chunk_size = 0, decode_overlap = 32;     // outer SAME-L decode tiling; 0 = monolithic
    int frames = 128, steps = 8; long long seed = -1;  // omitted/negative => random (resolved below)
    std::string rng = "torch-cuda"; unsigned rng_cuda_blocks = sa3::kDefaultRngCudaBlocks;
    int cpu_threads = 0;
    bool frames_set = false, duration_set = false, threads_set = false;
    double duration_sec = 0.0;
    std::string dist_shift = "LogSNR";                  // schedule warp: LogSNR|Flux|Full|None
    bool legacy_schedule = false;
    sa3::sampling::Sampler sampler = sa3::sampling::Sampler::Auto;   // --sampler
    float ds_p1 = 2000.0f, ds_p2 = -6.2f, ds_p3 = 0.0f, ds_p4 = 2.0f;   // LogSNR defaults (per-type, see --dist-shift)
    bool padding_mask = false;                          // mask the padded canvas tail, as stable_audio_3 does with flash_attn
    float duration_padding_sec = 6.0f;                  // text2music schedule headroom (0 = let the model end the piece)
    std::string negative_prompt;                        // CFG negative prompt (only used when cfg_scale != 1)
    float cfg_scale = 1.0f, cfg_rescale = 0.0f, apg_scale = 1.0f, cfg_norm_threshold = 0.0f;
    float cfg_interval_min = 0.0f, cfg_interval_max = 1.0f;
    sa3::LoudnessParams loudness = sa3::loudness_defaults_from_env();
    sa3::SpliceParams splice = sa3::splice_defaults_from_env();   // continuation splice; SA3_CONTINUE_*
    for (int i = 1; i < argc; i++) {
        if      (!strcmp(argv[i], "--model")  && i+1 < argc) model_variant = argv[++i];
        else if (!strcmp(argv[i], "--encoding") && i+1 < argc) encoding = argv[++i];
        else if (!strcmp(argv[i], "--t5-encoding") && i+1 < argc) t5_encoding = argv[++i];
        else if (!strcmp(argv[i], "--ae-encoding") && i+1 < argc) ae_encoding = argv[++i];
        else if (!strcmp(argv[i], "--models-dir") && i+1 < argc) models_dir = argv[++i];
        else if (!strcmp(argv[i], "--adapters-dir") && i+1 < argc) adapters_dir = argv[++i];
        else if (!strcmp(argv[i], "--tok")    && i+1 < argc) tok_p = argv[++i];
        else if (!strcmp(argv[i], "--t5")     && i+1 < argc) t5_p = argv[++i];
        else if (!strcmp(argv[i], "--dit")    && i+1 < argc) dit_p = argv[++i];
        else if (!strcmp(argv[i], "--same")   && i+1 < argc) same_p = argv[++i];
        else if (!strcmp(argv[i], "--cond")   && i+1 < argc) cond_p = argv[++i];
        else if (!strcmp(argv[i], "--prompt") && i+1 < argc) { prompt = argv[++i]; prompt_set = true; }
        else if (!strcmp(argv[i], "--frames") && i+1 < argc) { frames = atoi(argv[++i]); frames_set = true; }
        else if (!strcmp(argv[i], "--duration") && i+1 < argc) { duration_sec = atof(argv[++i]); duration_set = true; }
        else if (!strcmp(argv[i], "--steps")  && i+1 < argc) steps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i+1 < argc) { cpu_threads = atoi(argv[++i]); threads_set = true; }
        else if (!strcmp(argv[i], "--seed")   && i+1 < argc) seed = strtoll(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "--rng")    && i+1 < argc) rng = argv[++i];
        else if (!strcmp(argv[i], "--rng-cuda-blocks") && i+1 < argc) rng_cuda_blocks = (unsigned)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--out")    && i+1 < argc) wav_p = argv[++i];
        else if (!strcmp(argv[i], "--latent-out") && i+1 < argc) latent_out_p = argv[++i];
        else if (!strcmp(argv[i], "--audio-out")  && i+1 < argc) audio_out_p = argv[++i];
        else if (!strcmp(argv[i], "--latent-in")  && i+1 < argc) latent_in_p = argv[++i];
        else if (!strcmp(argv[i], "--cond-out") && i+1 < argc) cond_out_p = argv[++i];
        else if (!strcmp(argv[i], "--cond-in")  && i+1 < argc) cond_in_p = argv[++i];
        else if (!strcmp(argv[i], "--encode-prompt") && i+1 < argc) encode_prompt_p = argv[++i];
        else if (!strcmp(argv[i], "--cond-sample") && i+1 < argc) { sample.sampler = argv[++i]; sample_set = true; }
        else if (!strcmp(argv[i], "--pool") && i+1 < argc) {
            if (!sa3::load_prompt_file(std::filesystem::u8path(argv[++i]), sample.prompts)) {
                fprintf(stderr, "--pool: cannot read prompts from %s\n", argv[i]);
                return 1;
            }
        }
        else if (!strcmp(argv[i], "--sample-seed") && i+1 < argc) sample_seed = strtoll(argv[++i], nullptr, 10);
        else if (!strcmp(argv[i], "--sample-tokens") && i+1 < argc) sample.tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--sample-sources") && i+1 < argc) sample.sources = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--sample-temperature") && i+1 < argc) sample.temperature = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--no-decode")) decode = false;
        else if (!strcmp(argv[i], "--regenerate") && i+1 < argc) {
            int from = 0, to = 0, used = 0;
            const char* v = argv[++i];
            if (sscanf(v, "%d:%d%n", &from, &to, &used) != 2 || v[used] || from < 0 || to <= from) {
                fprintf(stderr, "--regenerate expects FROM:TO in latent frames, 0 <= FROM < TO\n");
                return 1;
            }
            regenerate.push_back({from, to});
        }
        else if ((!strcmp(argv[i], "--hold-depth") || !strcmp(argv[i], "--sigmas")) && i+1 < argc) {
            const char* flag = argv[i];
            std::vector<float>& out = !strcmp(flag, "--sigmas") ? sigmas : hold_depth;
            out.clear();
            for (const char* p = argv[++i];; ++p) {
                char* end = nullptr;
                const float v = strtof(p, &end);
                if (end == p || (*end && *end != ',') || !(v >= 0.0f && v <= 1.0f)) {
                    fprintf(stderr, "%s expects comma-separated numbers from 0 to 1\n", flag);
                    return 1;
                }
                out.push_back(v);
                p = end;
                if (!*p) break;
            }
        }
        else if (!strcmp(argv[i], "--decode")     && i+1 < argc) decode_p = argv[++i];
        else if (!strcmp(argv[i], "--encode")     && i+1 < argc) encode_p = argv[++i];
        else if (!strcmp(argv[i], "--init")   && i+1 < argc) init_p = argv[++i];
        else if (!strcmp(argv[i], "--init-noise-level") && i+1 < argc) init_noise_level = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--legacy-schedule")) legacy_schedule = true;
        else if (!strcmp(argv[i], "--sampler")) {
            try {
                sampler = sa3::sampling::parse_sampler(i+1 < argc ? argv[++i] : "");
                sa3::require_rf_sampler(sampler);
            } catch (const std::invalid_argument& e) {
                fprintf(stderr, "--sampler auto|pingpong|euler|dpmpp: %s\n", e.what());
                return 1;
            }
        }
        else if (!strcmp(argv[i], "--inpaint-start") && i+1 < argc) inpaint_start = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--inpaint-end")   && i+1 < argc) inpaint_end   = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--lora")   && i+1 < argc) lora_specs.push_back({argv[++i], 1.0f});
        else if (!strcmp(argv[i], "--lora-envelope-mode") && i+1 < argc) lora_envelope_mode = argv[++i];
        else if (!strcmp(argv[i], "--strength-curve") && i+1 < argc) {
            if (!parse_envelope(argv[++i], strength_curve, "--strength-curve")) return 1;
        }
        else if (!strcmp(argv[i], "--lora-envelope") && i+1 < argc) {
            if (!parse_envelope(argv[++i], lora_envelope, "--lora-envelope")) return 1;
        }
        else if (!strcmp(argv[i], "--lane-isolation") && i+1 < argc) lane_isolation = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--lane-isolation-until") && i+1 < argc) lane_isolation_until = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--lane-average-until") && i+1 < argc) lane_average_until = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--lane") && i+1 < argc) {             // "name[+name...]" starts a lane
            sa3::GenParams::LoraLane ln;
            const std::string spec = argv[++i];
            for (size_t at = 0; at <= spec.size(); ) {
                size_t plus = spec.find('+', at); if (plus == std::string::npos) plus = spec.size();
                if (plus > at) ln.loras.push_back({spec.substr(at, plus - at), 1.0f});
                at = plus + 1;
            }
            lanes.push_back(std::move(ln));
            lane_cond_p.push_back(nullptr);
        }
        else if ((!strcmp(argv[i], "--lane-envelope") || !strcmp(argv[i], "--lane-prompt") ||
                  !strcmp(argv[i], "--lane-strength") || !strcmp(argv[i], "--lane-cond-in")) && i+1 < argc) {
            if (lanes.empty()) { fprintf(stderr, "%s must follow a --lane\n", argv[i]); return 1; }
            const std::string flag = argv[i], val = argv[++i];
            if (flag == "--lane-envelope") { if (!parse_envelope(val, lanes.back().envelope, "--lane-envelope")) return 1; }
            else if (flag == "--lane-prompt") lanes.back().prompt = val;
            else if (flag == "--lane-cond-in") lane_cond_p.back() = argv[i];
            else for (auto& ls : lanes.back().loras) ls.strength = (float)atof(val.c_str());
        }
        else if (!strcmp(argv[i], "--lane-layer-filter")) {
            if (lanes.empty() || argc - i < 3) {
                fprintf(stderr, "--lane-layer-filter INDEX PATTERNS must follow a --lane\n");
                return 1;
            }
            const char* index = argv[++i];
            const char* end = index + strlen(index);
            size_t number = 0;
            const auto parsed = std::from_chars(index, end, number);
            auto& adapters = lanes.back().loras;
            if (parsed.ec != std::errc{} || parsed.ptr != end || number == 0 || number > adapters.size()) {
                fprintf(stderr, "--lane-layer-filter INDEX must name a 1-based adapter in the preceding lane\n");
                return 1;
            }
            if (!parse_layer_filter(adapters[number - 1], argv[++i], "--lane-layer-filter")) return 1;
        }
        else if (!strcmp(argv[i], "--lora-strength") && i+1 < argc) {   // sets the most recent --lora
            if (lora_specs.empty()) { fprintf(stderr, "--lora-strength must follow a --lora\n"); return 1; }
            lora_specs.back().strength = (float)atof(argv[++i]);
        }
        else if (!strcmp(argv[i], "--lora-layer-filter")) {
            if (lora_specs.empty() || i + 1 >= argc) {
                fprintf(stderr, "--lora-layer-filter PATTERNS must follow a --lora\n");
                return 1;
            }
            if (!parse_layer_filter(lora_specs.back(), argv[++i], "--lora-layer-filter")) return 1;
        }
        else if (!strcmp(argv[i], "--lora-interval")) {
            if (lora_specs.empty() || i + 1 >= argc) {
                fprintf(stderr, "--lora-interval MIN,MAX must follow a --lora\n");
                return 1;
            }
            const std::string bounds = argv[++i];
            const size_t comma = bounds.find(',');
            sa3::LoraInterval interval;
            if (comma == std::string::npos || !sa3::parse_float_text(bounds.substr(0, comma).c_str(), interval.min) ||
                !sa3::parse_float_text(bounds.c_str() + comma + 1, interval.max) || !interval.valid()) {
                fprintf(stderr, "--lora-interval MIN,MAX: %s\n", sa3::kLoraIntervalError);
                return 1;
            }
            lora_specs.back().interval = interval;
        }
        else if (!strcmp(argv[i], "--dist-shift") && i+1 < argc) {   // selects type + its default params
            dist_shift = argv[++i];
            sa3::dist_shift_defaults(dist_shift, ds_p1, ds_p2, ds_p3, ds_p4);
        }
        else if (!strcmp(argv[i], "--dist-shift-params") && i+1 < argc) {   // override the 4 params (follows --dist-shift)
            if (sscanf(argv[++i], "%f,%f,%f,%f", &ds_p1, &ds_p2, &ds_p3, &ds_p4) != 4) {
                fprintf(stderr, "--dist-shift-params expects p1,p2,p3,p4 (meaning depends on --dist-shift)\n");
                return 1;
            }
        }
        else if (!strcmp(argv[i], "--duration-padding") && i+1 < argc) duration_padding_sec = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--padding-mask")) padding_mask = true;
        else if (!strcmp(argv[i], "--negative-prompt") && i+1 < argc) negative_prompt = argv[++i];
        else if (!strcmp(argv[i], "--cfg-scale") && i+1 < argc) cfg_scale = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--cfg-rescale") && i+1 < argc) cfg_rescale = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--apg-scale") && i+1 < argc) apg_scale = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--cfg-norm-threshold") && i+1 < argc) cfg_norm_threshold = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--cfg-interval") && i+1 < argc) {
            if (sscanf(argv[++i], "%f,%f", &cfg_interval_min, &cfg_interval_max) != 2) {
                fprintf(stderr, "--cfg-interval expects min,max\n"); return 1;
            }
        }
        else if (!strcmp(argv[i], "--chunked-decode")) decode_chunk_size = 128;
        else if (!strcmp(argv[i], "--chunked-encode")) encode_chunk_size = 128;
        else if (!strcmp(argv[i], "--encode-chunk-size") && i+1 < argc) encode_chunk_size = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--encode-overlap") && i+1 < argc) encode_overlap = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--decode-chunk-size") && i+1 < argc) decode_chunk_size = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--decode-overlap") && i+1 < argc) decode_overlap = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--keep-models")) keep_models = true;   // disable progressive VRAM frees
        else if (!strcmp(argv[i], "--latent-rescale") && i+1 < argc) loudness.latent_rescale = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--latent-shift") && i+1 < argc) loudness.latent_shift = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--latent-target-std") && i+1 < argc) {
            loudness.latent_target_std_enabled = true;
            loudness.latent_target_std = (float)atof(argv[++i]);
        }
        else if (!strcmp(argv[i], "--no-latent-target-std")) loudness.latent_target_std_enabled = false;
        else if (!strcmp(argv[i], "--latent-adapt-min") && i+1 < argc) loudness.latent_adapt_min = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--latent-adapt-max") && i+1 < argc) loudness.latent_adapt_max = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--peak-normalize-db") && i+1 < argc) {
            loudness.peak_normalize_enabled = true;
            loudness.peak_normalize_db = (float)atof(argv[++i]);
        }
        else if (!strcmp(argv[i], "--no-peak-normalize")) loudness.peak_normalize_enabled = false;
        else if (!strcmp(argv[i], "--limiter-ceiling-db") && i+1 < argc) {
            loudness.limiter_enabled = true;
            loudness.limiter_ceiling_db = (float)atof(argv[++i]);
        }
        else if (!strcmp(argv[i], "--no-limiter")) loudness.limiter_enabled = false;
        else if (!strcmp(argv[i], "--limiter-knee") && i+1 < argc) loudness.limiter_knee = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--no-splice")) splice.enabled = false;
        else if (!strcmp(argv[i], "--mask-overlap") && i+1 < argc) splice.mask_overlap = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--splice-xfade") && i+1 < argc) splice.xfade = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--no-splice-gain-match")) splice.gain_match = false;
    }
    // --model <variant>: fill the five base ggufs from <models-dir> by the naming convention.
    // Explicit --tok/--t5/--cond/--dit/--same still win (override per-slot).
    std::vector<std::string> resolved; resolved.reserve(5);   // keep resolved paths alive for the char* slots
    if (model_variant) {
        const std::string mv = model_variant, md = models_dir;
        // Share the suffix mapping with ModelPaths::resolve (server/libsa3) instead of repeating it:
        // the old local `(f32 ? F32 : F16)` collapsed every other value to F16, so --encoding q4_km
        // silently generated from the F16 weights.
        const std::string ENC = sa3::encoding_suffix(encoding);
        if (ENC.empty()) {
            fprintf(stderr, "[sa3] unknown --encoding '%s' (expected f16|f32|q4_k_m|q5_k_m|q5_k|q8_0)\n", encoding);
            exit(1);
        }
        auto fill = [&](const char*& slot, const std::string& prefix, const std::string& suffix) {
            if (slot) return;                                  // explicit flag overrides the convention
            std::string p = sa3::resolve_one(md, prefix, suffix);
            if (p.empty()) {
                fprintf(stderr, "[sa3] --model %s: no %s*%s in %s/ (run: python tools/download_models.py --variant %s)\n",
                        mv.c_str(), prefix.c_str(), suffix.c_str(), md.c_str(), mv.c_str());
                exit(1);
            }
            resolved.push_back(std::move(p)); slot = resolved.back().c_str();
        };
        fill(tok_p,  "t5gemma-b-b-ul2-v1.0-vocab",             ".gguf");
        if (!t5_p) {   // shared encoder; --t5-encoding picks the precision, "" = auto (prefers F16)
            std::string terr, p = sa3::resolve_text_encoder(md, t5_encoding, terr);
            if (p.empty()) {
                fprintf(stderr, "[sa3] --model %s: %s in %s/ (run: python tools/download_models.py --variant %s)\n",
                        mv.c_str(), terr.c_str(), md.c_str(), mv.c_str());
                exit(1);
            }
            resolved.push_back(std::move(p)); t5_p = resolved.back().c_str();
        }
        fill(cond_p, "stable-audio-3-" + mv + "-conditioner-", ".gguf");        // F32
        fill(dit_p,  "stable-audio-3-" + mv + "-dit-",  "-" + ENC + ".gguf");
        if (!same_p) {  // own axis from the DiT: --encoding used to take SAME down with it
            std::string aerr, p = sa3::resolve_autoencoder(md, mv, ae_encoding, ENC, aerr);
            if (p.empty()) {
                fprintf(stderr, "[sa3] --model %s: %s in %s/ (run: python tools/download_models.py --variant %s)\n",
                        mv.c_str(), aerr.c_str(), md.c_str(), mv.c_str());
                exit(1);
            }
            resolved.push_back(std::move(p)); same_p = resolved.back().c_str();
        }
    }
    // --lora <name|path>: a bare name resolves to <adapters-dir>/lora-<name>-*.gguf (adapters can live
    // anywhere via SA3_ADAPTERS_DIR/--adapters-dir; defaults to the models dir). A real path is used as-is.
    const char* adir = adapters_dir ? adapters_dir : models_dir;
    std::vector<sa3::LoraSpec*> to_resolve;
    for (auto& spec : lora_specs) to_resolve.push_back(&spec);
    for (auto& ln : lanes) for (auto& spec : ln.loras) to_resolve.push_back(&spec);
    for (auto* specp : to_resolve) {
        auto& spec = *specp;
        if (std::filesystem::exists(sa3::utf8_path(spec.path))) continue;
        std::string p = sa3::resolve_lora_file(adir, spec.path);
        if (p.empty()) {
            fprintf(stderr, "[sa3] --lora %s: not a file and no lora-%s-*.gguf in %s/\n",
                    spec.path.c_str(), spec.path.c_str(), adir);
            exit(1);
        }
        spec.path = std::move(p);
    }

    const bool inpaint = (inpaint_start >= 0.0f || inpaint_end >= 0.0f);   // inpaint mode (needs --init source)
    if (!tok_p || !t5_p || !dit_p || !same_p) {
        fprintf(stderr, "usage: sa3-generate (--model medium|small-music|small-sfx [--encoding f16|f32|q4_k_m|q5_k_m|q5_k|q8_0] [--models-dir DIR]\n"
                        "                     [--t5-encoding ENC  text encoder precision; default auto, prefers F16]\n"
                        "                     [--ae-encoding ENC  autoencoder precision; default auto, prefers F32]\n"
                        "                     | --tok <f> --t5 <f> --cond <f> --dit <f> --same <f>)\n"
                        "                     --prompt \"...\" [--lora NAME|PATH [--lora-strength S] [--lora-layer-filter PATTERNS] [--lora-interval MIN,MAX]]...\n"
                        "                     [--lora-envelope SEC:AMT,SEC:AMT... [--lora-envelope-mode velocity|layer]]\n"
                        "                     [--lane NAME[+NAME...] --lane-envelope SEC:AMT,... [--lane-strength S] [--lane-prompt \"...\" | --lane-cond-in F] [--lane-layer-filter INDEX PATTERNS]...]...\n"
                        "                     [--lane-isolation B [--lane-isolation-until SIGMA]] [--lane-average-until SIGMA] [--duration SEC | --frames N] [--steps N] [--threads N] [--seed S] [--rng mt19937|torch-cuda [--rng-cuda-blocks N]]\n"
                        "                     [--dist-shift LogSNR|Flux|Full|None [--dist-shift-params p1,p2,p3,p4]] [--legacy-schedule] [--duration-padding SEC] [--padding-mask]\n"
                        "                     [--sampler auto|pingpong|euler|dpmpp  default auto: pingpong, or euler on a base model]\n"
                        "                     [--cfg-scale S [--negative-prompt \"...\"] [--cfg-rescale R] [--cfg-interval min,max] [--apg-scale A] [--cfg-norm-threshold T]] [--out song.wav]\n"
                        "                     latents (.npy): [--latent-out F] [--audio-out F] [--no-decode] [--sigmas S0,S1,...,0]\n"
                        "                     [--latent-in F [--init-noise-level L] [--regenerate FROM:TO]... | [--hold-depth D0,D1,...]]\n"
                        "                     [--strength-curve SEC:S,SEC:S...]  (with --init or --latent-in: 0 keeps, 1 regenerates)\n"
                        "                     conditioning (.npy): [--cond-out F] [--cond-in F  in place of --prompt] | --encode-prompt \"...\" --cond-out F  text encoder alone\n"
                        "                     autoencoder alone: --decode LATENT --audio-out F | --encode AUDIO --latent-out F\n"
                        "                     continuation splice (with --init + --inpaint-start): [--no-splice] [--mask-overlap SEC] [--splice-xfade SEC] [--no-splice-gain-match]\n");
        return 1;
    }
    if (duration_set && frames_set) {
        fprintf(stderr, "use either --duration SEC or --frames N, not both\n");
        return 1;
    }
    int target_n_samp = 0;
    if (duration_set) {
        if (!std::isfinite(duration_sec) || duration_sec <= 0.0) {
            fprintf(stderr, "--duration must be a positive number of seconds\n");
            return 1;
        }
        if (init_p) {
            fprintf(stderr, "--duration is for text2music; --init audio determines output length (use --inpaint-end for continuation/inpaint)\n");
            return 1;
        }
        const double samples_d = std::round(duration_sec * 44100.0);
        if (samples_d < 1.0 || samples_d > (double)std::numeric_limits<int>::max()) {
            fprintf(stderr, "--duration is out of range\n");
            return 1;
        }
        target_n_samp = (int)samples_d;
        frames = std::max(1, (target_n_samp + 4095) / 4096);
        if (frames & 1) frames++;  // SAME-S needs even latent frame counts; harmless for SAME-L.
    }
    if (frames <= 0) {
        fprintf(stderr, "--frames must be positive\n");
        return 1;
    }
    if (threads_set && cpu_threads <= 0) {
        fprintf(stderr, "--threads must be positive\n");
        return 1;
    }
    if (encode_chunk_size < 0 || encode_overlap < 0 ||
        (encode_chunk_size > 0 && encode_overlap >= encode_chunk_size) ||
        decode_chunk_size < 0 || decode_overlap < 0 ||
        (decode_chunk_size > 0 && decode_overlap >= decode_chunk_size)) {
        fprintf(stderr, "invalid encode/decode chunk size or overlap (overlap must be >= 0 and < chunk size)\n");
        return 1;
    }
    sa3::normalize_loudness_params(loudness);
    std::string loudness_err;
    if (!sa3::validate_loudness_params(loudness, loudness_err)) {
        fprintf(stderr, "invalid loudness settings: %s\n", loudness_err.c_str());
        return 1;
    }
    std::string splice_err;
    if (!sa3::validate_splice_params(splice, splice_err)) {
        fprintf(stderr, "invalid splice settings: %s\n", splice_err.c_str());
        return 1;
    }

    // ---------- build model paths + the request, then run the shared pipeline ----------
    sa3::ModelPaths paths;
    paths.tok = tok_p; paths.t5 = t5_p; paths.dit = dit_p; paths.same = same_p;
    if (cond_p) paths.cond = cond_p;

    sa3::GenParams params;
    params.prompt            = (cond_in_p || sample_set) && !prompt_set ? "" : prompt;
    params.frames            = frames;
    params.target_n_samp     = target_n_samp;
    params.steps             = steps;
    const uint64_t seed_resolved = sa3::pick_seed(seed);   // -1 => random
    params.seed              = seed_resolved;
    params.rng               = rng;
    params.rng_cuda_blocks   = rng_cuda_blocks;
    params.init_noise_level  = init_noise_level;
    params.inpaint_start     = inpaint_start;
    params.inpaint_end       = inpaint_end;
    params.encode_chunk_size = encode_chunk_size;
    params.encode_overlap    = encode_overlap;
    params.decode_chunk_size = decode_chunk_size;
    params.decode_overlap    = decode_overlap;
    params.loudness          = loudness;
    params.splice            = splice;
    params.dist_shift        = dist_shift;
    params.legacy_schedule   = legacy_schedule;
    params.regenerate        = std::move(regenerate);
    params.hold_depth        = std::move(hold_depth);
    params.strength_curve    = std::move(strength_curve);
    params.sigmas            = std::move(sigmas);
    params.decode            = decode;
    params.sampler           = sampler;
    params.ds_p1 = ds_p1; params.ds_p2 = ds_p2; params.ds_p3 = ds_p3; params.ds_p4 = ds_p4;
    params.duration_padding_sec = duration_padding_sec;
    params.padding_mask = padding_mask;
    params.negative_prompt   = negative_prompt;
    params.cfg_scale = cfg_scale; params.cfg_rescale = cfg_rescale; params.apg_scale = apg_scale;
    params.cfg_norm_threshold = cfg_norm_threshold;
    params.cfg_interval_min = cfg_interval_min; params.cfg_interval_max = cfg_interval_max;
    params.keep_models       = keep_models;   // no on_progress -> the pipeline prints the step lines itself
    params.loras = std::move(lora_specs);
    params.lora_envelope = lora_envelope;
    params.lora_envelope_mode = lora_envelope_mode;
    params.lora_lanes = lanes;
    params.lane_isolation = lane_isolation;
    params.lane_isolation_until = lane_isolation_until;
    params.lane_average_until = lane_average_until;

    if (init_p) {   // audio2audio / inpaint source WAV -> raw planar samples + rate (pipeline resamples)
        int n_samp = 0, n_ch = 0, sr = 0;
        params.init_audio = sa3::read_wav_planar(init_p, n_samp, n_ch, sr);
        params.init_n_samp = n_samp; params.init_n_ch = n_ch; params.init_sample_rate = sr;
    }

    try {
        sa3::Pipeline pipe;
        pipe.load(paths, cpu_threads);
        auto write_cond = [&](const std::vector<float>& cond) {
            sa3::npy::write_cond(std::filesystem::u8path(cond_out_p), cond.data(), pipe.text_tokens(), pipe.text_dim());
        };
        if (encode_prompt_p) {          // the text encoder alone
            if (!cond_out_p) throw std::invalid_argument("--encode-prompt needs --cond-out");
            write_cond(pipe.encode_prompt(encode_prompt_p, false));
            printf("encoded the prompt -> %s\n", cond_out_p);
            return 0;
        }
        if (decode_p || encode_p) {     // the autoencoder alone
            sa3::CodecOpts codec;
            codec.chunk_size = decode_p ? decode_chunk_size : encode_chunk_size;
            codec.overlap    = decode_p ? decode_overlap    : encode_overlap;
            if (decode_p) {
                if (!audio_out_p) throw std::invalid_argument("--decode needs --audio-out");
                int T = 0, ch = 0, n = 0;
                const std::vector<float> z = sa3::npy::read_latent(std::filesystem::u8path(decode_p), pipe.latent_channels(), T);
                const std::vector<float> audio = pipe.decode(z, T, codec, ch, n);
                sa3::npy::write_planar(std::filesystem::u8path(audio_out_p), audio.data(), ch, n);
                printf("decoded %d latent frames -> %s\n", T, audio_out_p);
            } else {
                if (!latent_out_p) throw std::invalid_argument("--encode needs --latent-out");
                int ch = 0, n = 0, T = 0;
                const std::vector<float> audio = sa3::npy::read_planar(std::filesystem::u8path(encode_p), ch, n);
                const std::vector<float> z = pipe.encode(audio, ch, n, 44100, codec, T);
                sa3::npy::write_latent(std::filesystem::u8path(latent_out_p), z.data(), T, pipe.latent_channels());
                printf("encoded %d samples -> %s (%d frames)\n", n, latent_out_p, T);
            }
            return 0;
        }
        if (!decode && !latent_out_p) throw std::invalid_argument("--no-decode needs --latent-out");
        if (!decode && audio_out_p) throw std::invalid_argument("--no-decode makes no audio, so there can be no --audio-out");
        if (latent_in_p) {
            int T = 0;
            params.latent_in = sa3::npy::read_latent(std::filesystem::u8path(latent_in_p), pipe.latent_channels(), T);
        }
        auto read_cond = [&](const char* path) {
            return path ? sa3::npy::read_cond(std::filesystem::u8path(path), pipe.text_tokens(), pipe.text_dim()) : std::vector<float>();
        };
        params.cond_in = read_cond(cond_in_p);
        if (sample_set) {
            if (cond_in_p || prompt_set) throw std::invalid_argument("--cond-sample takes the place of --prompt and --cond-in");
            sample.seed = sample_seed < 0 ? seed_resolved : (uint64_t)sample_seed;
            sa3::Pipeline::SampledCond drawn = pipe.sample_cond(sample, keep_models);
            if (sample.sampler == "cross") for (int k : drawn.sources) printf("  from: %s\n", sample.prompts[k].c_str());
            params.cond_in = std::move(drawn.cond);
        }
        for (size_t k = 0; k < lane_cond_p.size(); ++k) params.lora_lanes[k].cond_in = read_cond(lane_cond_p[k]);
        sa3::GenResult r = pipe.generate(params);
        if (cond_out_p) write_cond(r.cond);
        double tp = sa3::wall_time_s();
        if (decode) sa3::write_wav_planar(wav_p, r.samples.data(), r.n_samp, r.n_ch, r.sample_rate);
        if (latent_out_p)
            sa3::npy::write_latent(std::filesystem::u8path(latent_out_p), r.latent.data(), r.latent_sample_size, r.latent_channels);
        if (audio_out_p)
            sa3::npy::write_planar(std::filesystem::u8path(audio_out_p), r.samples.data(), r.n_ch, r.n_samp);
        sa3::profile_log(prof, "write_wav", sa3::wall_time_s() - tp);
        const double elapsed = sa3::wall_time_s() - t_total0;
        if (decode)
            printf("wrote %s  (audio %.2fs, elapsed %.2fs, seed %llu)\n",
                   wav_p, (float)r.n_samp / r.sample_rate, elapsed, (unsigned long long)seed_resolved);
        else
            printf("wrote %s  (%d latent frames, elapsed %.2fs, seed %llu)\n",
                   latent_out_p, r.latent_sample_size, elapsed, (unsigned long long)seed_resolved);
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    sa3::profile_log(prof, "total", sa3::wall_time_s() - t_total0);
    return 0;
}

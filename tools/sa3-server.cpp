// sa3-server: a small HTTP server over the shared sa3 Pipeline — a PROOF OF CONCEPT that mirrors
// gary4local's async job model, so a gary4juce-style client can drive it as a drop-in (SA3 on :8006).
//   POST /generate {prompt, duration, steps, seed, rng, rng_cuda_blocks, negative_prompt, cfg_*, dist_shift,
//                   duration_padding_sec, loras[], lora_envelope[[sec,amount]], lora_envelope_mode,
//                   lora_lanes[{loras[], envelope[[sec,amount]], prompt}], lane_isolation(_until),
//                   lane_average_until,
//                   init_path, keep_models}
//                 -> {success, session_id, seed}   (generation runs in the background)
//   POST /generate/loop {prompt, duration, bpm?, bars?, ...}
//                 -> {success, session_id, seed, bpm, bars, loop_duration, gen_duration}
//   GET  /poll_status/<session_id>
//                 -> {success, generation_in_progress, progress, step, total_steps, status,
//                     queue_status, audio_data (base64 wav, on "completed"), meta:{seed}}
//   POST /load, /reload -> initialize/reinitialize the selected pipeline without generating
//   POST /unload   -> idle-only full backend release; orchestrator owns the unload policy
//   GET  /ready    -> initialization readiness (not persistent weight residency)
//   GET  /health   -> quick lifecycle state/error/capabilities while model work runs
// The Pipeline carries the reusable primitives (incl. GenParams::on_progress); a synchronous or SSE
// transport is left to real apps — this server only demonstrates the poll_status pattern.
#include "sa3_pipeline.h"
#include "npy.h"
#include "work_dir.h"
#include "env.h"
#include "wav.h"
#include "embedded_web.h"
#include "lora_convert.h"
#include "prompt_pool.h"
#include "runtime_props.h"

#include "httplib.h"
#include "yyjson.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

std::mutex g_mtx;                         // serialize: one generation (one GPU graph) at a time
std::mutex g_selection_mtx;               // short reads for /health without waiting on inference
std::unique_ptr<sa3::Pipeline> g_pipe;    // initialized on /load or first generate; freed on /unload
std::atomic<bool> g_loaded{false};        // lock-free view for /health (won't block during a gen)
struct LifecycleState {
    bool loading = false;
    bool changing = false;
    size_t active_generations = 0;        // includes queued jobs, not only the graph holding g_mtx
    std::string error;
    double last_load_seconds = 0.0;
};
std::mutex g_lifecycle_mtx;              // short admission/state reads; never held across model work
LifecycleState g_lifecycle;

// An idle lifecycle operation reserves admission before taking g_mtx. No new
// job can slip between the idle check and a model switch/unload/reload.
struct LifecycleOperation {
    bool entered = false;
    LifecycleOperation() {
        std::lock_guard<std::mutex> lk(g_lifecycle_mtx);
        if (!g_lifecycle.changing && g_lifecycle.active_generations == 0) {
            g_lifecycle.changing = true;
            entered = true;
        }
    }
    ~LifecycleOperation() {
        if (entered) {
            std::lock_guard<std::mutex> lk(g_lifecycle_mtx);
            g_lifecycle.changing = false;
        }
    }
    LifecycleOperation(const LifecycleOperation&) = delete;
    LifecycleOperation& operator=(const LifecycleOperation&) = delete;
};

struct GenerationReservation {
    ~GenerationReservation() {
        std::lock_guard<std::mutex> lk(g_lifecycle_mtx);
        --g_lifecycle.active_generations;
    }
};
std::string g_variant   = "medium";
std::string g_encoding  = "f16";
// Text-encoder precision, resolved apart from g_encoding -- the combination worth having on a
// small box is a quantized DiT with an F16 encoder. Empty => auto (prefers F16, and never a
// quantized tier on its own). See docs/DISTRIBUTION.md.
std::string g_t5_encoding;
// Autoencoder precision, resolved apart from g_encoding too. It rode on that field, so a
// quantized DiT quietly quantized SAME as well -- the last net the audio crosses, and the one
// audio2audio crosses twice per iteration. Empty => auto (prefers F32, then F16).
std::string g_ae_encoding;
std::string g_models_dir;
std::string g_adapters_dir;
// --rng / SA3_RNG and --rng-cuda-blocks / SA3_RNG_CUDA_BLOCKS: the noise for requests that do not
// name one. The default is torch-cuda at the grid cap of the DGX Spark serving gary4juce's remote
// SA3, so gary4juce's remote/local switch gives the same clip for the same seed; point the cap at
// another PyTorch service's GPU to match that one, or pass mt19937 for sa3.cpp's older noise.
std::string g_work_dir;        // --work-dir: latents, conditioning and float audio pass through here by name (work_dir.h)
std::string g_dit_override;    // --dit: a DiT file in place of the variant's own, e.g. medium-base
std::string g_rng = "torch-cuda";
uint32_t g_rng_cuda_blocks = sa3::kDefaultRngCudaBlocks;
std::string g_prompts_dir;
std::string g_source_loras_dir;
std::string g_web_dir;                    // --web-dir: override the embedded inference page with local assets
std::string g_audio_in_dir;               // --audio-in-dir: init-audio pool a browser can list/upload to
int g_cpu_threads = 0;

// --- async job registry (mirrors gary4local /poll_status) ---
struct Job {
    std::string status = "queued";        // queued | generating | encoding | completed | failed
    int      progress = 0;                // 0..100
    int      step = 0, total_steps = 0;
    std::string audio_b64;                // base64 wav, filled on completion
    std::string loudness_json;
    std::string splice_json;
    std::string sample_json;              // what cond_sample drew
    int prefix_latent_tokens = 0, latent_sample_size = 0;
    float conditioning_seconds_total = 0.0f;
    int conditioning_latent_frames = 0;
    std::string sampler;
    std::string audio_file, latent_file, cond_file;  // names in the work folder; audio_file is in place of audio_b64
    std::string error;
    uint64_t seed = 0;
    double   created = 0.0;
    double   finished = 0.0;
};
std::mutex jobs_mtx;

// What a job reads and writes in the work folder. Render is a normal generation that may also write files.
struct ForgeJob {
    enum Kind { Render, Decode, Encode, EncodePrompt } kind = Render;
    std::filesystem::path in_path, latent_path, audio_path, cond_path;
    std::string latent_name, audio_name, cond_name;
    std::filesystem::path cond_in_path;
    std::vector<std::filesystem::path> lane_cond_paths;     // one per lane, empty = none
    std::optional<sa3::CondSample> sample;                  // conditioning to sample in place of a prompt
    int sample_rate = 44100;            // of the audio given to /encode
};

// Optional file name under `key`. False, with `err`, when it is there but not a usable name.
bool work_name(yyjson_val* root, const char* key, std::filesystem::path& path, std::string& name, std::string& err) {
    yyjson_val* v = yyjson_obj_get(root, key);
    if (!v || yyjson_is_null(v)) return true;
    if (!yyjson_is_str(v)) { err = std::string(key) + " must be a file name"; return false; }
    name = std::string(yyjson_get_str(v), yyjson_get_len(v));
    if (!sa3::work_file(g_work_dir, name, path, err)) { err = std::string(key) + ": " + err; return false; }
    return true;
}

bool parse_cond_sample(yyjson_val* root, uint64_t seed, std::optional<sa3::CondSample>& sample, std::string& err);

// The files a render reads and writes, with the parsed fields that depend on them.
bool parse_work_files(yyjson_val* root, const sa3::GenParams& params, ForgeJob& forge, std::string& err) {
    std::string in_name, cond_in;
    if (!work_name(root, "latent_out", forge.latent_path, forge.latent_name, err) ||
        !work_name(root, "audio_out", forge.audio_path, forge.audio_name, err) ||
        !work_name(root, "cond_out", forge.cond_path, forge.cond_name, err) ||
        !work_name(root, "latent_in", forge.in_path, in_name, err) ||
        !work_name(root, "cond_in", forge.cond_in_path, cond_in, err)) return false;

    std::error_code ec;
    const std::pair<const char*, const std::string&> outputs[] = {
        {"latent_out", forge.latent_name}, {"audio_out", forge.audio_name}, {"cond_out", forge.cond_name}};
    for (size_t i = 0; i < 3; ++i)
        for (size_t j = 0; j < i; ++j)
            if (!outputs[i].second.empty() && sa3::same_work_file(outputs[i].second, outputs[j].second)) {
                err = std::string(outputs[j].first) + " and " + outputs[i].first + " must be different files";
                return false;
            }
    auto check_input = [&](const char* key, const std::string& name, const std::filesystem::path& path) {
        if (name.empty()) return true;
        for (const auto& out : outputs)
            if (sa3::same_work_file(name, out.second)) err = std::string("the output would overwrite ") + key;
        if (err.empty() && !std::filesystem::is_regular_file(path, ec)) err = "no such file: " + name;
        return err.empty();
    };
    if (!check_input("latent_in", in_name, forge.in_path) || !check_input("cond_in", cond_in, forge.cond_in_path)) return false;
    const char* two_sources = "prompt and cond_in both set the conditioning; give one";
    if (!cond_in.empty() && !params.prompt.empty()) { err = two_sources; return false; }
    if (!parse_cond_sample(root, params.seed, forge.sample, err)) return false;
    if (forge.sample && (!cond_in.empty() || !params.prompt.empty())) {
        err = "cond_sample takes the place of prompt and cond_in; give one";
        return false;
    }
    for (size_t k = 0; k < params.lora_lanes.size(); ++k) {
        std::filesystem::path path;
        std::string name;
        if (!work_name(yyjson_arr_get(yyjson_obj_get(root, "lora_lanes"), k), "cond_in", path, name, err) ||
            !check_input("cond_in", name, path)) return false;
        if (!name.empty() && !params.lora_lanes[k].prompt.empty()) { err = std::string("lora_lanes: ") + two_sources; return false; }
        forge.lane_cond_paths.push_back(std::move(path));
    }

    const bool from_latent = !in_name.empty();
    if (err = sa3::strength_curve_error(params, from_latent || !params.init_audio.empty()); !err.empty()) return false;
    if (from_latent && !params.init_audio.empty())
        err = "latent_in and init_path are two starting points; give one";
    else if (!from_latent && (!params.regenerate.empty() || !params.hold_depth.empty()))
        err = "regenerate and hold_depth need latent_in";
    else if (!params.regenerate.empty() && !params.hold_depth.empty())
        err = "regenerate and hold_depth cannot be combined";
    else if (!params.decode && forge.latent_name.empty())
        err = "decode: false needs latent_out, there would be no result";
    else if (!params.decode && !forge.audio_name.empty())
        err = "decode: false makes no audio, so there can be no audio_out";
    return err.empty();
}
std::unordered_map<std::string, Job> jobs;

struct ModelDownloadJob {
    std::string id, status, message, current_file;
    int done = 0, total = 0;
};
std::mutex model_download_mtx;
ModelDownloadJob model_download;

std::string json_escape(const std::string& s);
std::string json_err(const std::string& msg) { return "{\"error\":\"" + json_escape(msg) + "\"}"; }

constexpr int k_sample_rate = 44100;
constexpr int k_samples_per_latent_frame = 4096;
constexpr int k_text_tokens = 256;

bool duration_to_target_samples(double duration, int& target_n_samp) {
    const double samples_d = std::round(duration * (double)k_sample_rate);
    if (samples_d < 1.0 || samples_d > (double)std::numeric_limits<int>::max()) return false;
    target_n_samp = (int)samples_d;
    return true;
}

int frames_for_target_samples(int target_n_samp) {
    int frames = (int)std::max<int64_t>(1, ((int64_t)target_n_samp + k_samples_per_latent_frame - 1) / k_samples_per_latent_frame);
    if (frames & 1) frames++;  // SAME-S needs even latent frame counts; harmless for SAME-L.
    return frames;
}

// minimal JSON string escaping (quotes/backslashes/control) for error text we splice into bodies
std::string json_escape(const std::string& s) {
    std::string o; o.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if ((unsigned char)c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; }
        else o += c;
    }
    return o;
}

std::string json_num(double v) {
    if (!std::isfinite(v)) return "null";
    char b[64];
    snprintf(b, sizeof b, "%.9g", v);
    return b;
}

std::string json_opt_num(bool enabled, double v) {
    return enabled ? json_num(v) : "null";
}

std::string loudness_params_json(const sa3::LoudnessParams& p) {
    std::string body = "{";
    body += "\"latent_rescale\":" + json_num(p.latent_rescale);
    body += ",\"latent_shift\":" + json_num(p.latent_shift);
    body += ",\"latent_target_std\":" + json_opt_num(p.latent_target_std_enabled, p.latent_target_std);
    body += ",\"latent_adapt_min\":" + json_num(p.latent_adapt_min);
    body += ",\"latent_adapt_max\":" + json_num(p.latent_adapt_max);
    body += ",\"peak_normalize_db\":" + json_opt_num(p.peak_normalize_enabled, p.peak_normalize_db);
    body += ",\"limiter_ceiling_db\":" + json_opt_num(p.limiter_enabled, p.limiter_ceiling_db);
    body += ",\"limiter_knee\":" + json_num(p.limiter_knee);
    body += "}";
    return body;
}

std::string loudness_meta_json(const sa3::LoudnessMeta& meta) {
    const sa3::LoudnessParams& p = meta.params;
    std::string body = "{";
    body += "\"latent_rescale\":" + json_num(p.latent_rescale);
    body += ",\"latent_shift\":" + json_num(p.latent_shift);
    body += ",\"latent_target_std\":" + json_opt_num(p.latent_target_std_enabled, p.latent_target_std);
    body += ",\"latent_adapt_min\":" + json_num(p.latent_adapt_min);
    body += ",\"latent_adapt_max\":" + json_num(p.latent_adapt_max);
    body += ",\"latent_factor\":" + json_num(meta.latent_factor);
    body += ",\"latent_std\":" + json_opt_num(meta.latent_std_set, meta.latent_std);
    body += ",\"peak_normalize_db\":" + json_opt_num(p.peak_normalize_enabled, p.peak_normalize_db);
    body += ",\"peak_normalize_gain\":" + json_opt_num(meta.peak_normalize_gain_set, meta.peak_normalize_gain);
    body += ",\"limiter_ceiling_db\":" + json_opt_num(p.limiter_enabled, p.limiter_ceiling_db);
    body += ",\"limiter_knee\":" + json_num(p.limiter_knee);
    body += ",\"limiter_limited_fraction\":" + json_opt_num(meta.limiter_limited_fraction_set, meta.limiter_limited_fraction);
    body += ",\"decoded_peak\":" + json_num(meta.decoded_peak);
    body += ",\"final_peak\":" + json_num(meta.final_peak);
    body += "}";
    return body;
}

bool starts_with(const std::string& s, const std::string& prefix) {
    return s.size() >= prefix.size() && s.compare(0, prefix.size(), prefix) == 0;
}

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string lower_ascii(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

// Does this bind address reach only this machine? Anything else -- 0.0.0.0, ::, a LAN address --
// puts the write endpoint on the network. 127.0.0.0/8 is all loopback, not just 127.0.0.1.
bool is_loopback_host(const std::string& h) {
    if (h == "localhost" || h == "::1" || h == "[::1]") return true;
    if (starts_with(h, "127.")) {
        // reject 127.foo; require the remaining octets to be numeric
        for (char c : h.substr(4)) if (!std::isdigit((unsigned char)c) && c != '.') return false;
        return true;
    }
    return false;
}

// ---- init-audio pool -------------------------------------------------------------------
// /generate takes `init_path`, a path on the server's filesystem. That is right for a DAW
// plug-in or an extension, which can write a wav and name it. A browser cannot: it has no
// filesystem to write to and no way to learn what paths exist. These two endpoints are that
// bridge and nothing more -- list the pool, and put a file in it.

// Largest upload accepted. SA3_MAX_DURATION caps generation at 300 s, and 300 s of stereo
// 44.1 kHz f32 is ~106 MiB, so this is generous for any real init audio while still bounding
// what one request can make the server allocate on disk.
constexpr size_t k_max_upload_bytes = 256ull * 1024 * 1024;

// Reduce an upload's declared filename to something that can only ever land directly inside
// the pool, or return "" to reject it.
//
// This is the part of the endpoint that has to be right. A multipart filename is attacker
// controlled, and `fs::path(dir) / name` does NOT keep the file under `dir`: if `name` is
// absolute, operator/ discards `dir` entirely, so "C:/Windows/Temp/x.exe" writes there. Taking
// the basename first removes both that and any "..", after which the name is checked against
// an allowlist rather than scrubbed, so anything surprising is refused instead of rewritten.
std::string safe_upload_name(const std::string& raw) {
    if (raw.empty() || raw.size() > 200) return "";
    // Refuse, do not normalise. Taking the basename of "../../x.wav" would accept it as "x.wav"
    // and hand back 200, hiding the fact that a client just tried to escape the pool. Anything
    // that is not already a bare filename is a bug or an attack, and either deserves an error.
    if (raw != std::filesystem::path(raw).filename().string()) return "";
    if (raw == "." || raw == "..") return "";
    if (raw.front() == '.') return "";                        // no dotfiles
    if (!ends_with(lower_ascii(raw), ".wav")) return "";      // read_wav_planar reads wav
    for (unsigned char c : raw) {
        const bool ok = std::isalnum(c) || c == '.' || c == '-' || c == '_' || c == ' ' || c == '(' || c == ')';
        if (!ok) return "";
    }
    // Windows reserved device names are still reserved with an extension, and opening one
    // writes to the device rather than creating a file.
    const std::string stem = lower_ascii(std::filesystem::path(raw).stem().string());
    for (const char* dev : {"con","prn","aux","nul","com1","com2","com3","com4","com5","com6",
                            "com7","com8","com9","lpt1","lpt2","lpt3","lpt4","lpt5","lpt6",
                            "lpt7","lpt8","lpt9"}) {
        if (stem == dev) return "";
    }
    return raw;
}

struct InitAudioEntry { std::string name, path; uintmax_t bytes; };

std::vector<InitAudioEntry> scan_init_audio(const std::string& dir) {
    namespace fs = std::filesystem;
    std::vector<InitAudioEntry> out;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return out;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!e.is_regular_file(ec)) continue;
        const std::string fname = e.path().filename().string();
        if (!ends_with(lower_ascii(fname), ".wav")) continue;
        out.push_back({fname, fs::absolute(e.path(), ec).string(), e.file_size(ec)});
    }
    std::sort(out.begin(), out.end(), [](const InitAudioEntry& a, const InitAudioEntry& b) { return a.name < b.name; });
    return out;
}

std::string init_audio_json(const std::vector<InitAudioEntry>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); i++) {
        if (i) s += ",";
        s += "{\"name\":\"" + json_escape(v[i].name) + "\",\"path\":\"" + json_escape(v[i].path)
           + "\",\"bytes\":" + std::to_string((unsigned long long)v[i].bytes) + "}";
    }
    return s + "]";
}

std::vector<std::string> split_dash(const std::string& s) {
    std::vector<std::string> parts;
    size_t start = 0;
    while (start <= s.size()) {
        size_t sep = s.find('-', start);
        parts.push_back(s.substr(start, sep == std::string::npos ? std::string::npos : sep - start));
        if (sep == std::string::npos) break;
        start = sep + 1;
    }
    return parts;
}

std::string join_dash(const std::vector<std::string>& parts) {
    std::string out;
    for (size_t i = 0; i < parts.size(); i++) {
        if (i) out += "-";
        out += parts[i];
    }
    return out;
}

std::string strip_lora_suffix_tokens(const std::string& raw) {
    std::vector<std::string> parts = split_dash(raw);
    while (!parts.empty() && sa3::lora_name_suffix_token(parts.back())) parts.pop_back();
    return join_dash(parts);
}

std::string infer_lora_name_from_filename(const std::filesystem::path& path) {
    const std::string stem = path.stem().string();
    if (starts_with(stem, "lora-")) return strip_lora_suffix_tokens(stem.substr(5));
    if (ends_with(lower_ascii(stem), "-lora")) return strip_lora_suffix_tokens(stem);
    return "";
}

std::string resolve_lora_path(const std::string& adapters_dir, const std::string& name_or_path) {
    namespace fs = std::filesystem;
    if (fs::exists(name_or_path) && lower_ascii(fs::path(name_or_path).extension().string()) == ".gguf") return name_or_path;

    const fs::path direct = fs::path(adapters_dir) / name_or_path;
    if (fs::exists(direct) && lower_ascii(direct.extension().string()) == ".gguf") return direct.string();

    const fs::path direct_gguf = fs::path(adapters_dir) / (name_or_path + ".gguf");
    if (fs::exists(direct_gguf)) return direct_gguf.string();

    std::string p = sa3::resolve_lora_file(adapters_dir, name_or_path);
    if (!p.empty()) return p;
    return sa3::resolve_one(adapters_dir, name_or_path + "-", ".gguf");
}

struct LoraEntry {
    std::string name;
    std::string path;
    std::string target;
    std::string base_model;
};

LoraEntry inspect_lora(const std::string& name, const std::string& path) {
    LoraEntry entry{name, path, "dit", ""};
    gguf_init_params params{};
    params.no_alloc = true;
    gguf_context* metadata = gguf_init_from_file(path.c_str(), params);
    if (!metadata) return entry;
    const int target = gguf_find_key(metadata, "lora.target");
    if (target >= 0) entry.target = gguf_get_val_str(metadata, target);
    const int base = gguf_find_key(metadata, "lora.base_model");
    if (base >= 0) entry.base_model = gguf_get_val_str(metadata, base);
    gguf_free(metadata);
    // Studio-trained adapters also carry a tiny registry sidecar. It records the
    // exact model variant for older checkpoints that lack lora.base_model.
    const std::filesystem::path registry = path + ".json";
    std::ifstream f(registry, std::ios::binary);
    if (f) {
        std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        yyjson_doc* doc = yyjson_read(data.c_str(), data.size(), 0);
        if (doc) {
            yyjson_val* root = yyjson_doc_get_root(doc);
            if (root && yyjson_is_obj(root)) {
                yyjson_val* rn = yyjson_obj_get(root, "name");
                yyjson_val* rm = yyjson_obj_get(root, "model");
                if (rn && yyjson_is_str(rn)) entry.name = yyjson_get_str(rn);
                if (rm && yyjson_is_str(rm)) entry.base_model = yyjson_get_str(rm);
            }
            yyjson_doc_free(doc);
        }
    }
    return entry;
}

struct SourceLoraEntry {
    std::string name;
    std::string safetensors_path;
    std::string ckpt_path;
    std::string config_path;
};

// Older GGUF adapters do not declare a model variant. Compare their factor shapes
// with the selected DiT's weights before offering them in the creative LoRA menu.
bool dit_lora_matches_model(const std::string& path, const std::string& variant,
                            const gguf_context* base) {
    if (!base) return false;
    gguf_init_params params{};
    params.no_alloc = true;
    gguf_context* adapter = gguf_init_from_file(path.c_str(), params);
    if (!adapter) return false;
    const int model_key = gguf_find_key(adapter, "lora.base_model");
    if (model_key >= 0) {
        const std::string declared = lower_ascii(gguf_get_val_str(adapter, model_key));
        if (declared != variant && declared != "stable-audio-3-" + variant) {
            gguf_free(adapter); return false;
        }
    }
    int matched = 0;
    bool compatible = true;
    for (int64_t i = 0; i < gguf_get_n_tensors(adapter); ++i) {
        const std::string tensor = gguf_get_tensor_name(adapter, i);
        std::string suffix;
        for (const char* candidate : {".lora_A", ".lora_B", ".U", ".V"})
            if (ends_with(tensor, candidate)) { suffix = candidate; break; }
        if (suffix.empty()) continue;
        const std::string weight = tensor.substr(0, tensor.size() - suffix.size()) + ".weight";
        const int64_t bi = gguf_find_tensor(base, weight.c_str());
        if (bi < 0) continue;
        const int64_t* dims = gguf_get_tensor_ne(adapter, i);
        const int64_t* expected = gguf_get_tensor_ne(base, bi);
        ++matched;
        if ((suffix == ".lora_A" && dims[0] != expected[0]) ||
            (suffix == ".lora_B" && dims[1] != expected[1]) ||
            (suffix == ".U" && dims[1] != expected[1]) ||
            (suffix == ".V" && dims[1] != expected[0])) {
            compatible = false;
            break;
        }
    }
    gguf_free(adapter);
    return compatible && matched > 0;
}

std::vector<LoraEntry> scan_loras(const std::string& adapters_dir,
                                  const std::string& variant, const std::string& base_dit_path) {
    namespace fs = std::filesystem;
    std::vector<LoraEntry> out;
    std::set<std::string> seen;
    std::error_code ec;
    if (!fs::is_directory(adapters_dir, ec)) return out;
    gguf_init_params params{};
    params.no_alloc = true;
    gguf_context* base = base_dit_path.empty() ? nullptr : gguf_init_from_file(base_dit_path.c_str(), params);

    for (const auto& e : fs::directory_iterator(adapters_dir, ec)) {
        if (ec) break;
        if (!e.is_regular_file(ec)) continue;
        if (lower_ascii(e.path().extension().string()) != ".gguf") continue;
        std::string name = infer_lora_name_from_filename(e.path());
        if (name.empty() && !fs::exists(e.path().string() + ".json", ec)) continue;
        LoraEntry lora = inspect_lora(name, e.path().string());
        if (lora.name.empty()) continue;
        const std::string key = lower_ascii(lora.name);
        if (lora.target == "dit" &&
            ((!lora.base_model.empty() && lower_ascii(lora.base_model) != variant &&
              lower_ascii(lora.base_model) != "stable-audio-3-" + variant) ||
             !dit_lora_matches_model(lora.path, variant, base))) continue;
        if (!seen.insert(key).second) continue;
        out.push_back(std::move(lora));
    }
    if (base) gguf_free(base);
    std::sort(out.begin(), out.end(), [](const LoraEntry& a, const LoraEntry& b) {
        return lower_ascii(a.name) < lower_ascii(b.name);
    });
    return out;
}

std::vector<SourceLoraEntry> scan_source_loras(const std::string& source_dir) {
    namespace fs = std::filesystem;
    std::map<std::string, SourceLoraEntry> by_name;
    std::error_code ec;
    if (!fs::is_directory(source_dir, ec)) return {};

    for (const auto& e : fs::directory_iterator(source_dir, ec)) {
        if (ec) break;
        if (!e.is_regular_file(ec)) continue;
        const std::string ext = lower_ascii(e.path().extension().string());
        if (ext != ".ckpt" && ext != ".safetensors" && ext != ".json") continue;

        const std::string stem = e.path().stem().string();
        auto& entry = by_name[stem];
        entry.name = stem;
        if (ext == ".ckpt") entry.ckpt_path = e.path().string();
        else if (ext == ".safetensors") entry.safetensors_path = e.path().string();
        else if (ext == ".json") entry.config_path = e.path().string();
    }

    std::vector<SourceLoraEntry> out;
    for (auto& kv : by_name) {
        if (kv.second.ckpt_path.empty() && kv.second.safetensors_path.empty()) continue;
        out.push_back(std::move(kv.second));
    }
    std::sort(out.begin(), out.end(), [](const SourceLoraEntry& a, const SourceLoraEntry& b) {
        return lower_ascii(a.name) < lower_ascii(b.name);
    });
    return out;
}

std::string json_string_array(const std::vector<std::string>& values) {
    std::string body = "[";
    for (size_t i = 0; i < values.size(); i++) {
        if (i) body += ",";
        body += "\"" + json_escape(values[i]) + "\"";
    }
    body += "]";
    return body;
}

std::string loras_json(const std::vector<LoraEntry>& loras) {
    std::string body = "[";
    for (size_t i = 0; i < loras.size(); i++) {
        if (i) body += ",";
        body += "{\"index\":" + std::to_string(i)
             + ",\"name\":\"" + json_escape(loras[i].name)
             + "\",\"path\":\"" + json_escape(loras[i].path)
             + "\",\"target\":\"" + json_escape(loras[i].target)
             + "\",\"base_model\":\"" + json_escape(loras[i].base_model) + "\"}";
    }
    body += "]";
    return body;
}

std::string source_loras_json(const std::vector<SourceLoraEntry>& loras) {
    std::string body = "[";
    for (size_t i = 0; i < loras.size(); i++) {
        if (i) body += ",";
        body += "{\"name\":\"" + json_escape(loras[i].name)
             + "\",\"runnable\":false"
             + ",\"safetensors_path\":\"" + json_escape(loras[i].safetensors_path)
             + "\",\"ckpt_path\":\"" + json_escape(loras[i].ckpt_path)
             + "\",\"config_path\":\"" + json_escape(loras[i].config_path) + "\"}";
    }
    body += "]";
    return body;
}

bool read_text_file(const std::filesystem::path& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

using sa3::DiceMap;
using sa3::add_unique_prompt;
using sa3::load_dice_file;

std::vector<std::string> prompt_pool_names(const std::string& prompts_dir) {
    namespace fs = std::filesystem;
    std::vector<std::string> out;
    std::error_code ec;
    if (!fs::is_directory(prompts_dir, ec)) return out;
    for (const auto& e : fs::directory_iterator(prompts_dir, ec)) {
        if (ec) break;
        if (!e.is_regular_file(ec)) continue;
        if (lower_ascii(e.path().extension().string()) != ".json") continue;
        std::string name = lower_ascii(e.path().stem().string());
        if (name == "defaults") continue;
        out.push_back(name);
    }
    std::sort(out.begin(), out.end());
    return out;
}

// "cond_sample": {sampler, prompts and/or pool, bucket, seed, tokens, sources, temperature}. `seed` is the default seed.
bool parse_cond_sample(yyjson_val* root, uint64_t seed, std::optional<sa3::CondSample>& sample, std::string& err) {
    yyjson_val* v = yyjson_obj_get(root, "cond_sample");
    if (!v || yyjson_is_null(v)) return true;
    auto fail = [&err](const std::string& why) { err = "cond_sample: " + why; return false; };
    if (!yyjson_is_obj(v)) return fail("must be an object");
    sa3::CondSample s;
    auto get = [v](const char* key) { yyjson_val* x = yyjson_obj_get(v, key); return yyjson_is_null(x) ? nullptr : x; };
    // A string, or an array of them.
    auto strings = [&](const char* key, std::vector<std::string>& out) {
        yyjson_val* x = get(key);
        if (yyjson_is_str(x)) out.push_back(yyjson_get_str(x));
        else if (x && !yyjson_is_arr(x)) return false;
        size_t i, n; yyjson_val* it;
        yyjson_arr_foreach(x, i, n, it) {
            if (!yyjson_is_str(it)) return false;
            out.push_back(yyjson_get_str(it));
        }
        return true;
    };
    auto integer = [&](const char* key, int& out) {
        yyjson_val* x = get(key);
        if (!x) return true;
        if (!yyjson_is_uint(x) || yyjson_get_uint(x) < 1 || yyjson_get_uint(x) > 65536) return false;
        out = (int)yyjson_get_uint(x);
        return true;
    };

    if (yyjson_val* x = get("sampler")) {
        if (!yyjson_is_str(x)) return fail("sampler must be cross or bag");
        s.sampler = yyjson_get_str(x);
    }
    std::vector<std::string> pools, buckets;
    if (!strings("prompts", s.prompts)) return fail("prompts must be an array of strings");
    if (!strings("pool", pools)) return fail("pool must be a name from GET /prompts, or an array of them");
    if (!strings("bucket", buckets)) return fail("bucket must be a name or an array of names");
    std::set<std::string> seen;
    for (const auto& p : s.prompts) seen.insert(sa3::prompt_key(p));
    for (const std::string& pool : pools) {
        const std::string name = lower_ascii(pool);
        const std::vector<std::string> known = prompt_pool_names(g_prompts_dir);
        DiceMap dice;
        if ((name != "defaults" && !std::count(known.begin(), known.end(), name)) ||
            !load_dice_file(std::filesystem::path(g_prompts_dir) / (name + ".json"), dice))
            return fail("no prompt pool named " + pool);
        for (const auto& kv : dice)
            if (buckets.empty() || std::count(buckets.begin(), buckets.end(), kv.first))
                for (const auto& p : kv.second) add_unique_prompt(s.prompts, seen, p);
    }
    if (!integer("tokens", s.tokens)) return fail("tokens must be a whole number from 1");
    if (!integer("sources", s.sources)) return fail("sources must be a whole number from 1");
    if (yyjson_val* x = get("temperature")) {
        if (!yyjson_is_num(x)) return fail("temperature must be a number");
        s.temperature = (float)yyjson_get_num(x);
    }
    s.seed = seed;
    if (yyjson_val* x = get("seed")) {
        if (!yyjson_is_int(x)) return fail("seed must be an integer");
        s.seed = yyjson_is_uint(x) ? yyjson_get_uint(x) : sa3::pick_seed(yyjson_get_sint(x));
    }
    if (const std::string e = sa3::cond_sample_error(s, k_text_tokens); !e.empty()) return fail(e);
    for (const auto& p : s.prompts)
        if (p.find_first_not_of(" \t\r\n") == std::string::npos) return fail("the prompt pool has an empty prompt");
    sample = std::move(s);
    return true;
}

std::vector<std::string> selected_lora_prompt_names(const httplib::Request& req) {
    std::vector<std::string> out;
    std::set<std::string> seen;
    const size_t count = req.get_param_value_count("lora");
    for (size_t i = 0; i < count; i++) {
        std::string value = req.get_param_value("lora", i);
        size_t start = 0;
        while (start <= value.size()) {
            size_t sep = value.find(',', start);
            std::string name = lower_ascii(value.substr(start, sep == std::string::npos ? std::string::npos : sep - start));
            name.erase(std::remove_if(name.begin(), name.end(), [](unsigned char c) { return std::isspace(c); }), name.end());
            if (!name.empty() && seen.insert(name).second) out.push_back(name);
            if (sep == std::string::npos) break;
            start = sep + 1;
        }
    }
    return out;
}

std::string dice_json(const DiceMap& dice) {
    std::string body = "{";
    bool first_bucket = true;
    for (const auto& kv : dice) {
        if (!first_bucket) body += ",";
        first_bucket = false;
        body += "\"" + json_escape(kv.first) + "\":" + json_string_array(kv.second);
    }
    body += "}";
    return body;
}

std::string b64_encode(const std::string& in) {
    static const char* T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out; out.reserve(((in.size() + 2) / 3) * 4);
    size_t i = 0;
    for (; i + 3 <= in.size(); i += 3) {
        unsigned n = (unsigned char)in[i] << 16 | (unsigned char)in[i+1] << 8 | (unsigned char)in[i+2];
        out += T[(n>>18)&63]; out += T[(n>>12)&63]; out += T[(n>>6)&63]; out += T[n&63];
    }
    if (i < in.size()) {
        unsigned n = (unsigned char)in[i] << 16;
        if (i + 1 < in.size()) n |= (unsigned char)in[i+1] << 8;
        out += T[(n>>18)&63]; out += T[(n>>12)&63];
        out += (i + 1 < in.size()) ? T[(n>>6)&63] : '=';
        out += '=';
    }
    return out;
}

std::string new_session_id() {
    static const char* H = "0123456789abcdef";
    std::random_device rd;
    uint64_t r = ((uint64_t)rd() << 32) ^ (uint64_t)rd();
    std::string s(12, '0');
    for (int i = 0; i < 12; i++) { s[i] = H[r & 0xF]; r >>= 4; }
    return s;
}

bool valid_model_variant(const std::string& variant) {
    return variant == "medium" || variant == "small-music" || variant == "small-sfx";
}

// Import a browser-selected adapter and its optional prompt pool as one operation. Stream
// weights to a private staging directory; validate everything before publishing any file.
void import_lora(const httplib::Request& req, httplib::Response& res,
                 const httplib::ContentReader& reader, const std::string& adir, const std::string& pdir) {
    namespace fs = std::filesystem;
    const auto fail = [&](int status, const std::string& error) {
        res.status = status; res.set_content(json_err(error), "application/json");
    };
    const std::string name = req.get_param_value("name");
    if (name.empty() || name.size() > 64 || name[0] < 'a' || name[0] > 'z' || name == "defaults" ||
        name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_-") != std::string::npos) {
        fail(400, "name must start with a lowercase letter and contain only a-z, 0-9, _ or - (not defaults)"); return;
    }
    // Device names remain reserved even with an extension on Windows.
    if (name == "con" || name == "prn" || name == "aux" || name == "nul" ||
        (name.size() == 4 && (starts_with(name, "com") || starts_with(name, "lpt")) &&
         name[3] >= '1' && name[3] <= '9')) {
        fail(400, "reserved adapter name"); return;
    }
    constexpr size_t max_prompts = 1024 * 1024;
    if (req.has_header("Content-Length") &&
        std::strtoull(req.get_header_value("Content-Length").c_str(), nullptr, 10) > k_max_upload_bytes + max_prompts + 65536) {
        fail(413, "import exceeds upload limit"); return;
    }
    if (!req.is_multipart_form_data()) { fail(400, "multipart form data required"); return; }
    std::error_code ec;
    fs::create_directories(adir, ec);
    if (ec) { fail(500, "cannot create adapters directory"); return; }
    const fs::path stage = fs::path(adir) / (".import-" + new_session_id());
    if (!fs::create_directory(stage, ec)) { fail(500, "cannot create import staging directory"); return; }
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ignored; fs::remove_all(path, ignored); }
    } cleanup{stage};
    const fs::path weights = stage / "adapter.gguf", captions = stage / "prompts.json";
    std::ofstream output;
    std::string part, error;
    std::set<std::string> parts;
    size_t bytes = 0;
    int error_status = 400;
    const bool complete = reader([&](const httplib::FormData& file) {
        if (output.is_open()) { output.close(); if (!output) { error = "cannot write import"; error_status = 500; return false; } }
        part = file.name; bytes = 0;
        if ((part != "file" && part != "prompts") || !parts.insert(part).second) {
            error = "expected one file and optionally one prompts part"; return false;
        }
        if (!ends_with(lower_ascii(file.filename), part == "file" ? ".gguf" : ".json")) {
            error = part == "file" ? "adapter must be a .gguf file" : "dice captions must be a .json file"; return false;
        }
        // The supplied filenames never become filesystem paths.
        output.open(part == "file" ? weights : captions, std::ios::binary);
        if (!output) { error = "cannot write import"; error_status = 500; return false; }
        return true;
    }, [&](const char* data, size_t length) {
        const size_t limit = part == "file" ? k_max_upload_bytes : max_prompts;
        if (length > limit - bytes) { error = "import exceeds upload limit"; error_status = 413; return false; }
        output.write(data, length); bytes += length;
        if (!output) { error = "cannot write import"; error_status = 500; return false; }
        return true;
    });
    if (output.is_open()) { output.close(); if (!output && error.empty()) { error = "cannot write import"; error_status = 500; } }
    if (!error.empty()) { fail(error_status, error); return; }
    if (!complete || !parts.count("file")) { fail(400, "incomplete adapter upload"); return; }

    gguf_init_params params{}; params.no_alloc = true;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> metadata(gguf_init_from_file(weights.string().c_str(), params), gguf_free);
    if (!metadata) { fail(400, "invalid GGUF adapter"); return; }
    const auto string_value = [&](const char* key) -> std::string {
        const int64_t index = gguf_find_key(metadata.get(), key);
        if (index < 0) return "";
        if (gguf_get_kv_type(metadata.get(), index) != GGUF_TYPE_STRING) { error = "invalid adapter metadata"; return ""; }
        return gguf_get_val_str(metadata.get(), index);
    };
    const std::string architecture = string_value("general.architecture");
    std::string target = string_value("lora.target");
    const std::string model = string_value("lora.base_model");
    string_value("lora.adapter_type");
    const int64_t rank = gguf_find_key(metadata.get(), "lora.rank"), alpha = gguf_find_key(metadata.get(), "lora.alpha");
    if (target.empty()) target = "dit";
    if (!error.empty() || architecture != "sa3-lora" ||
        (target != "dit" && target != "encoder" && target != "decoder") ||
        rank < 0 || alpha < 0 || gguf_get_kv_type(metadata.get(), rank) != GGUF_TYPE_UINT32 ||
        gguf_get_kv_type(metadata.get(), alpha) != GGUF_TYPE_FLOAT32 || gguf_get_n_tensors(metadata.get()) == 0) {
        fail(400, "GGUF must contain an sa3-lora adapter with valid target, rank and alpha metadata"); return;
    }
    if (!gguf_get_val_u32(metadata.get(), rank) || !std::isfinite(gguf_get_val_f32(metadata.get(), alpha))) {
        fail(400, "adapter rank must be positive and alpha must be finite"); return;
    }
    const uintmax_t size = fs::file_size(weights, ec);
    const size_t offset = gguf_get_data_offset(metadata.get());
    for (int64_t i = 0; i < gguf_get_n_tensors(metadata.get()); ++i) {
        const size_t start = gguf_get_tensor_offset(metadata.get(), i), length = gguf_get_tensor_size(metadata.get(), i);
        if (offset > size || start > size - offset || length > size - offset - start) {
            fail(400, "truncated GGUF tensor data"); return;
        }
    }
    metadata.reset();

    size_t prompt_count = 0;
    if (parts.count("prompts")) {
        std::string text;
        read_text_file(captions, text);
        std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc(yyjson_read(text.data(), text.size(), 0), yyjson_doc_free);
        yyjson_val* dice_obj = doc ? yyjson_obj_get(yyjson_doc_get_root(doc.get()), "dice") : nullptr;
        bool valid = dice_obj && yyjson_is_obj(dice_obj);
        if (valid) {
            yyjson_obj_iter iter; yyjson_obj_iter_init(dice_obj, &iter);
            while (yyjson_val* key = yyjson_obj_iter_next(&iter)) {
                yyjson_val* values = yyjson_obj_iter_get_val(key);
                if (!yyjson_is_arr(values)) { valid = false; break; }
                yyjson_arr_iter array; yyjson_arr_iter_init(values, &array);
                while (yyjson_val* value = yyjson_arr_iter_next(&array))
                    if (!yyjson_is_str(value)) { valid = false; break; }
                if (!valid) break;
            }
        }
        if (!valid) { fail(400, "dice JSON must contain a dice object of string arrays"); return; }
        DiceMap dice;
        if (!load_dice_file(captions, dice)) { fail(400, "dice JSON must contain a dice object of prompt arrays"); return; }
        for (const auto& bucket : dice) prompt_count += bucket.second.size();
        if (!prompt_count) { fail(400, "dice JSON must contain at least one nonempty prompt"); return; }
    }
    // Serialize publication and refuse collisions, including adapters from other model families.
    static std::mutex import_mutex;
    std::lock_guard<std::mutex> lock(import_mutex);
    const fs::path dest = fs::path(adir) / ("lora-" + name + ".gguf"), registry = dest.string() + ".json";
    const fs::path pool = fs::path(pdir) / (name + ".json");
    if (fs::exists(dest, ec) || fs::exists(registry, ec) || fs::exists(pool, ec) || !resolve_lora_path(adir, name).empty()) {
        fail(409, "adapter name or dice-caption pool already exists; choose another name"); return;
    }
    for (const auto& file : fs::directory_iterator(adir)) {
        if (file.path().extension() == ".gguf" &&
            lower_ascii(inspect_lora(infer_lora_name_from_filename(file.path()), file.path().string()).name) == name) {
            fail(409, "adapter name already exists; choose another name"); return;
        }
    }
    // Preserve the chosen name even when suffix inference would strip e.g. v2 or f32.
    { std::ofstream sidecar(stage / "registry.json"); sidecar << "{\"name\":\"" << name << "\"}";
      sidecar.close(); if (!sidecar) { fail(500, "cannot write adapter registry"); return; } }
    bool pool_written = false, registry_written = false;
    if (parts.count("prompts")) {
        fs::create_directories(pdir, ec);
        if (!ec) pool_written = fs::copy_file(captions, pool, fs::copy_options::none, ec);
    }
    if (!ec) { fs::rename(stage / "registry.json", registry, ec); registry_written = !ec; }
    if (!ec) fs::rename(weights, dest, ec); // Publish weights last, so discovery sees the complete import.
    if (ec) {
        std::error_code ignored;
        if (registry_written) fs::remove(registry, ignored);
        if (pool_written) fs::remove(pool, ignored);
        fail(500, "cannot install adapter and dice captions"); return;
    }
    res.set_content("{\"success\":true,\"name\":\"" + name + "\",\"target\":\"" + target +
                    "\",\"base_model\":\"" + json_escape(model) + "\",\"prompt_count\":" + std::to_string(prompt_count) + "}", "application/json");
}
bool valid_model_encoding(const std::string& encoding) {
    return encoding == "f16" || encoding == "f32" || encoding == "q4_k_m" ||
           encoding == "q5_k_m" || encoding == "q8_0";
}

struct ModelArtifact { std::string repo, filename; };
std::vector<ModelArtifact> model_download_plan(const std::string& variant, const std::string& encoding) {
    std::string tier = encoding;
    std::transform(tier.begin(), tier.end(), tier.begin(), [](unsigned char c) { return (char)std::toupper(c); });
    const std::string model = "stable-audio-3-" + variant;
    const std::string repo = "thepatch/" + model + "-GGUF";
    const std::string shared = "thepatch/t5gemma-b-b-ul2-GGUF";
    const std::string size = variant == "medium" ? "1.5B" : "0.5B";
    const std::string same = variant == "medium" ? "same-l" : "same-s";
    return {
        {repo, model + "-dit-" + size + "-v1.0-" + tier + ".gguf"},
        {repo, model + "-" + same + "-v1.0-F32.gguf"},
        {repo, model + "-conditioner-v1.0-F32.gguf"},
        {shared, "t5gemma-b-b-ul2-encoder-0.3B-v1.0-F16.gguf"},
        {shared, "t5gemma-b-b-ul2-v1.0-vocab.gguf"},
    };
}

// Pass fixed catalog URLs and a configured destination to curl without a shell.
// This lets the packaged Windows runtime download weights without Python.
int run_model_curl(const std::string& url, const std::filesystem::path& part) {
#ifdef _WIN32
    const std::wstring wurl(url.begin(), url.end());  // the fixed catalog URL is ASCII
    std::wstring cmd = L"curl.exe -fL --silent --show-error --retry 3 --continue-at - --output \"" +
                       part.wstring() + L"\" \"" + wurl + L"\"";
    STARTUPINFOW startup{}; startup.cb = sizeof(startup);
    PROCESS_INFORMATION process{};
    if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW,
                        nullptr, nullptr, &startup, &process)) return -1;
    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD code = 1; GetExitCodeProcess(process.hProcess, &code);
    CloseHandle(process.hThread); CloseHandle(process.hProcess);
    return (int)code;
#else
    const std::string output = part.string();
    pid_t child = fork();
    if (child == 0) {
        execlp("curl", "curl", "-fL", "--silent", "--show-error", "--retry", "3",
               "--continue-at", "-", "--output", output.c_str(), url.c_str(), (char*)nullptr);
        _exit(127);
    }
    if (child < 0) return -1;
    int status = 0;
    if (waitpid(child, &status, 0) < 0) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
#endif
}

void download_model_set(std::string id, std::string variant, std::string encoding) {
    const auto plan = model_download_plan(variant, encoding);
    const std::filesystem::path models = std::filesystem::absolute(g_models_dir);
    std::error_code ec;
    std::filesystem::create_directories(models, ec);
    if (ec) {
        std::lock_guard<std::mutex> lk(model_download_mtx);
        model_download.status = "failed"; model_download.message = "Cannot create models folder: " + ec.message();
        return;
    }
    for (const auto& artifact : plan) {
        const auto target = models / artifact.filename;
        {
            std::lock_guard<std::mutex> lk(model_download_mtx);
            if (model_download.id != id) return;
            model_download.current_file = artifact.filename;
            model_download.message = "Downloading " + artifact.filename;
        }
        const bool target_ready = std::filesystem::is_regular_file(target, ec) &&
                                  std::filesystem::file_size(target, ec) > 0 && !ec;
        if (!target_ready) {
            const auto part = models / (artifact.filename + ".part");
            const std::string url = "https://huggingface.co/" + artifact.repo + "/resolve/main/" + artifact.filename;
            const int code = run_model_curl(url, part);
            const bool part_ready = std::filesystem::is_regular_file(part, ec) &&
                                    std::filesystem::file_size(part, ec) > 0 && !ec;
            if (code != 0 || !part_ready) {
                std::lock_guard<std::mutex> lk(model_download_mtx);
                model_download.status = "failed";
                model_download.message = "Download failed for " + artifact.filename + " (curl exit " + std::to_string(code) + ")";
                return;
            }
            if (std::filesystem::exists(target, ec)) std::filesystem::remove(target, ec);
            if (ec) {
                std::lock_guard<std::mutex> lk(model_download_mtx);
                model_download.status = "failed"; model_download.message = "Cannot replace " + artifact.filename + ": " + ec.message();
                return;
            }
            std::filesystem::rename(part, target, ec);
            if (ec) {
                std::lock_guard<std::mutex> lk(model_download_mtx);
                model_download.status = "failed"; model_download.message = "Cannot store " + artifact.filename + ": " + ec.message();
                return;
            }
        }
        std::lock_guard<std::mutex> lk(model_download_mtx);
        model_download.done++;
    }
    std::lock_guard<std::mutex> lk(model_download_mtx);
    model_download.status = "completed";
    model_download.message = variant + " / " + encoding + " is ready to use";
    model_download.current_file.clear();
}

void download_decoder_lora(std::string id) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::absolute(g_adapters_dir);
    const fs::path gguf = dir / "lora-squeakfix-v3-f32.gguf";
    const fs::path source = dir / "squeakfix_v3.safetensors";
    const fs::path part = dir / "squeakfix_v3.safetensors.part";
    std::error_code ec;
    auto update = [&](const std::string& status, const std::string& message, int done, const std::string& file) {
        std::lock_guard<std::mutex> lk(model_download_mtx);
        if (model_download.id != id) return;
        model_download.status = status; model_download.message = message;
        model_download.done = done; model_download.current_file = file;
    };
    fs::create_directories(dir, ec);
    if (ec) { update("failed", "Cannot create adapters folder: " + ec.message(), 0, ""); return; }
    if (fs::is_regular_file(gguf, ec) && fs::file_size(gguf, ec) > 0 && !ec) {
        update("completed", "SAME-L decoder correction is ready to use", 2, ""); return;
    }
    if (!fs::is_regular_file(source, ec) || fs::file_size(source, ec) == 0 || ec) {
        update("running", "Downloading SAME-L decoder correction", 0, source.filename().string());
        const int code = run_model_curl("https://huggingface.co/thepatch/same-l-decoder-lora/resolve/main/squeakfix_v3.safetensors", part);
        if (code != 0 || !fs::is_regular_file(part, ec) || fs::file_size(part, ec) == 0 || ec) {
            update("failed", "Decoder correction download failed (curl exit " + std::to_string(code) + ")", 0, ""); return;
        }
        if (fs::exists(source, ec)) fs::remove(source, ec);
        if (ec) { update("failed", "Cannot replace decoder source: " + ec.message(), 0, ""); return; }
        fs::rename(part, source, ec);
        if (ec) { update("failed", "Cannot store decoder source: " + ec.message(), 0, ""); return; }
    }
    update("running", "Converting decoder correction to GGUF", 1, gguf.filename().string());
    const fs::path output_part = dir / "lora-squeakfix-v3-f32.gguf.part";
    std::string error;
    if (!sa3::convert_lora_safetensors(source.string(), "", output_part.string(), error)) {
        update("failed", "Decoder correction conversion failed: " + error, 1, ""); return;
    }
    if (fs::exists(gguf, ec)) fs::remove(gguf, ec);
    if (ec) { update("failed", "Cannot replace decoder correction: " + ec.message(), 1, ""); return; }
    fs::rename(output_part, gguf, ec);
    if (ec) { update("failed", "Cannot store decoder correction: " + ec.message(), 1, ""); return; }
    update("completed", "SAME-L decoder correction is ready to use", 2, "");
}

// Drop finished jobs so the registry does not keep large base64 WAV payloads indefinitely
// (call under jobs_mtx). The preferred client path is /poll_status/<id>?consume=1, which
// removes completed jobs immediately after the successful audio fetch.
void jobs_prune() {
    constexpr double kFinishedJobTtlS = 600.0;  // 10 min, matches docs/SERVER.md
    const double now = sa3::wall_time_s();
    for (auto it = jobs.begin(); it != jobs.end(); ) {
        const bool done = it->second.status == "completed" || it->second.status == "failed";
        const double since = now - (it->second.finished > 0.0 ? it->second.finished : it->second.created);
        if (done && since > kFinishedJobTtlS) it = jobs.erase(it);
        else ++it;
    }
}

// (re)load the pipeline under the caller's g_mtx. Returns false + message on failure.
bool ensure_loaded(std::string& err) {
    if (g_pipe && g_pipe->loaded()) { g_loaded = true; return true; }
    const double started = sa3::wall_time_s();
    {
        std::lock_guard<std::mutex> lk(g_lifecycle_mtx);
        g_lifecycle.loading = true;
        g_lifecycle.error.clear();
        g_loaded = false;
    }
    bool success = false;
    try {
        sa3::ModelPaths mp;
        if (sa3::ModelPaths::resolve(g_models_dir, g_variant, g_encoding, g_t5_encoding, g_ae_encoding, mp, err, g_dit_override)) {
            g_pipe = std::make_unique<sa3::Pipeline>();
            g_pipe->load(mp, g_cpu_threads);
            success = true;
        }
    } catch (const std::exception& e) { err = e.what(); }
    if (!success) g_pipe.reset();
    {
        std::lock_guard<std::mutex> lk(g_lifecycle_mtx);
        g_loaded = success;
        g_lifecycle.loading = false;
        g_lifecycle.error = success ? "" : err;
        g_lifecycle.last_load_seconds = sa3::wall_time_s() - started;
    }
    return success;
}

// Called with g_mtx and lifecycle admission reserved, so health remains quick
// while the destructor frees backends and weights.
void unload_pipeline() {
    { std::lock_guard<std::mutex> lk(g_lifecycle_mtx); g_loaded = false; }
    g_pipe.reset();
    std::lock_guard<std::mutex> lk(g_lifecycle_mtx);
    g_lifecycle.error.clear();
}

void lifecycle_busy(httplib::Response& res) {
    res.status = 409;
    res.set_content("{\"success\":false,\"error\":\"generation or model lifecycle operation in progress - retry when idle\"}", "application/json");
}

void handle_load(httplib::Response& res, bool reload) {
    if (!reload) {
        std::lock_guard<std::mutex> lk(g_lifecycle_mtx);
        if (g_loaded && !g_lifecycle.loading && !g_lifecycle.changing) {
            res.set_content("{\"success\":true,\"status\":\"already_loaded\",\"loaded\":true,\"load_seconds\":0,\"sample_rate\":44100}", "application/json");
            return;
        }
    }
    LifecycleOperation operation;
    if (!operation.entered) { lifecycle_busy(res); return; }
    std::lock_guard<std::mutex> lk(g_mtx);
    if (reload) unload_pipeline();
    std::string error;
    if (!ensure_loaded(error)) {
        res.status = 503;
        res.set_content("{\"success\":false,\"loaded\":false,\"error\":\"" + json_escape(error) + "\"}", "application/json");
        return;
    }
    double seconds;
    { std::lock_guard<std::mutex> state_lk(g_lifecycle_mtx); seconds = g_lifecycle.last_load_seconds; }
    res.set_content("{\"success\":true,\"status\":\"loaded\",\"loaded\":true,\"load_seconds\":" + json_num(seconds) + ",\"sample_rate\":44100}", "application/json");
}

int env_int(const char* name, int fallback) {
    const char* e = getenv(name);
    return e && *e ? atoi(e) : fallback;
}

double env_double(const char* name, double fallback) {
    const char* e = getenv(name);
    return e && *e ? atof(e) : fallback;
}

bool valid_loop_bars(int bars) {
    return bars == 4 || bars == 8 || bars == 16 || bars == 32;
}

float extract_bpm_from_prompt(const std::string& prompt) {
    const std::string lower = lower_ascii(prompt);
    size_t pos = lower.find("bpm");
    while (pos != std::string::npos) {
        size_t end = pos;
        while (end > 0 && std::isspace((unsigned char)lower[end - 1])) end--;
        size_t start = end;
        while (start > 0) {
            const char c = lower[start - 1];
            if ((c >= '0' && c <= '9') || c == '.') start--;
            else break;
        }
        if (start < end) {
            float bpm = 0.0f;
            if (sa3::parse_float_text(prompt.substr(start, end - start).c_str(), bpm)) return bpm;
        }
        pos = lower.find("bpm", pos + 3);
    }
    return 0.0f;
}

bool parse_generate_request(yyjson_val* root, const std::string& adir,
                            sa3::GenParams& params, uint64_t& seed_resolved,
                            std::string& perr) {
    if (!yyjson_is_obj(root)) {
        perr = "JSON object required";
        return false;
    }
    auto S = [&](const char* k, const char* d) { yyjson_val* v = yyjson_obj_get(root, k); return std::string(v && yyjson_is_str(v) ? yyjson_get_str(v) : d); };
    auto I = [&](const char* k, int d) {
        yyjson_val* v = yyjson_obj_get(root, k);
        if (v && yyjson_is_int(v)) return (int)yyjson_get_int(v);
        if (v && yyjson_is_num(v)) return (int)yyjson_get_num(v);
        return d;
    };
    auto D = [&](const char* k, double d) { yyjson_val* v = yyjson_obj_get(root, k); return v && yyjson_is_num(v) ? yyjson_get_num(v) : d; };
    auto B = [&](const char* k, bool d) { yyjson_val* v = yyjson_obj_get(root, k); return v && yyjson_is_bool(v) ? yyjson_get_bool(v) : d; };

    params.prompt           = S("prompt", "");
    const std::string init_path = S("init_path", "");
    if (yyjson_obj_get(root, "seconds")) {
        perr = "use duration, not seconds";
        return false;
    }
    if (yyjson_obj_get(root, "frames")) {
        perr = "HTTP API uses duration seconds; frames is CLI/internal";
        return false;
    }
    const double max_duration = env_double("SA3_MAX_DURATION", 300.0);
    const double duration = D("duration", env_double("SA3_DEFAULT_DURATION", 30.0));
    if (!std::isfinite(duration) || duration <= 0.0 || duration > max_duration) {
        perr = "duration must be in (0, " + json_num(max_duration) + "] seconds";
        return false;
    }
    int duration_target_samples = 0;
    if (!duration_to_target_samples(duration, duration_target_samples)) {
        perr = "duration is out of range";
        return false;
    }
    params.frames = frames_for_target_samples(duration_target_samples);
    params.steps            = I("steps", 8);
    yyjson_val* seed_value = yyjson_obj_get(root, "seed");
    if (seed_value && !yyjson_is_null(seed_value) && !yyjson_is_int(seed_value)) {
        perr = "seed must be an integer";
        return false;
    }
    seed_resolved = seed_value && yyjson_is_uint(seed_value)
        ? yyjson_get_uint(seed_value)
        : sa3::pick_seed(seed_value && yyjson_is_sint(seed_value) ? yyjson_get_sint(seed_value) : -1);
    params.seed             = seed_resolved;
    params.rng              = S("rng", g_rng.c_str());         // "torch-cuda": stable_audio_3's noise
    if (params.rng != "mt19937" && params.rng != "torch-cuda") {
        perr = "rng must be mt19937 or torch-cuda";
        return false;
    }
    params.rng_cuda_blocks  = (uint32_t)std::max(0, I("rng_cuda_blocks", (int)g_rng_cuda_blocks));
    params.keep_models      = B("keep_models", false);        // FRUGAL default
    params.init_noise_level = (float)D("init_noise_level", 0.85);
    params.legacy_schedule  = B("legacy_schedule", false);
    params.inpaint_start    = (float)D("inpaint_start", -1.0);
    params.inpaint_end      = (float)D("inpaint_end", -1.0);
    params.duration_padding_sec = (float)D("duration_padding_sec", 6.0);
    if (yyjson_val* pm = yyjson_obj_get(root, "padding_mask")) {
        if (!yyjson_is_bool(pm)) { perr = "padding_mask must be true or false"; return false; }
        params.padding_mask = yyjson_is_true(pm);
    }
    // A latent as the starting point ("latent_in" itself is read with the other work files).
    if (yyjson_val* dv = yyjson_obj_get(root, "decode")) {
        if (!yyjson_is_bool(dv)) { perr = "decode must be true or false"; return false; }
        params.decode = yyjson_is_true(dv);
    }
    if (yyjson_val* rv = yyjson_obj_get(root, "regenerate"); rv && !yyjson_is_null(rv)) {
        size_t i, n; yyjson_val* it;
        bool ok = yyjson_is_arr(rv) && yyjson_arr_size(rv) >= 1 && yyjson_arr_size(rv) <= 256;
        if (ok) yyjson_arr_foreach(rv, i, n, it) {
            yyjson_val* a = yyjson_arr_get(it, 0); yyjson_val* b = yyjson_arr_get(it, 1);
            ok = ok && yyjson_is_arr(it) && yyjson_arr_size(it) == 2 && yyjson_is_uint(a) && yyjson_is_uint(b)
                && yyjson_get_uint(a) < yyjson_get_uint(b) && yyjson_get_uint(b) <= (1u << 20);
            if (ok) params.regenerate.push_back({(int)yyjson_get_uint(a), (int)yyjson_get_uint(b)});
        }
        if (!ok) { perr = "regenerate must be 1 to 256 pairs [from, to) of latent frames, from < to"; return false; }
    }
    auto numbers = [&](const char* key, std::vector<float>& out) {
        yyjson_val* v = yyjson_obj_get(root, key);
        if (!v || yyjson_is_null(v)) return true;
        size_t i, n; yyjson_val* it;
        bool ok = yyjson_is_arr(v) && yyjson_arr_size(v) >= 1 && yyjson_arr_size(v) <= 65536;
        if (ok) yyjson_arr_foreach(v, i, n, it) {
            ok = ok && yyjson_is_num(it) && yyjson_get_num(it) >= 0.0 && yyjson_get_num(it) <= 1.0;
            if (ok) out.push_back((float)yyjson_get_num(it));
        }
        if (!ok) perr = std::string(key) + " must be an array of 1 to 65536 numbers from 0 to 1";
        return ok;
    };
    if (!numbers("hold_depth", params.hold_depth) || !numbers("sigmas", params.sigmas)) return false;
    if (perr = sa3::sigmas_error(params); !perr.empty()) return false;
    params.target_n_samp    = I("target_samples", init_path.empty() ? duration_target_samples : 0);
    // clamp to the requested canvas (frames*4096 samples); an unvalidated JSON int would
    // otherwise drive a huge truncation-buffer alloc in Pipeline::generate. 0 = auto.
    if (params.target_n_samp < 0) params.target_n_samp = 0;
    else if (params.target_n_samp > params.frames * k_samples_per_latent_frame) params.target_n_samp = params.frames * k_samples_per_latent_frame;
    params.encode_chunk_size = I("encode_chunk_size", 0);
    params.encode_overlap    = I("encode_overlap", 32);
    params.decode_chunk_size = I("decode_chunk_size", 0);
    params.decode_overlap    = I("decode_overlap", 32);
    params.loudness          = sa3::loudness_defaults_from_env();
    params.splice            = sa3::splice_defaults_from_env();

    auto parse_json_float = [&](yyjson_val* v, float& out, const char* key) {
        if (!v) return true;
        if (yyjson_is_num(v)) {
            out = (float)yyjson_get_num(v);
            if (std::isfinite(out)) return true;
        }
        if (yyjson_is_str(v)) {
            if (sa3::parse_float_text(yyjson_get_str(v), out)) return true;
        }
        if (perr.empty()) perr = std::string(key) + " must be a finite number";
        return false;
    };
    auto request_float = [&](const char* key, float& dst) {
        if (!perr.empty()) return;
        yyjson_val* v = yyjson_obj_get(root, key);
        if (!v) return;
        parse_json_float(v, dst, key);
    };
    auto request_optional_float = [&](const char* key, bool& enabled, float& dst, bool positive_disables = false) {
        if (!perr.empty()) return;
        yyjson_val* v = yyjson_obj_get(root, key);
        if (!v) return;
        if (yyjson_is_null(v) || (yyjson_is_bool(v) && !yyjson_get_bool(v))) {
            enabled = false;
            return;
        }
        if (yyjson_is_str(v) && sa3::text_disables_optional_float(yyjson_get_str(v))) {
            enabled = false;
            return;
        }
        float parsed = dst;
        if (!parse_json_float(v, parsed, key)) return;
        if (positive_disables && parsed > 0.0f) {
            enabled = false;
            return;
        }
        enabled = true;
        dst = parsed;
    };
    request_float("latent_rescale", params.loudness.latent_rescale);
    request_float("latent_shift", params.loudness.latent_shift);
    request_optional_float("latent_target_std", params.loudness.latent_target_std_enabled, params.loudness.latent_target_std);
    request_float("latent_adapt_min", params.loudness.latent_adapt_min);
    request_float("latent_adapt_max", params.loudness.latent_adapt_max);
    request_optional_float("peak_normalize_db", params.loudness.peak_normalize_enabled, params.loudness.peak_normalize_db);
    request_optional_float("limiter_ceiling_db", params.loudness.limiter_enabled, params.loudness.limiter_ceiling_db, true);
    request_float("limiter_knee", params.loudness.limiter_knee);
    sa3::normalize_loudness_params(params.loudness);

    // These controls already live in the pipeline. Expose them per request so
    // a host can translate its client API without changing process-wide env.
    request_float("mask_overlap", params.splice.mask_overlap);
    request_float("conditioning_seconds_total", params.conditioning_seconds_total);
    request_float("inpaint_padding_sec", params.inpaint_padding_sec);
    if (params.conditioning_seconds_total < 0.0f || params.conditioning_seconds_total > max_duration ||
        params.inpaint_padding_sec < 0.0f || params.inpaint_padding_sec > 60.0f)
        perr = "conditioning_seconds_total must be within the duration limit; inpaint_padding_sec must be in [0, 60]";
    request_float("splice_xfade", params.splice.xfade);
    auto request_bool = [&](const char* key, bool& dst) {
        yyjson_val* v = yyjson_obj_get(root, key);
        if (!v || !perr.empty()) return;
        if (!yyjson_is_bool(v)) {
            perr = std::string(key) + " must be a boolean";
            return;
        }
        dst = yyjson_get_bool(v);
    };
    request_bool("splice_source", params.splice.enabled);
    request_bool("splice_gain_match", params.splice.gain_match);
    request_bool("fixed_prefix", params.fixed_prefix);
    if (params.fixed_prefix && (init_path.empty() || !std::isfinite(params.inpaint_start) || params.inpaint_start < 0.0f))
        perr = "fixed_prefix requires init_path and a non-negative inpaint_start";

    params.negative_prompt   = S("negative_prompt", "");
    params.cfg_scale         = (float)D("cfg_scale", 1.0);
    params.cfg_rescale       = (float)D("cfg_rescale", 0.0);
    params.apg_scale         = (float)D("apg_scale", 1.0);
    params.cfg_norm_threshold= (float)D("cfg_norm_threshold", 0.0);
    params.cfg_interval_min  = (float)D("cfg_interval_min", 0.0);
    params.cfg_interval_max  = (float)D("cfg_interval_max", 1.0);

    if (yyjson_val* v = yyjson_obj_get(root, "sampler"); v && !yyjson_is_null(v)) {
        try {
            params.sampler = sa3::sampling::parse_sampler(yyjson_is_str(v) ? yyjson_get_str(v) : "");
            sa3::require_rf_sampler(params.sampler);
        } catch (const std::invalid_argument&) {
            perr = "sampler must be auto, pingpong, euler or dpmpp";
            return false;
        }
    }

    params.dist_shift       = S("dist_shift", "LogSNR");
    sa3::dist_shift_defaults(params.dist_shift, params.ds_p1, params.ds_p2, params.ds_p3, params.ds_p4);
    if (yyjson_val* dsp = yyjson_obj_get(root, "dist_shift_params"); dsp && yyjson_is_arr(dsp)) {
        float* slots[4] = { &params.ds_p1, &params.ds_p2, &params.ds_p3, &params.ds_p4 };
        yyjson_val* v; yyjson_arr_iter di; yyjson_arr_iter_init(dsp, &di);
        for (int k = 0; k < 4 && (v = yyjson_arr_iter_next(&di)); k++)
            if (yyjson_is_num(v)) *slots[k] = (float)yyjson_get_num(v);
    }

    // Shared and lane adapters use the same request fields.
    auto parse_loras = [&](yyjson_val* arr, std::vector<sa3::LoraSpec>& out) {
        if (!arr || !yyjson_is_arr(arr)) return;
        yyjson_val* it; yyjson_arr_iter ai; yyjson_arr_iter_init(arr, &ai);
        while (perr.empty() && (it = yyjson_arr_iter_next(&ai))) {
            yyjson_val* nv = yyjson_obj_get(it, "name");
            if (!nv) nv = yyjson_obj_get(it, "path");
            std::string name = nv && yyjson_is_str(nv) ? yyjson_get_str(nv) : "";
            float strength = 1.0f;
            if (!parse_json_float(yyjson_obj_get(it, "strength"), strength, "lora strength")) break;
            std::vector<std::string> excluded_layers;
            if (yyjson_val* filter = yyjson_obj_get(it, "layer_filter")) {
                if (!yyjson_is_str(filter)) { perr = "LoRA layer_filter must be text"; break; }
                try {
                    excluded_layers = sa3::compile_lora_filter({yyjson_get_str(filter), yyjson_get_len(filter)});
                } catch (const std::invalid_argument& e) {
                    perr = e.what();
                    break;
                }
            }
            sa3::LoraInterval interval;
            if (yyjson_val* iv = yyjson_obj_get(it, "interval")) {
                if (!yyjson_is_arr(iv) || yyjson_arr_size(iv) != 2 ||
                    !yyjson_is_num(yyjson_arr_get(iv, 0)) || !yyjson_is_num(yyjson_arr_get(iv, 1))) {
                    perr = "LoRA interval must be an array of two numbers [min, max]";
                    break;
                }
                const double lo = yyjson_get_num(yyjson_arr_get(iv, 0));
                const double hi = yyjson_get_num(yyjson_arr_get(iv, 1));
                if (!(0.0 <= lo && lo <= hi && hi <= 1.0)) { perr = sa3::kLoraIntervalError; break; }
                interval = {(float)lo, (float)hi};
            }
            if (name.empty()) continue;
            std::string p = resolve_lora_path(adir, name);
            if (p.empty()) { perr = "unknown lora '" + name + "'"; break; }
            out.push_back({std::move(p), strength, std::move(excluded_layers), interval});
        }
    };
    // [[sec, amount], ...] or [{t, amount}, ...] -> breakpoints
    auto parse_points = [&](yyjson_val* arr, std::vector<std::pair<float, float>>& out, const char* field) {
        if (!arr || !yyjson_is_arr(arr)) return;
        yyjson_val* it; yyjson_arr_iter ai; yyjson_arr_iter_init(arr, &ai);
        while ((it = yyjson_arr_iter_next(&ai))) {
            yyjson_val* tv = yyjson_is_arr(it) ? yyjson_arr_get(it, 0) : yyjson_obj_get(it, "t");
            yyjson_val* av = yyjson_is_arr(it) ? yyjson_arr_get(it, 1) : yyjson_obj_get(it, "amount");
            if (!tv || !av) { perr = std::string(field) + ": each point is [seconds, amount]"; return; }
            float t = 0.0f, a = 0.0f;   // a JSON number past float range (1e100) is rejected, not cast to inf
            if (!parse_json_float(tv, t, field) || !parse_json_float(av, a, field)) return;
            out.push_back({t, a});
        }
        if (out.size() > 256) perr = std::string(field) + ": at most 256 points";
    };

    // "strength_curve": [[sec, strength], ...] -- how much of init_path or latent_in each moment keeps
    if (yyjson_val* cv = yyjson_obj_get(root, "strength_curve"); cv && !yyjson_is_null(cv) && perr.empty()) {
        if (yyjson_is_arr(cv) && yyjson_arr_size(cv)) parse_points(cv, params.strength_curve, "strength_curve");
        else perr = "strength_curve must be an array of [seconds, strength] points";
        for (const auto& point : params.strength_curve)
            if (perr.empty() && point.first > max_duration)
                perr = "strength_curve: points must lie within " + json_num(max_duration) + " seconds";
    }

    parse_loras(yyjson_obj_get(root, "loras"), params.loras);

    // "lora_envelope": [[sec, amount], ...] -- one automation curve for every DiT adapter in "loras"
    if (perr.empty()) parse_points(yyjson_obj_get(root, "lora_envelope"), params.lora_envelope, "lora_envelope");
    if (yyjson_val* mv = yyjson_obj_get(root, "lora_envelope_mode"); mv && yyjson_is_str(mv))
        params.lora_envelope_mode = yyjson_get_str(mv);

    // "lora_lanes": [{loras: [...], envelope: [[sec, amount], ...], prompt?}, ...] -- one DiT pass
    // per lane, mixed per frame (GenParams::lora_lanes); "loras" above are shared by every pass
    request_float("lane_isolation", params.lane_isolation);
    request_float("lane_isolation_until", params.lane_isolation_until);
    request_float("lane_average_until", params.lane_average_until);
    yyjson_val* lanes = yyjson_obj_get(root, "lora_lanes");
    if (perr.empty() && lanes && yyjson_is_arr(lanes)) {
        if (yyjson_arr_size(lanes) > sa3::kMaxLanes) perr = "lora lanes: at most 8 lanes";
        yyjson_val* it; yyjson_arr_iter ai; yyjson_arr_iter_init(lanes, &ai);
        while (perr.empty() && (it = yyjson_arr_iter_next(&ai))) {
            sa3::GenParams::LoraLane ln;
            parse_loras(yyjson_obj_get(it, "loras"), ln.loras);
            if (perr.empty()) parse_points(yyjson_obj_get(it, "envelope"), ln.envelope, "lora_lanes envelope");
            if (yyjson_val* pv = yyjson_obj_get(it, "prompt"); pv && yyjson_is_str(pv)) ln.prompt = yyjson_get_str(pv);
            if (perr.empty() && ln.envelope.empty()) perr = "lora_lanes: each lane needs an envelope";
            params.lora_lanes.push_back(std::move(ln));
        }
    }

    if (perr.empty()) perr = sa3::lora_lanes_error(params);
    if (!perr.empty()) return false;
    if (!sa3::validate_loudness_params(params.loudness, perr)) return false;
    if (!sa3::validate_splice_params(params.splice, perr)) return false;

    if (!init_path.empty()) {
        if (!std::filesystem::exists(init_path)) {
            perr = "init_path not found: " + init_path;
            return false;
        }
        int ns = 0, nc = 0, sr = 0;
        try {
            params.init_audio = sa3::read_wav_planar(init_path, ns, nc, sr);
        } catch (const std::exception& e) {
            perr = std::string("invalid init_path WAV: ") + e.what();
            return false;
        }
        params.init_n_samp = ns; params.init_n_ch = nc; params.init_sample_rate = sr;  // pipeline resamples
    }

    return true;
}

std::string queue_generation(sa3::GenParams params, uint64_t seed_resolved, std::string& error, ForgeJob forge = {}) {
    {
        std::lock_guard<std::mutex> lk(g_lifecycle_mtx);
        if (g_lifecycle.changing) {
            error = "model lifecycle operation in progress - retry when idle";
            return "";
        }
        ++g_lifecycle.active_generations;
    }
    const std::string sid = new_session_id();
    {
        std::lock_guard<std::mutex> lk(jobs_mtx);
        jobs_prune();
        Job j; j.total_steps = params.steps; j.seed = seed_resolved; j.created = sa3::wall_time_s();
        jobs[sid] = std::move(j);
    }
    const std::string peak_norm_log = params.loudness.peak_normalize_enabled
        ? json_num(params.loudness.peak_normalize_db) : "off";
    const std::string limiter_log = params.loudness.limiter_enabled
        ? json_num(params.loudness.limiter_ceiling_db) : "off";
    fprintf(stderr,
            "[sa3-server] queued %s frames=%d (~%.2fs) target_samples=%d steps=%d keep_models=%s init_samples=%d init_ch=%d inpaint=%.2f..%.2f loras=%zu lanes=%zu(%s) ae_chunks=enc%d/%d dec%d/%d peak_norm=%s limiter=%s\n",
            sid.c_str(), params.frames, (double)params.frames * 4096.0 / 44100.0, params.target_n_samp,
            params.steps, params.keep_models ? "true" : "false", params.init_n_samp, params.init_n_ch,
            params.inpaint_start, params.inpaint_end, params.loras.size(),
            params.lora_lanes.size(), params.lora_envelope_mode.c_str(),
            params.encode_chunk_size, params.encode_overlap, params.decode_chunk_size, params.decode_overlap,
            peak_norm_log.c_str(), limiter_log.c_str());
    fflush(stderr);
    auto run_generation = [sid, seed_resolved, params = std::move(params), forge = std::move(forge)]() mutable {
        // Declared before g_mtx's lock: admission releases after the graph lock.
        GenerationReservation reservation;
        params.on_progress = [sid](const sa3::Progress& p) {
            fprintf(stderr, "[sa3-server] job %s %s %d/%d %.0f%%\n",
                    sid.c_str(), p.stage, p.step, p.total, p.fraction * 100.0f);
            fflush(stderr);
            std::lock_guard<std::mutex> lk(jobs_mtx);
            auto it = jobs.find(sid); if (it == jobs.end()) return;
            it->second.progress    = (int)(p.fraction * 100.0f);
            it->second.step        = p.step;
            it->second.total_steps = p.total;   // per-phase total (was locked at the sampling-step count)
            if      (!strcmp(p.stage, "sampling")) it->second.status = "generating";
            else if (!strcmp(p.stage, "encoding")) it->second.status = "encoding";
            else if (!strcmp(p.stage, "decoding")) it->second.status = "decoding";
            else if (!strcmp(p.stage, "done"))     it->second.status = "finalizing";
        };
        std::lock_guard<std::mutex> lk(g_mtx);
        { std::lock_guard<std::mutex> jl(jobs_mtx); if (auto it = jobs.find(sid); it != jobs.end()) it->second.status = "generating"; }
        std::string err;
        fprintf(stderr, "[sa3-server] job %s starting\n", sid.c_str());
        fflush(stderr);
        if (!ensure_loaded(err)) {
            fprintf(stderr, "[sa3-server] job %s failed to load model: %s\n", sid.c_str(), err.c_str());
            fflush(stderr);
            std::lock_guard<std::mutex> jl(jobs_mtx);
            if (auto it = jobs.find(sid); it != jobs.end()) {
                it->second.status = "failed"; it->second.error = err; it->second.finished = sa3::wall_time_s();
            }
            return;
        }
        fprintf(stderr, "[sa3-server] job %s model ready\n", sid.c_str());
        fflush(stderr);
        try {
            std::string sample_json;
            if (forge.sample) {
                const sa3::CondSample& s = *forge.sample;
                sa3::Pipeline::SampledCond drawn = g_pipe->sample_cond(s, params.keep_models);
                params.cond_in = std::move(drawn.cond);
                sample_json = "{\"sampler\":\"" + s.sampler + "\",\"seed\":" + std::to_string(s.seed)
                            + ",\"tokens\":" + std::to_string(drawn.tokens);
                if (s.sampler == "cross") {
                    std::vector<std::string> sources;
                    for (int i : drawn.sources) sources.push_back(s.prompts[i]);
                    sample_json += ",\"sources\":" + json_string_array(sources);
                }
                sample_json += "}";
            }
            if (forge.kind == ForgeJob::EncodePrompt) {
                const std::vector<float> cond = forge.sample ? params.cond_in : g_pipe->encode_prompt(params.prompt, params.keep_models);
                sa3::npy::write_cond(forge.cond_path, cond.data(), g_pipe->text_tokens(), g_pipe->text_dim());
                std::lock_guard<std::mutex> jl(jobs_mtx);
                if (auto it = jobs.find(sid); it != jobs.end()) {
                    it->second.cond_file = forge.cond_name;
                    it->second.sample_json = std::move(sample_json);
                    it->second.status = "completed"; it->second.progress = 100;
                    it->second.finished = sa3::wall_time_s();
                }
                return;
            }
            if (forge.kind != ForgeJob::Render) {      // the autoencoder alone
                sa3::CodecOpts codec;
                const bool dec = forge.kind == ForgeJob::Decode;
                codec.chunk_size = dec ? params.decode_chunk_size : params.encode_chunk_size;
                codec.overlap    = dec ? params.decode_overlap    : params.encode_overlap;
                codec.keep_models = params.keep_models;
                codec.on_progress = params.on_progress;
                int T = 0, ch = 0, n = 0;
                // The longest render plus its hidden headroom, so any latent this server wrote can be decoded.
                const double limit = env_double("SA3_MAX_DURATION", 300.0) + 60.0;
                auto check_length = [limit](double seconds) {
                    if (!(seconds <= limit))
                        throw std::runtime_error("the input is " + json_num(seconds) + " s long, over the limit of " + json_num(limit) + " s");
                };
                if (dec) {
                    const std::vector<float> z = sa3::npy::read_latent(forge.in_path, g_pipe->latent_channels(), T);
                    check_length((double)T * k_samples_per_latent_frame / 44100.0);
                    const std::vector<float> audio = g_pipe->decode(z, T, codec, ch, n);
                    sa3::npy::write_planar(forge.audio_path, audio.data(), ch, n);
                } else {
                    const std::vector<float> audio = sa3::npy::read_planar(forge.in_path, ch, n);
                    if (forge.sample_rate <= 0) throw std::runtime_error("sample_rate must be positive");
                    check_length((double)n / forge.sample_rate);
                    const std::vector<float> z = g_pipe->encode(audio, ch, n, forge.sample_rate, codec, T);
                    sa3::npy::write_latent(forge.latent_path, z.data(), T, g_pipe->latent_channels());
                }
                std::lock_guard<std::mutex> jl(jobs_mtx);
                if (auto it = jobs.find(sid); it != jobs.end()) {
                    it->second.audio_file = forge.audio_name;
                    it->second.latent_file = forge.latent_name;
                    it->second.status = "completed"; it->second.progress = 100;
                    it->second.finished = sa3::wall_time_s();
                }
                return;
            }
            if (!forge.in_path.empty()) {
                int T = 0;
                params.latent_in = sa3::npy::read_latent(forge.in_path, g_pipe->latent_channels(), T);
            }
            auto read_cond = [](const std::filesystem::path& path) {
                return path.empty() ? std::vector<float>() : sa3::npy::read_cond(path, g_pipe->text_tokens(), g_pipe->text_dim());
            };
            if (!forge.sample) params.cond_in = read_cond(forge.cond_in_path);
            for (size_t k = 0; k < forge.lane_cond_paths.size(); ++k)
                params.lora_lanes[k].cond_in = read_cond(forge.lane_cond_paths[k]);
            sa3::GenResult r = g_pipe->generate(params);
            if (!forge.cond_path.empty())
                sa3::npy::write_cond(forge.cond_path, r.cond.data(), g_pipe->text_tokens(), g_pipe->text_dim());
            if (!forge.latent_path.empty())
                sa3::npy::write_latent(forge.latent_path, r.latent.data(), r.latent_sample_size, r.latent_channels);
            std::string b64;
            if (!params.decode)
                ;
            else if (forge.audio_path.empty())
                b64 = b64_encode(sa3::wav_planar_bytes(r.samples.data(), r.n_samp, r.n_ch, r.sample_rate));
            else
                sa3::npy::write_planar(forge.audio_path, r.samples.data(), r.n_ch, r.n_samp);
            std::lock_guard<std::mutex> jl(jobs_mtx);
            if (auto it = jobs.find(sid); it != jobs.end()) {
                it->second.audio_b64 = std::move(b64);
                it->second.audio_file = forge.audio_name;
                it->second.latent_file = forge.latent_name;
                it->second.cond_file = forge.cond_name;
                it->second.sample_json = std::move(sample_json);
                it->second.loudness_json = loudness_meta_json(r.loudness);
                it->second.prefix_latent_tokens = r.prefix_latent_tokens;
                it->second.latent_sample_size = r.latent_sample_size;
                it->second.conditioning_seconds_total = r.conditioning_seconds_total;
                it->second.conditioning_latent_frames = r.conditioning_latent_frames;
                it->second.sampler = sa3::sampling::sampler_name(r.sampler);
                it->second.splice_json = "{\"splice_applied\":" + std::string(r.splice.applied ? "true" : "false")
                    + ",\"splice_end_seconds\":" + json_num(r.splice.splice_end_seconds)
                    + ",\"splice_xfade_applied\":" + json_num(r.splice.xfade_applied)
                    + ",\"splice_gain\":" + json_num(r.splice.gain)
                    + ",\"mask_start_seconds\":" + json_num(r.splice.mask_start_seconds)
                    + ",\"mask_overlap\":" + json_num(r.splice.mask_overlap_applied) + "}";
                it->second.status = "completed"; it->second.progress = 100;
                it->second.finished = sa3::wall_time_s();
            }
            fprintf(stderr, "[sa3-server] job %s completed %.2fs seed=%llu peak %.3f -> %.3f limited %.4f%%\n",
                    sid.c_str(), (double)r.n_samp / (double)r.sample_rate, (unsigned long long)seed_resolved,
                    r.loudness.decoded_peak, r.loudness.final_peak,
                    r.loudness.limiter_limited_fraction_set ? 100.0 * r.loudness.limiter_limited_fraction : 0.0);
            fflush(stderr);
        } catch (const std::exception& e) {
            fprintf(stderr, "[sa3-server] job %s failed: %s\n", sid.c_str(), e.what());
            fflush(stderr);
            std::lock_guard<std::mutex> jl(jobs_mtx);
            if (auto it = jobs.find(sid); it != jobs.end()) {
                it->second.status = "failed"; it->second.error = e.what(); it->second.finished = sa3::wall_time_s();
            }
        }
    };
    try {
        std::thread(std::move(run_generation)).detach();
    } catch (const std::exception& e) {
        { std::lock_guard<std::mutex> lk(g_lifecycle_mtx); --g_lifecycle.active_generations; }
        { std::lock_guard<std::mutex> lk(jobs_mtx); jobs.erase(sid); }
        error = std::string("cannot start generation: ") + e.what();
        return "";
    }
    return sid;
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--version") == 0) {
            puts(sa3::runtime_version());
            return 0;
        }
        if (strcmp(argv[i], "--control-info") == 0) {
            puts(sa3::sa3_server_control_info_json().c_str());
            return 0;
        }
        if (strcmp(argv[i], "--props") == 0) {
            puts(sa3::runtime_props_json("sa3").c_str());
            return 0;
        }
    }
    sa3::load_dotenv();
    std::string host = "127.0.0.1";
    int port = getenv("SA3_PORT") ? atoi(getenv("SA3_PORT")) : 8006;
    int train_port = 0;
    if (const char* e = getenv("SA3_MODELS_DIR"))   g_models_dir   = e;
    if (const char* e = getenv("SA3_ADAPTERS_DIR")) g_adapters_dir = e;
    if (const char* e = getenv("SA3_PROMPTS_DIR"))  g_prompts_dir  = e;
    if (const char* e = getenv("SA3_SOURCE_LORAS_DIR")) g_source_loras_dir = e;
    if (const char* e = getenv("SA3_WEB_DIR"))      g_web_dir      = e;
    if (const char* e = getenv("SA3_AUDIO_IN_DIR")) g_audio_in_dir = e;
    if (const char* e = getenv("SA3_RNG"))          g_rng          = e;
    if (const char* e = getenv("SA3_RNG_CUDA_BLOCKS")) g_rng_cuda_blocks = (uint32_t)std::max(0, atoi(e));
    if (g_models_dir.empty()) g_models_dir = "models";
    if (g_prompts_dir.empty()) g_prompts_dir = "prompts";
    if (g_source_loras_dir.empty()) g_source_loras_dir = "loras";
    if (g_audio_in_dir.empty()) g_audio_in_dir = "audio-in";
    bool threads_set = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&](const char* d){ return i + 1 < argc ? argv[++i] : d; };
        if      (a == "--host")         host = next("127.0.0.1");
        else if (a == "--port")         port = atoi(next("8006"));
        else if (a == "--train-port")   train_port = atoi(next("0"));
        else if (a == "--model")        g_variant = next("medium");
        else if (a == "--encoding")     g_encoding = next("f16");
        else if (a == "--t5-encoding")  g_t5_encoding = next("");
        else if (a == "--ae-encoding")  g_ae_encoding = next("");
        else if (a == "--models-dir")   g_models_dir = next("models");
        else if (a == "--adapters-dir") g_adapters_dir = next("");
        else if (a == "--work-dir")     g_work_dir = next("");
        else if (a == "--dit")          g_dit_override = next("");
        else if (a == "--prompts-dir")  g_prompts_dir = next("prompts");
        else if (a == "--source-loras-dir") g_source_loras_dir = next("loras");
        else if (a == "--web-dir")      g_web_dir = next("");
        else if (a == "--audio-in-dir") g_audio_in_dir = next("audio-in");
        else if (a == "--threads")      { g_cpu_threads = atoi(next("0")); threads_set = true; }
        else if (a == "--rng")          g_rng = next("torch-cuda");
        else if (a == "--rng-cuda-blocks") g_rng_cuda_blocks = (uint32_t)std::max(0, atoi(next("0")));
    }
    if (g_rng != "mt19937" && g_rng != "torch-cuda") {
        fprintf(stderr, "--rng / SA3_RNG must be mt19937 or torch-cuda\n");
        return 1;
    }
    if (port < 1 || port > 65535) {
        fprintf(stderr, "--port must be between 1 and 65535\n");
        return 1;
    }
    if (threads_set && g_cpu_threads <= 0) {
        fprintf(stderr, "--threads must be positive\n");
        return 1;
    }
    // /init-audio/upload writes to disk, and the loopback default is the only thing keeping it
    // off the network. Binding anywhere else hands that endpoint to everyone who can reach the
    // port. Warn rather than refuse -- serving a LAN is a legitimate thing to want, but it should
    // be a decision, not something noticed later.
    if (!is_loopback_host(host)) {
        fprintf(stderr, "[sa3-server] warning: bound to %s, not loopback. POST /init-audio/upload\n"
                        "[sa3-server]          can write .wav files into %s from anywhere that can\n"
                        "[sa3-server]          reach this port. Use --host 127.0.0.1 if that is not intended.\n",
                host.c_str(), g_audio_in_dir.c_str());
    }
    const std::string adir = g_adapters_dir.empty() ? g_models_dir : g_adapters_dir;
    const std::string pdir = g_prompts_dir;
    const std::string sldir = g_source_loras_dir;
    const std::string aidir = g_audio_in_dir;

    httplib::Server svr;
    svr.set_payload_max_length(k_max_upload_bytes + 2 * 1024 * 1024);

    if (train_port < 0 || train_port > 65535 || (train_port > 0 && train_port == port)) {
        fprintf(stderr, "--train-port must be a different valid port\n");
        return 1;
    }
    if (train_port > 0) {
        if (!is_loopback_host(host))
            fprintf(stderr, "[sa3-server] warning: /training/ exposes the local training API on %s\n", host.c_str());
        // Keep the training process separate while giving the Studio one origin.
        // The companion binds to loopback; only /training/* is forwarded.
        const auto proxy_training = [train_port](const httplib::Request& req, httplib::Response& res) {
            if (req.path == "/training") {
                res.set_redirect("/training/");
                return;
            }
            const std::string path = req.target.substr(std::string("/training").size());
            httplib::Client client("127.0.0.1", train_port);
            client.set_read_timeout(600);
            if (req.method == "GET" && req.path == "/training/api/train/download") {
                // Check status and headers first, then stream the potentially large
                // adapter or checkpoint without retaining it in server memory.
                auto head = client.Head(path);
                if (!head) {
                    res.status = 502;
                    res.set_content("Training server is unavailable.", "text/plain");
                    return;
                }
                res.status = head->status;
                const auto type = head->get_header_value("Content-Type", "application/octet-stream");
                if (head->has_header("Content-Disposition"))
                    res.set_header("Content-Disposition", head->get_header_value("Content-Disposition"));
                if (head->status != 200) {
                    res.set_content("Training artifact is unavailable.", "text/plain");
                    return;
                }
                res.set_chunked_content_provider(type, [train_port, path, started = false](size_t, httplib::DataSink& sink) mutable {
                    if (started) { sink.done(); return true; }
                    started = true;
                    httplib::Client stream("127.0.0.1", train_port);
                    stream.set_read_timeout(600);
                    auto result = stream.Get(path, [&sink](const char* data, size_t size) {
                        return sink.write(data, size);
                    });
                    sink.done();
                    return result && result->status == 200;
                });
                return;
            }
            httplib::Result upstream;
            if (req.method == "GET") upstream = client.Get(path);
            else if (req.method == "POST")
                upstream = client.Post(path, req.body, req.get_header_value("Content-Type", "application/json"));
            else {
                res.status = 405;
                return;
            }
            if (!upstream) {
                res.status = 502;
                res.set_content("{\"error\":\"Training server is unavailable. Start studio.cmd or sa3-train-web.\"}", "application/json");
                return;
            }
            res.status = upstream->status;
            const auto content_type = upstream->get_header_value("Content-Type", "application/octet-stream");
            res.set_content(upstream->body, content_type);
            for (const char* header : {"Content-Disposition", "Cache-Control"}) {
                if (upstream->has_header(header)) res.set_header(header, upstream->get_header_value(header));
            }
        };
        // Normal routes run after cpp-httplib reads POST bodies into req.body.
        svr.Get(R"(/training(?:/.*)?)", proxy_training);
        svr.Post(R"(/training/.*)", proxy_training);
    } else {
        // The Studio's training tab frames /training/. Say why it is empty instead of a 404.
        svr.Get(R"(/training(?:/.*)?)", [](const httplib::Request&, httplib::Response& res) {
            res.status = 503;
            res.set_content(
                "<!doctype html><meta charset=\"utf-8\"><meta name=\"color-scheme\" content=\"light dark\"><title>LoRA training is off</title>"
                "<body style=\"font-family:system-ui,sans-serif;max-width:40em;margin:3em auto;line-height:1.5\">"
                "<h2>LoRA training is not running</h2>"
                "<p>This server was started without <code>--train-port</code>, so it has no training server to show here.</p>"
                "<p>On Windows, stop it and run <code>studio.cmd</code>, which starts both. Elsewhere, run "
                "<code>sa3-train-web --port 8016</code> and restart <code>sa3-server</code> with "
                "<code>--train-port 8016</code>.</p></body>",
                "text/html; charset=utf-8");
        });
    }

    // --web-dir: serve a directory of static files at /, so a front-end lives beside the server
    // as plain files instead of the compiled-in inference page. Off by default.
    //
    // httplib's own file handler does the serving: it rejects ".." and backslashes in the URL,
    // then canonicalizes and re-checks the result against the base directory so a symlink cannot
    // escape either. It also resolves a trailing "/" to index.html and sets ETag/Last-Modified.
    if (!g_web_dir.empty()) {
        namespace fs = std::filesystem;
        std::error_code ec;
        if (!fs::is_directory(g_web_dir, ec)) {
            fprintf(stderr, "[sa3-server] --web-dir '%s' is not a directory\n", g_web_dir.c_str());
            return 1;   // fail loudly: silently serving nothing is worse than not starting
        }
        // httplib checks static files BEFORE route handlers, and only for GET/HEAD. So a file
        // whose name collides with a GET endpoint would shadow the API. POST routes (/generate,
        // /generate/loop, /unload) cannot be shadowed. Warn rather than refuse: it is the
        // caller's directory, and a collision is legal, just almost certainly a mistake.
        // Keep in step with the svr.Get() routes below. poll_status is a regex route over a
        // path prefix, so a *directory* of that name shadows it just as a file would -- and it
        // is the endpoint clients poll for generation progress, so losing it is not obvious
        // from the symptom. fs::exists covers both file and directory.
        for (const char* reserved : {"health", "ready", "loras", "prompts", "poll_status", "init-audio", "models"}) {
            if (fs::exists(fs::path(g_web_dir) / reserved, ec))
                fprintf(stderr, "[sa3-server] warning: %s/%s shadows the GET /%s endpoint\n",
                        g_web_dir.c_str(), reserved, reserved);
        }
        if (!svr.set_mount_point("/", g_web_dir)) {
            fprintf(stderr, "[sa3-server] failed to mount --web-dir '%s'\n", g_web_dir.c_str());
            return 1;
        }
        if (!fs::exists(fs::path(g_web_dir) / "index.html", ec))
            fprintf(stderr, "[sa3-server] note: no index.html in %s; / will 404 until one exists\n",
                    g_web_dir.c_str());
    }

    svr.Get("/health", [](const httplib::Request&, httplib::Response& res) {
        bool loaded;
        LifecycleState state;
        {
            std::lock_guard<std::mutex> lk(g_lifecycle_mtx);
            loaded = g_loaded.load();
            state = g_lifecycle;
        }
        std::lock_guard<std::mutex> selection_lk(g_selection_mtx);
        std::string body = "{\"status\":\"ok\",\"model\":\"" + g_variant + "\",\"encoding\":\"" +
                           g_encoding + "\",\"t5_encoding\":\"" +
                           (g_t5_encoding.empty() ? "auto" : g_t5_encoding) +
                           "\",\"ae_encoding\":\"" +
                           (g_ae_encoding.empty() ? "auto" : g_ae_encoding) +
                           "\",\"loaded\":" + (loaded ? "true" : "false") +
                           ",\"loading\":" + (state.loading ? "true" : "false") +
                           ",\"error\":" + (state.error.empty() ? "null" : "\"" + json_escape(state.error) + "\"") +
                           ",\"last_load_seconds\":" + json_num(state.last_load_seconds) +
                           ",\"lifecycle_busy\":" + (state.changing ? "true" : "false") +
                           ",\"active_generations\":" + std::to_string(state.active_generations) +
                           ",\"capabilities\":" + sa3::sa3_server_capabilities_json() +
                           ",\"loudness_defaults\":" + loudness_params_json(sa3::loudness_defaults_from_env()) + "}";
        res.set_content(body, "application/json");
    });

    svr.Get("/ready", [](const httplib::Request&, httplib::Response& res) {
        bool ready;
        LifecycleState state;
        {
            std::lock_guard<std::mutex> lk(g_lifecycle_mtx);
            state = g_lifecycle;
            ready = g_loaded && !state.loading && !state.changing;
        }
        std::string model;
        { std::lock_guard<std::mutex> lk(g_selection_mtx); model = g_variant; }
        if (!ready) res.status = 503;
        res.set_content("{\"ready\":" + std::string(ready ? "true" : "false") +
                        ",\"model\":\"" + json_escape(model) + "\",\"loading\":" + (state.loading ? "true" : "false") +
                        ",\"error\":" + (state.error.empty() ? "null" : "\"" + json_escape(state.error) + "\"") + "}", "application/json");
    });

    svr.Post("/load", [](const httplib::Request&, httplib::Response& res) { handle_load(res, false); });
    svr.Post("/reload", [](const httplib::Request&, httplib::Response& res) { handle_load(res, true); });

    svr.Get("/props", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(sa3::runtime_props_json("sa3"), "application/json");
    });

    svr.Get("/models/catalog", [](const httplib::Request&, httplib::Response& res) {
        std::string active_variant, active_encoding;
        {
            std::lock_guard<std::mutex> lk(g_selection_mtx);
            active_variant = g_variant; active_encoding = g_encoding;
        }
        const std::vector<std::string> variants = {"medium", "small-music", "small-sfx"};
        const std::vector<std::string> tiers = {"f16", "q4_k_m", "f32", "q5_k_m", "q8_0"};
        std::string body = "{\"models_dir\":\"" + json_escape(std::filesystem::absolute(g_models_dir).string()) + "\",\"models\":[";
        for (size_t i = 0; i < variants.size(); ++i) {
            const auto& variant = variants[i];
            if (i) body += ",";
            const std::string name = variant == "medium" ? "Medium" : variant == "small-music" ? "Small music" : "Small SFX";
            const std::string description = variant == "medium" ? "Full Stable Audio 3 model for music and sound." :
                                            variant == "small-music" ? "Compact Stable Audio 3 music model." : "Compact Stable Audio 3 sound effects model.";
            body += "{\"variant\":\"" + variant + "\",\"name\":\"" + name + "\",\"description\":\"" + description + "\",\"installed\":[";
            bool first = true;
            for (const auto& tier : tiers) {
                sa3::ModelPaths paths;
                std::string err;
                if (!sa3::ModelPaths::resolve(g_models_dir, variant, tier, "", "", paths, err)) continue;
                if (!first) body += ",";
                body += "\"" + tier + "\""; first = false;
            }
            body += "],\"active\":" + std::string(active_variant == variant ? "true" : "false") +
                    ",\"active_encoding\":\"" + (active_variant == variant ? active_encoding : "") + "\"}";
        }
        body += "]}";
        res.set_content(body, "application/json");
    });

    svr.Post("/models/select", [](const httplib::Request& req, httplib::Response& res) {
        yyjson_doc* doc = yyjson_read(req.body.c_str(), req.body.size(), 0);
        if (!doc) { res.status = 400; res.set_content(json_err("invalid json"), "application/json"); return; }
        yyjson_val* root = yyjson_doc_get_root(doc);
        yyjson_val* vv = yyjson_obj_get(root, "variant");
        yyjson_val* ev = yyjson_obj_get(root, "encoding");
        const std::string variant = yyjson_is_str(vv) ? yyjson_get_str(vv) : "";
        const std::string encoding = yyjson_is_str(ev) ? yyjson_get_str(ev) : "";
        yyjson_doc_free(doc);
        if (!valid_model_variant(variant) || !valid_model_encoding(encoding)) {
            res.status = 400; res.set_content(json_err("unknown model variant or DiT tier"), "application/json"); return;
        }
        if (!g_dit_override.empty()) {      // it would be loaded in place of the chosen model's own
            res.status = 409; res.set_content(json_err("the server was started with --dit, which fixes the model"), "application/json"); return;
        }
        std::string t5_encoding, ae_encoding;
        { std::lock_guard<std::mutex> lk(g_selection_mtx); t5_encoding = g_t5_encoding; ae_encoding = g_ae_encoding; }
        sa3::ModelPaths paths;
        std::string err;
        if (!sa3::ModelPaths::resolve(g_models_dir, variant, encoding, t5_encoding, ae_encoding, paths, err)) {
            res.status = 409; res.set_content(json_err("model set is incomplete: " + err), "application/json"); return;
        }
        LifecycleOperation operation;
        if (!operation.entered) { lifecycle_busy(res); return; }
        std::lock_guard<std::mutex> inference_lk(g_mtx);
        {
            std::lock_guard<std::mutex> selection_lk(g_selection_mtx);
            g_variant = variant; g_encoding = encoding;
        }
        unload_pipeline();
        res.set_content("{\"success\":true,\"variant\":\"" + variant + "\",\"encoding\":\"" + encoding + "\"}", "application/json");
    });

    svr.Post("/models/download", [](const httplib::Request& req, httplib::Response& res) {
        yyjson_doc* doc = yyjson_read(req.body.c_str(), req.body.size(), 0);
        if (!doc) { res.status = 400; res.set_content(json_err("invalid json"), "application/json"); return; }
        yyjson_val* root = yyjson_doc_get_root(doc);
        yyjson_val* vv = yyjson_obj_get(root, "variant");
        yyjson_val* ev = yyjson_obj_get(root, "encoding");
        const std::string variant = yyjson_is_str(vv) ? yyjson_get_str(vv) : "";
        const std::string encoding = yyjson_is_str(ev) ? yyjson_get_str(ev) : "";
        yyjson_doc_free(doc);
        if (!valid_model_variant(variant) || !valid_model_encoding(encoding)) {
            res.status = 400; res.set_content(json_err("unknown model variant or DiT tier"), "application/json"); return;
        }
        const std::string id = new_session_id();
        {
            std::lock_guard<std::mutex> lk(model_download_mtx);
            if (model_download.status == "running") {
                res.status = 409; res.set_content(json_err("a model download is already running"), "application/json"); return;
            }
            model_download = {id, "running", "Preparing model download", "", 0, 5};
        }
        std::thread(download_model_set, id, variant, encoding).detach();
        res.set_content("{\"id\":\"" + id + "\"}", "application/json");
    });

    svr.Post("/models/decoder/download", [](const httplib::Request&, httplib::Response& res) {
        const std::string id = new_session_id();
        {
            std::lock_guard<std::mutex> lk(model_download_mtx);
            if (model_download.status == "running") {
                res.status = 409; res.set_content(json_err("a download is already running"), "application/json"); return;
            }
            model_download = {id, "running", "Preparing decoder correction", "", 0, 2};
        }
        std::thread(download_decoder_lora, id).detach();
        res.set_content("{\"id\":\"" + id + "\"}", "application/json");
    });

    svr.Get(R"(/models/download/([0-9a-f]{12}))", [](const httplib::Request& req, httplib::Response& res) {
        std::lock_guard<std::mutex> lk(model_download_mtx);
        if (model_download.id != req.matches[1]) {
            res.status = 404; res.set_content(json_err("download not found"), "application/json"); return;
        }
        std::string body = "{\"id\":\"" + model_download.id + "\",\"status\":\"" + model_download.status +
                           "\",\"message\":\"" + json_escape(model_download.message) + "\",\"done\":" + std::to_string(model_download.done) +
                           ",\"total\":" + std::to_string(model_download.total) + ",\"current_file\":\"" + json_escape(model_download.current_file) + "\"}";
        res.set_content(body, "application/json");
    });

    svr.Get("/init-audio", [&aidir](const httplib::Request&, httplib::Response& res) {
        namespace fs = std::filesystem;
        std::error_code ec;
        const std::vector<InitAudioEntry> files = scan_init_audio(aidir);
        std::string body = "{\"success\":true,\"files\":" + init_audio_json(files)
                         + ",\"audio_in_dir\":\"" + json_escape(fs::absolute(aidir, ec).string())
                         + "\",\"max_upload_bytes\":" + std::to_string((unsigned long long)k_max_upload_bytes) + "}";
        res.set_content(body, "application/json");
    });

    // Streamed to disk under a temp name, then renamed. Never buffered whole in memory, so an
    // oversized body is refused mid-stream rather than after the server has already allocated
    // it, and a client that disconnects halfway leaves no half-file for /init-audio to list.
    svr.Post("/init-audio/upload", [&aidir](const httplib::Request& req, httplib::Response& res,
                                            const httplib::ContentReader& content_reader) {
        namespace fs = std::filesystem;
        std::error_code ec;

        // Cheap pre-check: refuse before reading a byte when the client declares an oversized body.
        if (req.has_header("Content-Length")) {
            const auto declared = std::strtoull(req.get_header_value("Content-Length").c_str(), nullptr, 10);
            if (declared > k_max_upload_bytes + (1u << 20)) {   // + multipart framing slack
                res.status = 413;
                res.set_content("{\"success\":false,\"error\":\"upload exceeds max_upload_bytes\"}", "application/json");
                return;
            }
        }
        if (!fs::is_directory(aidir, ec)) {
            fs::create_directories(aidir, ec);
            if (ec) {
                res.status = 500;
                res.set_content("{\"success\":false,\"error\":\"cannot create audio-in dir\"}", "application/json");
                return;
            }
        }

        std::string name, reject;
        fs::path tmp, dest;
        std::ofstream ofs;
        size_t written = 0;
        bool too_large = false, write_failed = false;

        content_reader(
            [&](const httplib::FormData& file) -> bool {
                if (file.name != "file") return false;          // ignore other parts
                name = safe_upload_name(file.filename);
                if (name.empty()) {
                    reject = "filename must be a plain .wav name (got \"" + file.filename + "\")";
                    return false;
                }
                dest = fs::path(aidir) / name;
                tmp  = fs::path(aidir) / (name + ".part");
                ofs.open(tmp, std::ios::binary | std::ios::trunc);
                if (!ofs) { reject = "cannot write to audio-in dir"; return false; }
                return true;
            },
            [&](const char* chunk, size_t chunk_len) -> bool {
                if (!ofs.is_open()) return true;                // part we skipped
                if (written + chunk_len > k_max_upload_bytes) { too_large = true; return false; }
                ofs.write(chunk, (std::streamsize)chunk_len);
                if (!ofs) { write_failed = true; return false; }
                written += chunk_len;
                return true;
            });

        if (ofs.is_open()) ofs.close();
        auto discard = [&]{ if (!tmp.empty()) fs::remove(tmp, ec); };

        if (!reject.empty())   { discard(); res.status = 400; res.set_content("{\"success\":false,\"error\":\"" + json_escape(reject) + "\"}", "application/json"); return; }
        if (too_large)         { discard(); res.status = 413; res.set_content("{\"success\":false,\"error\":\"upload exceeds max_upload_bytes\"}", "application/json"); return; }
        if (write_failed)      { discard(); res.status = 500; res.set_content("{\"success\":false,\"error\":\"write failed\"}", "application/json"); return; }
        if (name.empty() || written == 0) { discard(); res.status = 400; res.set_content("{\"success\":false,\"error\":\"no file uploaded\"}", "application/json"); return; }

        fs::rename(tmp, dest, ec);
        if (ec) { discard(); res.status = 500; res.set_content("{\"success\":false,\"error\":\"cannot finalize upload\"}", "application/json"); return; }

        // Belt and braces: the name is already reduced to a basename, but confirm the file
        // really landed inside the pool before telling the caller where it is.
        const fs::path resolved = fs::weakly_canonical(dest, ec);
        const fs::path base     = fs::weakly_canonical(fs::path(aidir), ec);
        if (ec || resolved.parent_path() != base) {
            fs::remove(dest, ec);
            res.status = 400;
            res.set_content("{\"success\":false,\"error\":\"refused: resolved outside audio-in dir\"}", "application/json");
            return;
        }

        std::string body = "{\"success\":true,\"name\":\"" + json_escape(name) + "\",\"path\":\""
                         + json_escape(resolved.string()) + "\",\"bytes\":" + std::to_string((unsigned long long)written) + "}";
        res.set_content(body, "application/json");
    });

    svr.Get("/", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(embedded_web::index_html, "text/html");
    });

    svr.Get("/app.js", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(embedded_web::app_js, "application/javascript");
    });

    svr.Get("/studio.js", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(embedded_web::studio_js, "application/javascript");
    });
    svr.Get("/studio.css", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(embedded_web::studio_css, "text/css");
    });
    // Automation lanes: an experimental editor for lora_lanes (per-LoRA envelopes over a take)
    svr.Get("/lanes", [](const httplib::Request&, httplib::Response& res) {
        // under --web-dir, the page on disk, so it never pairs a stale embedded page with a fresh lanes.js
        if (!g_web_dir.empty()) {
            std::ifstream f(std::filesystem::path(g_web_dir) / "lanes.html", std::ios::binary);
            if (f) {
                res.set_content(std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()), "text/html");
                return;
            }
        }
        res.set_content(embedded_web::lanes_html, "text/html");
    });
    svr.Get("/lanes.js", [](const httplib::Request&, httplib::Response& res) {
        res.set_content(embedded_web::lanes_js, "application/javascript");
    });

    svr.Post("/loras/import", [&adir, &pdir](const httplib::Request& req, httplib::Response& res,
                                           const httplib::ContentReader& reader) {
        import_lora(req, res, reader, adir, pdir);
    });

    svr.Get("/loras", [&adir, &sldir](const httplib::Request&, httplib::Response& res) {
        std::string variant, encoding, text_encoding, ae_encoding;
        { std::lock_guard<std::mutex> lk(g_selection_mtx);
          variant = g_variant; encoding = g_encoding;
          text_encoding = g_t5_encoding; ae_encoding = g_ae_encoding; }
        sa3::ModelPaths paths;
        std::string model_error;
        const bool model_ready = sa3::ModelPaths::resolve(g_models_dir, variant, encoding,
                                                           text_encoding, ae_encoding, paths, model_error);
        const std::vector<LoraEntry> loras = scan_loras(adir, variant, model_ready ? paths.dit : "");
        const std::vector<SourceLoraEntry> source_loras = scan_source_loras(sldir);
        std::string body = "{\"success\":true,\"loras\":" + loras_json(loras)
                         + ",\"source_loras\":" + source_loras_json(source_loras)
                         + ",\"adapters_dir\":\"" + json_escape(adir)
                         + "\",\"source_loras_dir\":\"" + json_escape(sldir)
                         + "\",\"model\":\"" + json_escape(variant)
                         + "\",\"model_loaded\":" + (g_loaded.load() ? "true" : "false") + "}";
        res.set_content(body, "application/json");
    });

    svr.Get("/init-audio", [&aidir](const httplib::Request&, httplib::Response& res) {
        namespace fs = std::filesystem;
        std::vector<std::string> files;
        std::error_code ec;
        if (fs::is_directory(aidir, ec)) {
            for (const auto& e : fs::directory_iterator(aidir, ec)) {
                if (ec) break;
                if (!e.is_regular_file(ec)) continue;
                if (lower_ascii(e.path().extension().string()) != ".wav") continue;
                files.push_back(e.path().filename().string());
            }
        }
        std::string body = "{\"success\":true,\"files\":[";
        for (size_t i = 0; i < files.size(); i++) {
            if (i) body += ",";
            body += "{\"name\":\"" + json_escape(files[i]) + "\",\"path\":\"" + json_escape((fs::path(aidir) / files[i]).string()) + "\"}";
        }
        body += "],\"audio_in_dir\":\"" + json_escape(fs::absolute(fs::path(aidir)).string()) + "\"}";
        res.set_content(body, "application/json");
    });

    svr.Post("/init-audio/upload", [&aidir](const httplib::Request& req, httplib::Response& res, const httplib::ContentReader& content_reader) {
        namespace fs = std::filesystem;
        std::string filename;
        std::vector<char> data;
        bool save_ok = true;

        content_reader(
            [&](const httplib::FormData& file) -> bool {
                if (file.name == "file") {
                    filename = file.filename;
                    return true; // read the content
                }
                return false; // skip other parts
            },
            [&](const char* chunk, size_t chunk_len) -> bool {
                data.insert(data.end(), chunk, chunk + chunk_len);
                return true;
            }
        );

        if (filename.empty() || data.empty()) {
            res.status = 400;
            res.set_content("{\"success\":false,\"error\":\"no file uploaded\"}", "application/json");
            return;
        }

        std::error_code ec;
        if (!fs::is_directory(aidir, ec)) {
            fs::create_directories(aidir, ec);
            if (ec) { res.status = 500; res.set_content("{\"success\":false,\"error\":\"cannot create audio-in dir\"}", "application/json"); return; }
        }

        const fs::path dest = fs::path(aidir) / filename;
        std::ofstream ofs(dest, std::ios::binary);
        if (!ofs) {
            res.status = 500;
            res.set_content("{\"success\":false,\"error\":\"cannot write file\"}", "application/json");
            return;
        }
        ofs.write(data.data(), data.size());
        if (!ofs) {
            res.status = 500;
            res.set_content("{\"success\":false,\"error\":\"write failed\"}", "application/json");
            return;
        }

        std::string body = "{\"success\":true,\"name\":\"" + json_escape(filename) + "\",\"path\":\"" + json_escape(dest.string()) + "\"}";
        res.set_content(body, "application/json");
    });

    svr.Get("/prompts", [&pdir](const httplib::Request& req, httplib::Response& res) {
        namespace fs = std::filesystem;
        DiceMap dice;
        int version = 1;
        load_dice_file(fs::path(pdir) / "defaults.json", dice, &version);
        if (dice.empty()) {
            dice["generic"] = {};
            dice["instrumental"] = {};
            dice["drums"] = {};
        }

        const std::vector<std::string> selected = selected_lora_prompt_names(req);
        std::vector<std::string> missing;
        std::set<std::string> replaced;

        for (const std::string& name : selected) {
            DiceMap lora_dice;
            if (!load_dice_file(fs::path(pdir) / (name + ".json"), lora_dice)) {
                missing.push_back(name);
                continue;
            }

            for (const auto& kv : lora_dice) {
                if (!replaced.count(kv.first)) {
                    dice[kv.first].clear();
                    replaced.insert(kv.first);
                }
                std::set<std::string> seen;
                for (const auto& existing : dice[kv.first]) seen.insert(lower_ascii(existing));
                for (const auto& prompt : kv.second) add_unique_prompt(dice[kv.first], seen, prompt);
            }
        }

        std::string body = "{\"success\":true,\"loras\":" + json_string_array(selected)
                         + ",\"missing_loras\":" + json_string_array(missing)
                         + ",\"available_loras\":" + json_string_array(prompt_pool_names(pdir))
                         + ",\"prompts\":{\"version\":" + std::to_string(version)
                         + ",\"dice\":" + dice_json(dice)
                         + ",\"source\":{\"generic\":\""
                         + json_escape(fs::exists(fs::path(pdir) / "defaults.json") ? "defaults.json" : "empty")
                         + "\"}}}";
        res.set_content(body, "application/json");
    });

    svr.Post("/unload", [](const httplib::Request&, httplib::Response& res) {
        LifecycleOperation operation;
        if (!operation.entered) { lifecycle_busy(res); return; }
        std::lock_guard<std::mutex> lk(g_mtx);
        unload_pipeline();   // Pipeline dtor frees nets + backend (full VRAM release)
        res.set_content("{\"success\":true,\"status\":\"unloaded\",\"loaded\":false}", "application/json");
    });

    // POST /tokenize {text}: how many tokens the text encoder gets, and how many it reads. Loads only the vocabulary.
    svr.Post("/tokenize", [](const httplib::Request& req, httplib::Response& res) {
        auto fail = [&res](int status, const std::string& why) { res.status = status; res.set_content(json_err(why), "application/json"); };
        std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc(yyjson_read(req.body.c_str(), req.body.size(), 0), &yyjson_doc_free);
        yyjson_val* text = doc ? yyjson_obj_get(yyjson_doc_get_root(doc.get()), "text") : nullptr;
        if (!yyjson_is_str(text)) return fail(400, "text must be a string");
        static std::mutex mtx;
        static std::string loaded;
        static sa3::Tokenizer tok;
        static int max_length = 0;
        std::lock_guard<std::mutex> lk(mtx);
        sa3::ModelPaths paths;
        std::string err;
        bool ok;
        {
            std::lock_guard<std::mutex> selection_lk(g_selection_mtx);
            ok = sa3::ModelPaths::resolve(g_models_dir, g_variant, g_encoding, g_t5_encoding, g_ae_encoding, paths, err, g_dit_override);
        }
        if (!ok) return fail(409, err);
        try {
            if (loaded != paths.tok + "|" + paths.t5) {
                gguf_init_params params = {/*no_alloc=*/true, /*ctx=*/nullptr};
                std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(gguf_init_from_file(paths.t5.c_str(), params), &gguf_free);
                const int64_t key = meta ? gguf_find_key(meta.get(), "t5g.max_length") : -1;
                if (key < 0) return fail(500, "the text encoder file does not say its length limit");
                max_length = (int)gguf_get_val_u32(meta.get(), key);
                tok = sa3::Tokenizer::load(paths.tok.c_str());
                loaded = paths.tok + "|" + paths.t5;
            }
            const size_t n = tok.encode(yyjson_get_str(text)).size();
            res.set_content("{\"tokens\":" + std::to_string(n) + ",\"max_tokens\":" + std::to_string(max_length) + "}", "application/json");
        } catch (const std::exception& e) { fail(500, e.what()); }
    });

    // POST /generate: parse + validate on the request thread, then run the generation on a background
    // thread and return {session_id} immediately. The client polls /poll_status/<session_id>.
    svr.Post("/generate", [&adir](const httplib::Request& req, httplib::Response& res) {
        yyjson_doc* doc = yyjson_read(req.body.c_str(), req.body.size(), 0);
        if (!doc) { res.status = 400; res.set_content(json_err("invalid json"), "application/json"); return; }
        yyjson_val* root = yyjson_doc_get_root(doc);

        sa3::GenParams params;
        uint64_t seed_resolved = 0;
        std::string perr;
        if (!parse_generate_request(root, adir, params, seed_resolved, perr)) {
            yyjson_doc_free(doc);
            res.status = 400; res.set_content(json_err(perr), "application/json"); return;
        }
        ForgeJob forge;
        const bool names_ok = parse_work_files(root, params, forge, perr);
        yyjson_doc_free(doc);
        if (!names_ok) { res.status = 400; res.set_content(json_err(perr), "application/json"); return; }

        const std::string sid = queue_generation(std::move(params), seed_resolved, perr, std::move(forge));
        if (sid.empty()) { res.status = 409; res.set_content(json_err(perr), "application/json"); return; }
        res.set_content("{\"success\":true,\"session_id\":\"" + sid + "\",\"seed\":" + std::to_string(seed_resolved) + "}", "application/json");
    });

    // POST /decode {latent, audio_out} and /encode {audio, latent_out, sample_rate}: the autoencoder alone,
    // files in the work folder. Queued and polled like a render.
    auto codec_route = [](ForgeJob::Kind kind) {
        return [kind](const httplib::Request& req, httplib::Response& res) {
            const bool dec = kind == ForgeJob::Decode;
            auto fail = [&res](int status, const std::string& why) { res.status = status; res.set_content(json_err(why), "application/json"); };
            std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc(
                yyjson_read(req.body.c_str(), req.body.size(), 0), &yyjson_doc_free);
            yyjson_val* root = doc ? yyjson_doc_get_root(doc.get()) : nullptr;
            if (!root || !yyjson_is_obj(root)) return fail(400, "JSON object required");

            ForgeJob forge;
            forge.kind = kind;
            std::string in_name, err;
            const bool names_ok = work_name(root, dec ? "latent" : "audio", forge.in_path, in_name, err) &&
                (dec ? work_name(root, "audio_out", forge.audio_path, forge.audio_name, err)
                     : work_name(root, "latent_out", forge.latent_path, forge.latent_name, err));
            if (!names_ok) return fail(400, err);
            if (g_work_dir.empty()) return fail(400, "work files need the server to be started with --work-dir");
            if (in_name.empty() || (dec ? forge.audio_name : forge.latent_name).empty())
                return fail(400, dec ? "latent and audio_out are required" : "audio and latent_out are required");
            if (sa3::same_work_file(in_name, dec ? forge.audio_name : forge.latent_name))
                return fail(400, "the output would overwrite the input");
            std::error_code ec;
            if (!std::filesystem::is_regular_file(forge.in_path, ec)) return fail(400, "no such file: " + in_name);

            auto I = [root](const char* k, int d) { yyjson_val* v = yyjson_obj_get(root, k); return v && yyjson_is_int(v) ? (int)yyjson_get_int(v) : d; };
            sa3::GenParams params;
            params.steps = 1;
            params.frames = 0;
            params.decode_chunk_size = I("decode_chunk_size", 128);
            params.decode_overlap    = I("decode_overlap", 32);
            params.encode_chunk_size = I("encode_chunk_size", 128);
            params.encode_overlap    = I("encode_overlap", 32);
            yyjson_val* keep = yyjson_obj_get(root, "keep_models");
            params.keep_models = keep && yyjson_is_true(keep);
            forge.sample_rate = I("sample_rate", 44100);

            const std::string sid = queue_generation(std::move(params), 0, err, std::move(forge));
            if (sid.empty()) return fail(409, err);
            res.set_content("{\"success\":true,\"session_id\":\"" + sid + "\"}", "application/json");
        };
    };
    svr.Post("/decode", codec_route(ForgeJob::Decode));
    svr.Post("/encode", codec_route(ForgeJob::Encode));

    // POST /encode_prompt {prompt or cond_sample, cond_out}: the text encoder alone. Queued and polled like a render.
    svr.Post("/encode_prompt", [](const httplib::Request& req, httplib::Response& res) {
        auto fail = [&res](int status, const std::string& why) { res.status = status; res.set_content(json_err(why), "application/json"); };
        std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc(yyjson_read(req.body.c_str(), req.body.size(), 0), &yyjson_doc_free);
        yyjson_val* root = doc ? yyjson_doc_get_root(doc.get()) : nullptr;
        yyjson_val* prompt = yyjson_obj_get(root, "prompt");
        ForgeJob forge;
        forge.kind = ForgeJob::EncodePrompt;
        std::string err;
        const uint64_t seed = sa3::pick_seed(-1);
        if (!parse_cond_sample(root, seed, forge.sample, err)) return fail(400, err);
        if (forge.sample ? prompt != nullptr : !yyjson_is_str(prompt))
            return fail(400, forge.sample ? "give prompt or cond_sample, not both" : "prompt must be a string");
        if (!work_name(root, "cond_out", forge.cond_path, forge.cond_name, err)) return fail(400, err);
        if (forge.cond_name.empty()) return fail(400, "cond_out is required");
        sa3::GenParams params;
        if (!forge.sample) params.prompt = yyjson_get_str(prompt);
        params.steps = 1;
        params.frames = 0;
        params.keep_models = yyjson_is_true(yyjson_obj_get(root, "keep_models"));
        const std::string sid = queue_generation(std::move(params), 0, err, std::move(forge));
        if (sid.empty()) return fail(409, err);
        res.set_content("{\"success\":true,\"session_id\":\"" + sid + "\"}", "application/json");
    });

    // POST /generate/loop: Gary-compatible loop mode. The model gets a short padded generation canvas,
    // then the result is trimmed to the exact requested bar length.
    svr.Post("/generate/loop", [&adir](const httplib::Request& req, httplib::Response& res) {
        yyjson_doc* doc = yyjson_read(req.body.c_str(), req.body.size(), 0);
        if (!doc) { res.status = 400; res.set_content(json_err("invalid json"), "application/json"); return; }
        yyjson_val* root = yyjson_doc_get_root(doc);
        auto I = [&](const char* k, int d) {
            yyjson_val* v = yyjson_obj_get(root, k);
            if (v && yyjson_is_int(v)) return (int)yyjson_get_int(v);
            if (v && yyjson_is_num(v)) return (int)yyjson_get_num(v);
            return d;
        };

        sa3::GenParams params;
        uint64_t seed_resolved = 0;
        std::string perr;
        if (!parse_generate_request(root, adir, params, seed_resolved, perr)) {
            yyjson_doc_free(doc);
            res.status = 400; res.set_content(json_err(perr), "application/json"); return;
        }

        ForgeJob forge;
        if (!parse_work_files(root, params, forge, perr)) {
            yyjson_doc_free(doc);
            res.status = 400; res.set_content(json_err(perr), "application/json"); return;
        }

        float bpm = 0.0f;
        if (yyjson_val* bv = yyjson_obj_get(root, "bpm")) {
            if (yyjson_is_num(bv)) bpm = (float)yyjson_get_num(bv);
            else if (yyjson_is_str(bv)) sa3::parse_float_text(yyjson_get_str(bv), bpm);
        }
        if (bpm <= 0.0f) bpm = extract_bpm_from_prompt(params.prompt);

        const int bars = I("bars", env_int("SA3_DEFAULT_LOOP_BARS", 8));
        yyjson_doc_free(doc);

        if (bpm <= 0.0f) {
            res.status = 400; res.set_content(json_err("BPM required in prompt or bpm field"), "application/json"); return;
        }
        if (!valid_loop_bars(bars)) {
            res.status = 400; res.set_content(json_err("bars must be one of [4, 8, 16, 32]"), "application/json"); return;
        }

        const double seconds_per_bar = (60.0 / (double)bpm) * 4.0;
        const double loop_duration = seconds_per_bar * (double)bars;
        const double gen_duration = loop_duration + env_double("SA3_LOOP_PAD_SECONDS", 2.0);
        const double max_duration = env_double("SA3_MAX_DURATION", 300.0);
        if (gen_duration > max_duration) {
            res.status = 400;
            res.set_content(json_err(std::to_string(bars) + " bars at " + json_num(bpm) + " bpm exceeds max " + json_num(max_duration) + "s with pad"), "application/json");
            return;
        }

        int target_samples = 0;
        int gen_samples = 0;
        if (!duration_to_target_samples(loop_duration, target_samples) ||
            !duration_to_target_samples(gen_duration, gen_samples)) {
            res.status = 400;
            res.set_content(json_err("loop duration is out of range"), "application/json");
            return;
        }
        params.frames = frames_for_target_samples(gen_samples);
        params.target_n_samp = target_samples;
        params.duration_padding_sec = 0.0f;

        const std::string sid = queue_generation(std::move(params), seed_resolved, perr, std::move(forge));
        if (sid.empty()) { res.status = 409; res.set_content(json_err(perr), "application/json"); return; }
        std::string body = "{\"success\":true,\"session_id\":\"" + sid + "\",\"seed\":" + std::to_string(seed_resolved);
        body += ",\"bpm\":" + json_num(bpm);
        body += ",\"bars\":" + std::to_string(bars);
        body += ",\"seconds_per_bar\":" + json_num(seconds_per_bar);
        body += ",\"loop_duration\":" + json_num(loop_duration);
        body += ",\"gen_duration\":" + json_num(gen_duration);
        body += ",\"target_samples\":" + std::to_string(target_samples) + "}";
        res.set_content(body, "application/json");
    });

    // GET /poll_status/<session_id>: progress + (on completion) the base64 wav. Matches gary4local.
    svr.Get(R"(/poll_status/(.+))", [](const httplib::Request& req, httplib::Response& res) {
        const std::string sid = req.matches[1];
        const bool consume = req.has_param("consume") && req.get_param_value("consume") != "0";

        std::string status;
        int progress = 0, step = 0, total_steps = 0;
        int prefix_latent_tokens = 0, latent_sample_size = 0;
        float conditioning_seconds_total = 0.0f;
        int conditioning_latent_frames = 0;
        std::string sampler;
        uint64_t seed = 0;
        std::string audio_b64, audio_file, latent_file, cond_file, sample_json;
        std::string loudness_json;
        std::string splice_json;
        std::string error;
        {
            std::lock_guard<std::mutex> lk(jobs_mtx);
            jobs_prune();
            auto it = jobs.find(sid);
            if (it == jobs.end()) {
                res.status = 404;
                res.set_content("{\"success\":false,\"error\":\"unknown session: " + json_escape(sid) + "\"}", "application/json");
                return;
            }

            Job& j = it->second;
            status = j.status;
            progress = j.progress;
            step = j.step;
            total_steps = j.total_steps;
            seed = j.seed;
            error = j.error;
            audio_file = j.audio_file;
            latent_file = j.latent_file;
            cond_file = j.cond_file;
            sample_json = j.sample_json;
            loudness_json = j.loudness_json;
            splice_json = j.splice_json;
            prefix_latent_tokens = j.prefix_latent_tokens;
            latent_sample_size = j.latent_sample_size;
            conditioning_seconds_total = j.conditioning_seconds_total;
            conditioning_latent_frames = j.conditioning_latent_frames;
            sampler = j.sampler;

            if (j.status == "completed") {
                if (consume) {
                    audio_b64.swap(j.audio_b64);
                    loudness_json.swap(j.loudness_json);
                    splice_json.swap(j.splice_json);
                    jobs.erase(it);
                } else {
                    audio_b64 = j.audio_b64;
                }
            }
        }

        const bool in_prog = status == "queued" || status == "generating" || status == "encoding" || status == "decoding" || status == "finalizing";
        std::string qs = status == "queued"
            ? "{\"status\":\"queued\",\"position\":1,\"total_queued\":1,\"message\":\"queued locally\",\"estimated_seconds\":5}"
            : in_prog ? "{\"status\":\"ready\"}" : "{}";
        std::string body = "{";
        body += "\"success\":" + std::string(status == "failed" ? "false" : "true") + ",";
        body += "\"generation_in_progress\":" + std::string(in_prog ? "true" : "false") + ",";
        body += "\"transform_in_progress\":false,";
        body += "\"progress\":" + std::to_string(progress) + ",";
        body += "\"step\":" + std::to_string(step) + ",";
        body += "\"total_steps\":" + std::to_string(total_steps) + ",";
        body += "\"status\":\"" + status + "\",";
        body += "\"queue_status\":" + qs;
        if (status == "completed" && !audio_file.empty())
            body += ",\"audio_file\":\"" + json_escape(audio_file) + "\"";
        if (status == "completed" && !latent_file.empty())
            body += ",\"latent_file\":\"" + json_escape(latent_file) + "\"";
        if (status == "completed" && !cond_file.empty())
            body += ",\"cond_file\":\"" + json_escape(cond_file) + "\"";
        if (status == "completed" && !sample_json.empty())
            body += ",\"cond_sample\":" + sample_json;
        if (status == "completed")
            body += (audio_file.empty() && !audio_b64.empty() ? ",\"audio_data\":\"" + audio_b64 + "\"" : std::string()) +
                    ",\"meta\":{\"seed\":" + std::to_string(seed) +
                    ",\"loudness\":" + (loudness_json.empty() ? "{}" : loudness_json) +
                    ",\"splice\":" + (splice_json.empty() ? "{}" : splice_json) +
                    ",\"prefix_latent_tokens\":" + std::to_string(prefix_latent_tokens) +
                    ",\"latent_sample_size\":" + std::to_string(latent_sample_size) +
                    ",\"conditioning_seconds_total\":" + json_num(conditioning_seconds_total) +
                    ",\"conditioning_latent_frames\":" + std::to_string(conditioning_latent_frames) +
                    ",\"sampler\":\"" + sampler + "\"}";
        if (status == "failed")
            body += ",\"error\":\"" + json_escape(error) + "\"";
        body += "}";
        res.set_content(body, "application/json");
    });

    fprintf(stderr, "[sa3-server] http://%s:%d  model=%s/%s  t5=%s  models=%s  adapters=%s  source_loras=%s  prompts=%s  audio_in=%s  web=%s  (async /poll_status; frugal default)\n",
            host.c_str(), port, g_variant.c_str(), g_encoding.c_str(),
            g_t5_encoding.empty() ? "auto" : g_t5_encoding.c_str(),
            g_models_dir.c_str(), adir.c_str(), sldir.c_str(), pdir.c_str(), aidir.c_str(),
            g_web_dir.empty() ? "(none)" : g_web_dir.c_str());
    if (g_rng == "torch-cuda")
        fprintf(stderr, "[sa3-server] default noise: torch-cuda, grid cap %u\n", g_rng_cuda_blocks);
    else
        fprintf(stderr, "[sa3-server] default noise: %s\n", g_rng.c_str());
    if (!svr.listen(host.c_str(), port)) {
        fprintf(stderr, "[sa3-server] failed to bind %s:%d\n", host.c_str(), port);
        return 1;
    }
    return 0;
}

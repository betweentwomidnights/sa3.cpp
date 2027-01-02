# sa3-server — HTTP over the pipeline

a small local HTTP server that wraps the same generation pipeline the CLI uses. Built by any of the
`build` scripts (it's a normal target). It's a **proof of concept that mirrors gary4local's async job
model** — `POST /generate` returns a `session_id` immediately and the client polls `/poll_status/<id>`
for progress and, on completion, the base64 audio. That makes it a drop-in for a gary4juce-style client
(SA3 on `:8006`). The reusable primitives live in the pipeline (`src/sa3_pipeline.h`, incl.
`GenParams::on_progress`); a synchronous or SSE transport is left to real apps.

Open `http://127.0.0.1:8006/` for the browser studio. Its Studio, LoRA training,
Models, and Settings views share one page; switching views keeps the training view
mounted. On Windows, `studio.cmd` starts both services from one terminal and serves
Training through `/training/` on the Studio URL. The training server still listens
locally on its own port and works directly at `http://127.0.0.1:8016/`.
The interfaces originated with [pillopaus-project](https://github.com/pillopaus-project/sa3.cpp).

The inference page is served from `web/index.html`, `web/app.js`, `web/studio.js`,
and `web/studio.css`; those files
are embedded into `src/embedded_web.h` for release builds. After editing the
web assets, run `python tools/gen_embedded_web.py` to refresh the header.
`python tools/gen_embedded_web.py --check` verifies it without writing, and
CTest runs that check when Python is available.
The training page is generated separately with `python tools/gen_embedded_train_web.py`.

Studio displays each generated take as a waveform with one playback transport. Click
to seek, use the crop icon and handles to select a range, or upload a WAV with the icon
on the waveform or Explorer drag and drop. Create, Continue, and Transform use focused
dialogs. Create includes a loop toggle; Create and Continue offer **Ends here** (no
duration padding) and **Keeps going** (six seconds of padding). CFG and distribution
shift controls live in each dialog's Advanced section. Transform strength and optional
inpaint range live in Transform. Settings keeps model residency and audio processing.
The browser remembers render controls, creative LoRAs and strengths, and Settings
choices across dialog closes and page reloads on the same Studio URL. Create and
Continue keep separate durations and ending choices; Continue initially adds 30
seconds. Transform length follows the selected audio, and remembered inpaint ranges
are clamped to fit it. Prompt and sampling controls remain shared between operations.
The Models view lists installed Stable Audio 3 variants and DiT tiers, downloads
published inference weight sets into `--models-dir`, and selects compatible decoder
corrections. Decoder corrections apply to every render for their selected model family
and can stack with creative LoRAs, which are selected with strength sliders in the
render dialogs. The published SAME-L decoder correction can be downloaded and converted
to GGUF in the Models view. Training base weights and Stable Audio Tools models still
use the command-line downloader.

## Run

```bash
./build/bin/Release/sa3-server.exe --model medium --encoding f16 --port 8006
# args: --host (default 127.0.0.1) --port (8006) --model <variant> --encoding f16|f32|q8_0|q5_k_m|q4_k_m
#       --t5-encoding f16|f32|q8_0 — text-encoder precision, resolved apart from --encoding;
#         default auto (prefers F16). a quantized DiT with an F16 encoder is the combination
#         worth having on a small box. see docs/DISTRIBUTION.md
#       --models-dir DIR (or SA3_MODELS_DIR) --adapters-dir DIR (or SA3_ADAPTERS_DIR)
#       --threads N (or SA3_THREADS, CPU backend only)
#       --prompts-dir DIR (or SA3_PROMPTS_DIR)
#       --source-loras-dir DIR (or SA3_SOURCE_LORAS_DIR)
#       --web-dir DIR (or SA3_WEB_DIR) — override the embedded inference assets
#       --audio-in-dir DIR (or SA3_AUDIO_IN_DIR) — init-audio pool for browser clients
```

On Windows, after `.\build.cmd cuda`, start the complete browser studio with one command. The training companion starts in the background and stops when the foreground inference server exits. Open the printed URL; the browser needs only the inference port:

```powershell
.\studio.cmd
# optional: .\studio.cmd -Port 8046 -TrainPort 8047 -Model small-sfx -Encoding q4_k_m
```

The dataset folder icon in Training opens a native Windows folder picker and fills in the local path. You can still type a path. For inference only, `server.cmd` keeps the server in the terminal and accepts server arguments:

```powershell
.\server.cmd                       # or: .\server.cmd --model small-music --port 9000
```

Both services can also run independently: start `sa3-server` or `server.cmd` for inference, or start `sa3-train-web` for training. To connect separately started processes behind one browser URL, give `sa3-server` `--train-port <training-port>`.

it binds to `127.0.0.1` by default (local only). The model loads lazily on the first `/generate`.

## endpoints

| method | path | body / result |
|---|---|---|
| `GET`  | `/loras`    | `{success, loras:[{index,name,path,target,base_model}], adapters_dir, model_loaded}` |
| `POST` | `/loras/import?name=billie` | multipart `file` (GGUF, max 256 MiB) and optional `prompts` (dice JSON, max 1 MiB) → `{success,name,target,base_model,prompt_count}` |
| `GET`  | `/prompts`  | prompt dice pools, optionally blended with `?lora=name` or `?lora=a,b` |
| `GET`  | `/health`   | `{status, model, encoding, t5_encoding, loaded}` (does not wait for generation) |
| `POST` | `/generate` | JSON request (below) → **`{success, session_id, seed}`** immediately; generation runs in the background |
| `POST` | `/generate/loop` | same request plus `bpm`/prompt BPM and `bars` for exact-length loop generation |
| `GET`  | `/poll_status/<session_id>` | `{success, generation_in_progress, progress, step, total_steps, status, queue_status, ...}`; on `status:"completed"` also `audio_data` (base64 wav) + `meta:{seed}` |
| `POST` | `/encode_prompt` | `{prompt, cond_out}` → a prompt's conditioning as a file, see [`cond_in`](#saved-conditioning-cond_out-cond_in); also takes [`cond_sample`](#sampled-conditioning-cond_sample) |
| `POST` | `/tokenize` | `{text}` → `{tokens, max_tokens}`: a prompt's length and how much of it is read |
| `POST` | `/unload`   | frees the model (full VRAM release) → `{status:"unloaded"}` |
| `GET`  | `/init-audio` | `{success, files:[{name,path,bytes}], audio_in_dir, max_upload_bytes}` — the init-audio pool |
| `POST` | `/init-audio/upload` | multipart `file=` → `{success, name, path, bytes}`; the returned `path` is what you pass as `init_path` |
| `GET` | `/models/catalog` | installed Stable Audio 3 inference variants and DiT tiers, active selection, models folder |
| `POST` | `/models/select` | `{variant, encoding}` → switch the inference model after current jobs finish |
| `POST` | `/models/download` | `{variant, encoding}` → `{id}`; download one published inference weight set |
| `POST` | `/models/decoder/download` | `{}` → `{id}`; download and convert the published SAME-L decoder correction |
| `GET` | `/models/download/<id>` | `{status, message, done, total, current_file}` for the active download |

`status` runs `queued → generating → encoding → completed` (or `failed`); `progress` is `0..100`
(sampling `0→90`, decode `→100`). poll until `status == "completed"`, then base64-decode `audio_data`.
Finished jobs are pruned after 10 min. clients can poll `/poll_status/<id>?consume=1` to return the
completed audio once and immediately remove that job from server memory. completed jobs include
`meta.loudness` with the decoded peak, final peak, peak-normalize gain, and limiter fraction.
`/health` also reports the current `loudness_defaults`.

**`/generate` request:**
```json
{
  "prompt": "breakcore 140bpm",
  "duration": 12,
  "steps": 8,
  "seed": -1,                      // default: random; use any non-negative value to reproduce a run
  "rng": "torch-cuda",             // default: the noise stable_audio_3 draws on a CUDA GPU for this seed; "mt19937": sa3.cpp's older noise
  "rng_cuda_blocks": 288,          // torch-cuda: that GPU's grid cap (see "seeds" below); default the DGX Spark's, 0 = uncapped
  "loras": [{"name": "kev", "strength": 1.0}, {"name": "keygen", "strength": 0.8}],
  "keep_models": false,          // default: frugal (free after each gen, reload next) — vst/daw-safe

  // schedule headroom (text2music). default 6.0 leaves room so the model doesn't "end" the piece
  // (full-energy tail -> good for continuation/looping); 0 lets it end (fade/silence tail):
  "duration_padding_sec": 6.0,

  // classifier-free guidance (all inert at cfg_scale=1.0, which is a single conditioned pass):
  "cfg_scale": 1.0,              // >1 or <1 runs an extra unconditioned pass per step and guides
  "negative_prompt": "low quality",
  "cfg_rescale": 0.0,           // rescale guided output toward the conditioned std (scale_phi)
  "cfg_interval_min": 0.0,      // apply CFG only when the step t is within [min, max]
  "cfg_interval_max": 1.0,
  "apg_scale": 1.0,             // 1.0 = full APG (orthogonal), 0.0 = vanilla CFG, else blend
  "cfg_norm_threshold": 0.0,    // >0 clamps the guidance-delta L2 norm

  // "auto" (default) is the loaded model's own: "pingpong" for the distilled models, "euler" for a
  // base model. "dpmpp" is also accepted, and any other value is a 400. Asking for "pingpong" on a
  // base model fails the job. meta.sampler reports the one that ran:
  "sampler": "auto",

  // sampling-schedule distribution shift (optional) — mirrors the official SA3 gradio selector.
  // default "LogSNR" reproduces the prior schedule exactly. dist_shift_params overrides the 4
  // per-type params (meaning depends on type); omit it to use that type's defaults:
  "dist_shift": "LogSNR",        // "LogSNR" | "Flux" | "Full" | "None"
  "dist_shift_params": [2000, -6.2, 0.0, 2.0],  // LogSNR:(anchor_length,anchor_logsnr,rate,logsnr_end)
                                                //  Flux:(min_len,max_len,alpha_min,alpha_max)
                                                //  Full:(base_shift,max_shift,min_len,max_len)

  // audio2audio / inpaint (optional) — init_path is a LOCAL wav (the server is localhost):
  "init_path": "in.wav",         // audio2audio source; output length follows it
  "init_noise_level": 0.5,       // a2a strength (sigma_max); 1.0 == text2music
  "inpaint_start": 4.0,          // continuation/inpaint: regenerate [start,end] seconds, keep the rest
  "inpaint_end": 30.0,           // also the total output duration (a short clip can extend)

  // optional SAME-L autoencoder tiling for long DAW selections; 0 = monolithic
  "encode_chunk_size": 128,
  "encode_overlap": 32,
  "decode_chunk_size": 128,
  "decode_overlap": 32,

  // loudness safety (optional). defaults mirror gary4local:
  "peak_normalize_db": 2.0,       // null/off/false disables peak normalization
  "limiter_ceiling_db": -0.3,     // null/off/false disables limiter; positive dB also disables
  "limiter_knee": 0.8,

  // latent experiments (optional; normally leave these alone):
  "latent_rescale": 1.0,
  "latent_shift": 0.0,
  "latent_target_std": null,
  "latent_adapt_min": 0.9,
  "latent_adapt_max": 1.0
}
```

`prompt` may be an empty string for unprompted or LoRA-only generations.
HTTP uses `duration` in seconds. `frames` remains a CLI/internal knob, and `seconds` is intentionally
not accepted so this stays aligned with the Python service.

`POST /generate/loop` accepts the same fields, plus optional `"bpm"` and `"bars"`. If `bpm` is omitted,
the server tries to read it from the prompt, e.g. `"breakcore 170bpm"`. `bars` must be `4`, `8`, `16`,
or `32`. The server generates a padded canvas (`SA3_LOOP_PAD_SECONDS`, default `2.0`) and trims the
returned WAV to the exact loop length.

`init_path` WAVs are decoded from common PCM/float formats and resampled to SA3's 44.1 kHz internal
rate before audio2audio/inpaint processing. Chunked encode/decode is only used by SAME-L; SAME-S stays
monolithic because its internal block structure is already chunked.

lora `name` resolves to `<adapters-dir>/lora-<name>-*.gguf`; a full `"path"` also works. Set
`keep_models: true` to keep the model resident between requests (lower latency, more VRAM); the server
accounts for changes in adapter paths, strengths, and filters when reusing the DiT.

## latents, conditioning and float audio (`--work-dir`)

Start the server with `--work-dir DIR` to move latents, conditioning and float audio through files, for a host that
edits them itself. Requests name files **inside** that folder (`[A-Za-z0-9._-]`, not starting or
ending with `.`), never paths: the server listens on localhost, where any open web page can send it a POST.
Without `--work-dir` these fields and routes answer 400.

- Latent: `.npy`, shape `(256, frames)`, float32 (float16 accepted on input), the layout
  `stable_audio_3` uses. It is the sampled latent, before latent loudness processing.
- Conditioning: `.npy`, shape `(256, 768)`, float32 (float16 accepted on input).
- Audio: `.npy`, shape `(channels, samples)`, float32 at 44.1 kHz.

| method | path | body / result |
|---|---|---|
| `POST` | `/generate`, `/generate/loop` | as above, plus optional `latent_out`, `audio_out`. With `audio_out` the completed poll carries `audio_file` and no `audio_data` |
| `POST` | `/decode` | `{latent, audio_out, decode_chunk_size=128, decode_overlap=32, keep_models=false}` |
| `POST` | `/encode` | `{audio, latent_out, sample_rate=44100, encode_chunk_size=128, encode_overlap=32, keep_models=false}` |

`/decode` and `/encode` use only the autoencoder, apply no LoRAs and no loudness processing, and are polled like a
render. A file with the wrong shape or a NaN fails the job and writes nothing, and so does one longer than
`SA3_MAX_DURATION` (300 s) plus 60 s of headroom.

## starting from a latent (`latent_in`)

`/generate` and `/generate/loop` can start from a latent in the work folder. The length and conditioning are those of a text render
(`duration`, `duration_padding_sec`, `conditioning_seconds_total`); a shorter latent is
continued with encoded silence, as audio2audio pads its source, and a longer one is cropped.

- `latent_in` alone re-noises it to `init_noise_level`.
- `regenerate: [[from, to), ...]` inpaints those latent frames (one is 4096 samples) and conditions on the rest.
- `hold_depth: [...]`, one value from 0 to 1 per canvas frame, releases frames one by one while re-noising: a frame
  follows its source until the noise level has fallen to its depth. `latent_sample_size` in the poll reply is the
  number of canvas frames.
- `sigmas: [...]`, `steps` + 1 values that never rise and end at 0, replaces the noise schedule. It must start at 1,
  or at `init_noise_level` when re-noising. It works for plain renders too.
- `decode: false` stops at the latent; `latent_out` is then required.

Fields that contradict each other are refused. So is an output with the name of its input, whatever the case.

## strength curve (`strength_curve`)

How much of a source each moment keeps, as `[seconds, strength]` points on `/generate` or `/generate/loop`. The source is
`init_path` or `latent_in`.

```json
{"prompt": "warm piano", "init_path": "in.wav", "strength_curve": [[0, 0], [4, 0], [6, 1], [10, 1], [10, 0.3]]}
```

| strength | what happens there |
|---|---|
| 0 | the source is kept: its latent frames exactly, and with `init_path` its audio too (before loudness safety), faded over 150 ms inside the kept part |
| between | the source is changed, more the higher the strength |
| 1 | regenerated, as `inpaint_start`/`inpaint_end` and `regenerate` do |

- The curve is linear between points and flat before the first and after the last. Two points at the same time are a
  jump. A jump between very different strengths can be heard as a seam; a ramp avoids it.
- In between, a frame follows the source for the first steps and is free for the rest. On the default 8 steps, 0.2,
  0.4, 0.6 and 0.8 free the last 1, 2, 3 and 4, and just under 1 frees 5.
- With `init_path` the output is as long as the source. A strength above 0 past its end continues it up to there.
  With `latent_in` the length comes from the request, as always.
- It takes the place of `inpaint_start`, `inpaint_end`, `fixed_prefix`, `regenerate` and `hold_depth`, which are refused
  next to it, and of `init_noise_level`, which is ignored. `sigmas` must start at 1.
- `splice_source: false` leaves the kept audio as decoded.

`capabilities.strength_curve` advertises this. The CLI has `--strength-curve 0:0,4:0,6:1`. The strength scale comes from
[AI_Audio](https://github.com/aiXander/AI_Audio).

## saved conditioning (`cond_out`, `cond_in`)

What the DiT gets from a prompt is a table of 256 text tokens by 768 values. `cond_out` on `/generate` or
`/generate/loop` saves the one a render used (`cond_file` in the poll reply), and `cond_in` renders from such a file
in place of `prompt`, which must then be empty. In float32 the result is identical to the prompt's; float16 is close
but not identical.

- Positions past the end of the prompt hold the model's padding vector. It differs between variants, so a file made
  with one variant works on another but does not match the prompt there exactly.
- The duration is not in the file: it is conditioned on from the request, as always.
- A lane in [`lora_lanes`](#lora-automation-lanes-lora_lanes-lora_envelope) takes its own `cond_in` in place of its
  `prompt`, so a take can move from one saved file to another.
- The file need not come from a prompt: an edited, mixed or sampled table works the same way.
- The negative prompt stays text.
- A render that needs no other text does not load the text encoder.

`POST /encode_prompt` with `{prompt, cond_out, keep_models=false}` makes the file without rendering. It is polled like
a render. `capabilities.cond_files` advertises all of this.

## sampled conditioning (`cond_sample`)

Renders without a prompt: `cond_sample` on `/generate` or `/generate/loop` makes new conditioning out of a pool of
prompts. It takes the place of `prompt` and `cond_in`, and needs no `--work-dir`.

```json
{"duration": 20, "cond_sample": {"pool": "kev", "sampler": "cross", "seed": 11}}
```

| field | meaning |
|---|---|
| `prompts` | the pool as an array of strings, used as they are. A body over 8 KB needs `Content-Type: application/json` |
| `pool` | a name from `GET /prompts` (a LoRA's prompts, or `defaults`), or an array of them; added to `prompts` |
| `bucket` | take only this bucket of `pool`, such as `drums`, or an array of them; default all |
| `sampler` | `cross` (default) deals the real tokens of a few prompts from the pool into one; `bag` makes new tokens with the mean and spread of every token in the pool |
| `seed` | the draw, separate from the noise; default the render's `seed`, negative for random |
| `tokens` | how many to make, 1 to 256; default the length of a random prompt in the pool, so a pool of short tags gives short draws |
| `sources` | `cross`: how many prompts to draw from; default 3. Each gives at least one token |
| `temperature` | `bag`: 0 is the pool's mean token, 1 (default) its own spread, more goes further out |

- The poll reply has `cond_sample: {sampler, seed, tokens, sources}`; `sources` are the prompts `cross` used.
- The same pool, in the same order, and the same fields give the same draw, whatever the render's `seed`.
- `cond_out` keeps a draw. `POST /encode_prompt` with `{cond_sample, cond_out}` makes the file without rendering, for
  use in `cond_in` or a lane.
- `cross` encodes only the prompts it uses. `bag` encodes the whole pool (at most 512 prompts) the first time; the
  server keeps the result until a request uses another pool.

`capabilities.cond_sample` advertises this. The samplers come from
[AI_Audio](https://github.com/aiXander/AI_Audio)'s promptless mode; its seeds give other draws.

## padding mask (`padding_mask`)

`padding_mask: true` leaves the padded frames at the end of the canvas out of attention and guidance, as
stable_audio_3's `generate()` does when `flash_attn` is installed; the default is false. Audio past the masked
point is silent, which only matters if you ask for more output than the conditioned length plus its headroom.

## choosing the DiT (`--dit`)

`--dit FILE` loads that DiT in place of the variant's own, with the variant's other files; this is how
`medium-base` is served. `/models/select` is refused while it is in use.

## counting tokens (`POST /tokenize`)

`{text}` gives `{tokens, max_tokens}`: the text encoder reads only the first `max_tokens`.

## Per-adapter layer filters

Set `layer_filter` on any DiT entry in `loras` or `lora_lanes[].loras`. It excludes that adapter
from layers matching any comma-separated substring. Matches are case-insensitive and can use
SA3.cpp stems such as `dit.3.cross.q` or upstream module names such as
`transformer.layers.3.cross_attn.to_q`. Bracket ranges such as `[0-3]` expand inclusively in
either direction. Omit the field or pass `""` to keep every layer. The string is limited to
4096 bytes and 4096 expanded patterns. Filter values must be strings. An interior whitespace-only
token in a comma-separated filter matches every layer.

```json
{"loras": [{"name": "kev", "strength": 0.7, "layer_filter": "layers.[0-3].cross_attn,to_global_embed"}]}
```

Layer filters apply inside the DiT. The separate `seconds_total` conditioner uses the request's
adapter strengths as usual. Encoder and decoder adapters reject filters with exclusion patterns.
`GET /health` and `sa3-server --control-info` advertise `capabilities.lora_layer_filter`.

## Per-adapter denoising intervals

Set `interval` on a DiT entry in `loras` to `[min, max]` with `0 <= min <= max <= 1`.
The adapter applies at sampling steps whose noise level (sigma) is within those inclusive
bounds. The default is `[0, 1]`. Sigma starts at high noise and generally falls as sampling
progresses. For example, `[0, 0.5]` applies an adapter during low-noise steps.

```json
{"loras": [{"name": "kev", "interval": [0.5, 1]}, {"name": "keygen", "interval": [0, 0.5]}]}
```

Intervals can be combined with `layer_filter` and `strength`. They gate the DiT adapter, and
its separate conditioner contribution uses the request strength throughout. Use non-default
intervals on requests without `lora_lanes` or `lora_envelope`.
When a step switches away from an in-place merged adapter chain, the sampler reloads the clean DiT weights.
`GET /health` and `sa3-server --control-info` advertise `capabilities.lora_interval`.

## LoRA automation lanes (`lora_lanes`, `lora_envelope`)

Experimental. `/health.capabilities.lora_lanes` advertises it; a server without that flag
ignores these fields and renders without automation. An envelope draws an adapter's strength over the output timeline, so one request
replaces crop -> continue at another strength -> crop. Breakpoints are `[seconds, amount]`, linear
between points and held flat past either end; `amount` multiplies the adapter's `strength`, so with
strength 1.0 the curve is the strength. With continuation, time 0 is the start of the kept source.
Points are ordered by time; points that share a time are a jump, in the order given:
`[[0, 0], [4, 2], [4, 0]]` ramps up to 2 and drops to 0 at 4 s, and `[[4, 0], [4, 2]]` rises at
4 s. Before the shared time the curve heads to the first of them; from that time on it starts at
the last.

```json
"lora_lanes": [
  {"loras": [{"name": "kev"}],    "envelope": [[0, 1], [20, 0]]},
  {"loras": [{"name": "keygen"}], "envelope": [[0, 0], [20, 1]], "prompt": "demoscene chiptune, fast arpeggios"}
]
```

Each lane is its own DiT pass per step: the request's `loras` (shared by every pass) followed by
the lane's adapters, built at the lane's peak and conditioned on the lane's `prompt` or `cond_in` if it has one.
A base pass runs the shared adapters alone on the request's prompt, and per latent frame (~93 ms)
the step is `v_base + Σ amount_k(t)·(v_k − v_base)`. Every adapter must take the functional path
('lora' / 'dora-rows'). Cost is one extra DiT pass per lane per step (CFG doubles it as usual).
CLI: `--lane kev --lane-envelope 0:1,20:0 --lane keygen --lane-envelope 0:0,20:1 --lane-prompt "..."`.

`"lora_envelope": [[sec, amount], ...]` with plain `loras` is the one-lane shorthand: every DiT
adapter moves together on that curve (CLI: `--lora-envelope 0:0.2,10:1.3,20:0.2`).

`"lora_envelope_mode"` picks how a single lane is applied. `"velocity"` (the default) is the
separate-pass mixing above: within one step a frame is exactly the base or exactly the adapted
prediction (measured 0.000 / 1.000 on either side of a hard 0 -> 1 edge). `"layer"` is one pass in
which every adapted layer outputs `base + e(t)·(adapted − base)` per token (`sa3::DitEnv` in
`src/dit.h`); it is cheaper, but self-attention carries the adapter across the timeline, so on the
same edge the amount-0 side sat 0.62–0.80 of the way to the adapted prediction. Layer mode takes one
lane, no lane conditioning and no shared DiT adapters.

Over a full generation the sides still influence each other: the whole canvas is denoised together,
so neighbouring sections pull towards a common sound. `"lane_isolation": λ` (CLI `--lane-isolation`)
counters that: while the step's sigma is above `"lane_isolation_until"` (default 0.9, the first 4 of
8 default steps), self-attention between frames i and j is biased by `−λ·Σ_k |e_k(i) − e_k(j)|`, so
frames mostly attend to frames in the same phase while the structure forms; the later steps attend
fully and smooth the joins. On a base -> keygen step at 10 s (3 seeds, 8 steps), the keygen half
reached 0.40 of the full adapter's timbre without isolation and 0.79-0.86 with λ ≥ 3; isolating only
the first 1-3 steps did nothing. Default 0 (off). `"lane_isolation_until": 0` does not turn isolation
off: every step's sigma is above 0, so it runs through the last step.

`"lane_average_until": σ` (CLI `--lane-average-until`) is the opposite trade: while the step's sigma
is above it, every lane plays at its curve's average over the clip, so the take settles on one
arrangement and the drawn curves only shape the later steps. Isolation is paused during those steps.
Default 0 (off).

The studio's **Automation** tab (`/#lanes`, or the bare editor at `/lanes`) draws lanes over the
current take's spectrogram or waveform and keeps a list of takes to compare. Its BPM and key fields
are appended to the base prompt and every lane prompt, it shares the decoder correction chosen in
the Models tab, and the blending options above sit under Advanced. It defaults to
`lane_average_until` 0.9, `lane_isolation` 1 and `lane_isolation_until` 0: on 8 steps, the first 4 form
the arrangement from each lane's average, and the last 4 apply the curves with gentle isolation. The
API and CLI defaults above do not change, so a request that omits these fields leaves both off. The
[C ABI](C_ABI_V1.md#automation-lanes) initializes to the same blend as the tab.

## loudness safety

the server defaults to the same output safety chain used in gary4local: decoded audio is peak-normalized
to `+2.0 dB`, then limited to `-0.3 dB` with a `0.8` knee. that keeps hot LoRA generations from clipping
when the WAV writer converts to 16-bit PCM.

these defaults can be changed in `.env` with `SA3_PEAK_NORMALIZE_DB`, `SA3_LIMITER_CEILING_DB`, and
`SA3_LIMITER_KNEE`, or overridden per request with the JSON keys above. Set `SA3_PEAK_NORMALIZE_DB=off`
or `"peak_normalize_db": null` to disable peak normalization; do the same for `limiter_ceiling_db` to
disable the limiter. See [`LOUDNESS.md`](LOUDNESS.md) for the short rationale and latent-control notes.

## Per-request continuation splice controls

The unified `/generate` endpoint accepts `splice_source` and `splice_gain_match`
as JSON booleans, plus non-negative finite `mask_overlap` and `splice_xfade`
seconds. Omitted fields use the existing `SA3_CONTINUE_*` environment defaults.
Invalid values return HTTP 400 before a job is queued. These settings configure
the pipeline's existing inpainting/source-splice implementation; they do not
introduce separate transform or continuation routes.

For continuation with source splicing enabled, pass `init_path` to the source
WAV and `inpaint_start` equal to its duration. The pipeline applies mask overlap
itself, so callers must not also subtract overlap from that boundary. Set
`inpaint_end` to the generated canvas endpoint and `target_samples` to the
desired final output length, excluding any tail padding.

Completed `/poll_status/<session_id>` responses include `meta.splice`:
`splice_applied`, `splice_end_seconds`, `splice_xfade_applied`, `splice_gain`,
`mask_start_seconds`, and `mask_overlap`. These are measurements from the
pipeline, including any clamping, rather than estimates reconstructed by a
client. They are returned with both normal polling and `?consume=1`.

The no-model `sa3-server-request-test` checks request validation through HTTP.
For an optional real-model transport check (not audio-quality validation), run
`python tests/sa3_server_splice_smoke.py SERVER_EXE MODELS_DIR`. It uses a short
48 kHz synthetic source and one-step small-music CPU generation to verify native
resampling, exact output length, applied splice measurements and consume polling.

## Conditioning length, hidden canvas and seeds

`conditioning_seconds_total` optionally sets the seconds conditioner and
distribution-shift schedule length independently of `target_samples`, the
final returned crop. Zero (the default) preserves historical length resolution.
`inpaint_padding_sec` optionally adds up to 60 seconds of hidden canvas beyond
the inpaint region; its default is zero. This does not extend `inpaint_end`.
The completed job reports the actual `conditioning_seconds_total` and
`conditioning_latent_frames` alongside its full `latent_sample_size`.

Mono init WAVs are duplicated to the model's stereo channels inside the pipeline,
and resampling remains native. HTTP seeds are parsed without narrowing them to
a signed 32-bit integer; non-negative integer seeds are retained for recall,
and negative/omitted seeds still request a random seed.

The noise is `"rng": "torch-cuda"` by default: the draws `torch.manual_seed(seed)` gives
stable_audio_3 on a CUDA GPU (Philox, as PyTorch's grid-stride normal kernel lays it out), in
its order: the initial latent, the fixed-prefix noise, then one per step. They are computed on
the host, so CUDA, Vulkan, Metal and CPU builds all get the same noise, and a seed gives the
same clip as the PyTorch service up to each backend's arithmetic. Past `256 * cap` latent
values (about 27 s of canvas at a cap of 288) the layout depends on the PyTorch side's GPU; `rng_cuda_blocks`
is that GPU's `multi_processor_count * (max_threads_per_multi_processor // 256)` and defaults
to 288, the DGX Spark that serves gary4juce's remote SA3, so gary4juce's remote/local switch
gives the same clip for the same seed. `tools/dump_remote_parity.py` records the cap of the GPU
it runs on (an RTX 5070 Laptop is 216). `--rng` / `SA3_RNG` and `--rng-cuda-blocks` /
`SA3_RNG_CUDA_BLOCKS` change the server-wide default; `"rng": "mt19937"` is sa3.cpp's older
32-bit noise, as documented in `rng.h`.

`/health.capabilities` advertises `conditioning_duration`, `request_splice` and
`fixed_prefix`. Hosts should check these before using the controls: older
servers ignore unknown request fields. These additions are on the compatibility
branch, pending a release; they are absent from v0.1.1.

## Latent-prefix continuation

`/generate` accepts the boolean `fixed_prefix` alongside `init_path` and a
non-negative `inpaint_start`. It retains ordinary local inpainting conditioning
and additionally pins the source-prefix latent tokens to a fixed noise trajectory
at the first timestep and after every ping-pong update. At the final timestep
those tokens equal the clean encoded source. The source-splice overlap also
sets the prefix boundary; output source splicing remains a separate operation.

Completed polling metadata includes `prefix_latent_tokens` (zero when disabled)
and `latent_sample_size`, including consume polling. The no-model HTTP suite
checks invalid requests, the sampling schedule test verifies intermediate and
final prefix values and an untouched generated suffix, and the real-model
splice smoke exercises both modes. This capability is on the compatibility
branch and is not in the published v0.1.1 release.

## lora and prompt discovery

The Automation tab's **Import LoRA** panel accepts a name, a `.gguf` adapter, and an
optional dice-caption `.json` file. The server installs them in `--adapters-dir`
(defaults to the models directory) and `--prompts-dir` under the chosen name,
then refreshes the lane menus without a restart. Names use lowercase letters,
numbers, underscores and hyphens, starting with a letter. Existing adapter names
and caption pools are refused; choose another name to keep both versions.
The JSON must contain a `dice` object whose values are arrays of prompt strings,
with at least one nonempty prompt. Source filenames need not match the chosen name.
GGUF metadata and tensor data are checked before installation; only adapters compatible
with the selected model appear in its lane menus. Convert `.ckpt` or `.safetensors`
adapters to GGUF before importing.

`GET /loras` scans the adapters directory and returns GGUF adapter names and targets
(`dit`, `decoder`, or `encoder`) that can be passed back in a generation request.
It also reports source `.ckpt` / `.safetensors` exports from `--source-loras-dir`
under `source_loras`; those need conversion before the C++ runtime can load them.

```json
{
  "success": true,
  "loras": [{"index": 0, "name": "kev", "path": "models/lora-kev-f32.gguf", "target": "dit", "base_model": ""}]
}
```

the resolver accepts:

- full adapter paths
- exact files in the adapters directory
- `lora-<name>-*.gguf`
- `<name>-*.gguf`

source adapters can be converted to runtime GGUF adapters with:

```powershell
.venv\Scripts\python.exe tools\convert_lora.py --in loras\kev --out models\lora-kev-f32.gguf
.venv\Scripts\python.exe tools\convert_lora.py --in loras\keygen --out models\lora-keygen-f32.gguf
```

`GET /prompts` reads dice prompt pools from `--prompts-dir` / `SA3_PROMPTS_DIR`
and returns the same shape used by gary4local:

```json
{
  "success": true,
  "missing_loras": [],
  "prompts": {
    "version": 1,
    "dice": {
      "generic": ["warm analog groove"]
    }
  }
}
```

the default file is `prompts/defaults.json`. per-adapter prompt files live beside it
as `<lora>.json`, for example `prompts/kev.json`. a client can request an adapter's
training-distribution prompts with:

```text
/prompts?lora=kev
/prompts?lora=kev,keygen
```

when a lora-specific prompt file contains a bucket such as `generic` or `drums`,
that bucket replaces the default bucket for the response. This lets adapter prompt
pools stay narrow and distribution-faithful without losing unrelated buckets.

## calling it (async flow)

**powerShell** — `curl` is an alias for `Invoke-WebRequest`, so use `Invoke-RestMethod`:
```powershell
$body = '{"prompt":"breakcore 140bpm","duration":12,"loras":[{"name":"kev","strength":1.0}]}'
$sid = (Invoke-RestMethod http://localhost:8006/generate -Method Post -ContentType application/json -Body $body).session_id
do { Start-Sleep 1; $p = Invoke-RestMethod "http://localhost:8006/poll_status/$sid"; $p.progress } while ($p.status -ne "completed")
[IO.File]::WriteAllBytes("song.wav", [Convert]::FromBase64String($p.audio_data))
```

**git bash / cmd / macOS / linux** — real `curl` (+ `jq`):
```bash
sid=$(curl -s -X POST http://localhost:8006/generate -H "Content-Type: application/json" \
  -d '{"prompt":"breakcore 140bpm","duration":12}' | jq -r .session_id)
until [ "$(curl -s localhost:8006/poll_status/$sid | jq -r .status)" = completed ]; do sleep 1; done
curl -s localhost:8006/poll_status/$sid | jq -r .audio_data | base64 -d > song.wav
```
(to use `curl.exe` *from PowerShell*, pass the body from a file — `-d "@body.json"` — inline JSON quoting
is mangled by PowerShell's native-argument handling.)

## residency / lifecycle

`POST /load` initializes and validates the selected pipeline without creating a generation job.
It returns `{success:true,status:"loaded",loaded:true,load_seconds,sample_rate}`; an initialized
pipeline returns `status:"already_loaded"` and `load_seconds:0`. Missing or invalid models return
503 with `{success:false,loaded:false,error}`. `POST /reload` discards the initialized pipeline and
initializes it again. `POST /unload` frees the pipeline/backend and returns
`{success:true,status:"unloaded",loaded:false}`.

`GET /ready` returns 200 with `ready:true` after successful initialization, and 503 with
`ready:false,loading,error` before load, during a lifecycle change, after a failed load or after unload.
`GET /health` stays responsive during model work and exposes `loaded`, `loading`, `error`,
`last_load_seconds`, `lifecycle_busy` and `active_generations` (including queued jobs).
`capabilities.model_lifecycle:true` identifies this contract.

Reload, unload and model selection require an idle pipeline. They return 409 immediately if any
generation is queued/running or another lifecycle change is in progress. New generation submissions
also return 409 during an explicit lifecycle change. Repeated `/load` remains idempotent when an
already initialized pipeline is generating. Failed loads remain visible in health/readiness until
a successful retry or unload.

`loaded`/`ready` mean the pipeline is initialized, not that every weight tensor stays resident.
Initialization reads and validates models one at a time, then frees their weights. The default
**frugal** generation policy (`keep_models:false`) also loads/frees networks by phase, freeing the
heavy weights after generation while keeping the initialized pipeline available. This keeps memory
low on smaller GPUs. For repeated requests with retained weights, send `keep_models:true`, then
call `/unload` when the orchestrator needs the VRAM back. A successful frugal generation therefore
leaves `ready:true`; full unload sets it false.

## the init-audio pool (`--audio-in-dir`)

`/generate` takes `init_path`, a path on the server's filesystem. That is the right shape for a
DAW plug-in or a DAW extension: it can write a wav anywhere and name it. A browser cannot. It has
no filesystem to write to and no way to learn which paths exist, so without these two endpoints a
browser front-end can do text2music but not audio2audio, continuation or inpaint.

```sh
sa3-server --audio-in-dir ./audio-in     # or SA3_AUDIO_IN_DIR; defaults to ./audio-in
```

`GET /init-audio` lists the `.wav` files in the pool with their absolute paths. `POST
/init-audio/upload` takes a multipart `file=` part and puts one there. The `path` it returns is
exactly what you hand back as `init_path`, so the round trip is: upload, take the path, generate.

Nothing else uses these. A client that can already write files should keep passing `init_path`
directly and ignore them.

### what the upload accepts

The filename in a multipart part is attacker-controlled, so it is checked rather than cleaned:

- **bare filenames only.** anything that is not already a plain name is rejected, not normalised.
  `../../x.wav` is a `400`, not a quiet rename to `x.wav` — a client sending that is broken or
  hostile and should hear about it. This matters more than it looks: `fs::path(dir) / name` does
  **not** keep the result under `dir` if `name` is absolute, so `C:/Windows/Temp/x.exe` would
  otherwise be written there verbatim.
- **`.wav` only**, since that is what `init_path` can read.
- **no dotfiles**, no Windows reserved device names (`con`, `nul`, `lpt1`, … — still reserved
  with an extension), and an allowlist of characters rather than a denylist.
- **256 MiB cap.** 300 s of stereo 44.1 kHz f32 is ~106 MiB and `SA3_MAX_DURATION` caps generation
  at 300 s, so this is generous. An oversized body is refused with `413`, and refused *mid-stream*:
  the upload is written straight to disk under a `.part` name and renamed on success, so it is
  never buffered whole in memory and a client that disconnects halfway leaves nothing behind.
- **an existing name is replaced.** re-uploading `drums.wav` overwrites it, which is what a UI
  re-dragging the same file expects.

Uploading is a write endpoint. It inherits the server's default `127.0.0.1` bind, and that is the
only thing standing between it and the network — if you pass `--host 0.0.0.0`, anyone who can reach
the port can put files in the pool. The server warns loudly at startup when it is bound to anything
that is not loopback, rather than refusing: serving a LAN is a legitimate thing to want, it should
just be a decision instead of a surprise. Note also that a localhost bind is not a trust boundary in a
browser: any page the user has open can `POST` `multipart/form-data` cross-origin to `127.0.0.1`.
The checks above are what keep that from being interesting.

## serving a front-end (`--web-dir`)

The studio assets are embedded by default. Use `--web-dir` to serve edited assets
directly while developing the front end.

```sh
sa3-server --web-dir ./web          # or SA3_WEB_DIR=./web
```

everything under that directory is served at `/`: `GET /` resolves to `index.html`, `GET /app.js`
to `web/app.js`, and so on. This lets you edit the plain files without rebuilding
the binary.

the serving is httplib's own file handler, not hand-rolled. it rejects `..`, backslashes and nulls
in the request path, then canonicalizes the result and re-checks it against the base directory so a
symlink or junction cannot escape either. it also sets `ETag` and `Last-Modified`, and redirects a
directory to its trailing-slash form.

two behaviours worth knowing:

- **static files are matched before route handlers, and only for GET/HEAD.** so a file named
  `health`, `loras` or `prompts`, or a *directory* named `poll_status` or `models`, would shadow that GET
  endpoint. the server warns at startup if it finds one. `POST` routes (`/generate`,
  `/generate/loop`, `/unload`) can never be shadowed. `poll_status` is the one to care about:
  clients poll it for generation progress, so shadowing it breaks generation in a way that does
  not look like a routing problem.
- **a bad `--web-dir` is fatal.** pointing it at something that is not a directory exits non-zero
  rather than starting up and quietly serving nothing.

If the directory has no `index.html`, the server notes it and falls back to the
embedded page at `/`.

## notes

`/generate` covers the full pipeline — text2music, lora, audio2audio, and inpaint/continuation. the init
audio is passed as a **local file path** (`init_path`), which is the simple, correct thing for a localhost
backend; a base64/multipart upload path could be added later if a *remote* or fully in-memory client ever
needs it. For an in-process plugin/host, `libsa3` exposes the same init-audio path via
the V1 `generate` with planar float samples in memory; see [EMBEDDING.md](EMBEDDING.md).

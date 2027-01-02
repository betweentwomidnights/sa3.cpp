# CLI usage and configuration

For the shortest build → download → generate path, start with the
[README quickstart](../README.md#quickstart). This guide keeps the extra model,
adapter, configuration, and compatibility details in one place.

## Build and backends

Builds need CMake and a C++17 compiler. On Windows, use Visual Studio 2022 with
the C++ tools installed. CUDA needs the CUDA Toolkit; Vulkan needs the
[Vulkan SDK](https://vulkan.lunarg.com/sdk/home); Metal is macOS-only.

`build.cmd BACKEND` and `./build.sh BACKEND` write each backend to its own build
directory, so builds can coexist. The helpers also generate `env.cmd` / `env.ps1`
on Windows or `env.sh` on macOS/Linux to put that build's tools on your shell's
PATH and point `SA3_MODELS_DIR` at this checkout's models folder.

Use `env.cmd` in Command Prompt, `. .\env.ps1` in PowerShell, or
`source ./env.sh` in bash. Available build choices include `cpu`, `cuda`,
`vulkan`, `metal`, `hip`, and `all`. Vulkan also supports AMD GPUs; HIP/ROCm
remains unvalidated. Backend-specific
requirements and measurements are in [Vulkan](VULKAN.md), [Metal](METAL.md),
[HIP](HIP.md), and [generation benchmarks](BENCHMARKS.md).

The build helpers enable the Stable Audio Tools component with
`SA3_BUILD_SAT=ON`. With direct CMake configuration, that component is opt-in.
Its model downloads and CLI examples live in the
[Stable Audio Open Small](STABLE_AUDIO_OPEN_SMALL.md) and
[Stable Audio Open 1.0 / Foundation-1](STABLE_AUDIO_OPEN_1.md) guides;
[SAT_SERVER.md](SAT_SERVER.md) covers its separate HTTP service.

## Models and precision

`--model medium`, `--model small-music`, and `--model small-sfx` resolve a GGUF
model set in `models/` or `--models-dir DIR`. The explicit
`--tok`, `--t5`, `--cond`, `--dit`, and `--same` paths still work and override
individual components. See [model distribution](DISTRIBUTION.md) for naming and
the per-model components.

Use `--duration SEC` for an exact text-to-audio output length, or `--frames N`
for the lower-level latent length. Do not combine them. Transform and
continuation lengths come from the init audio and inpaint endpoint instead.

Precision can be chosen separately for the DiT, text encoder, and autoencoder.
For example, this downloads a quantized DiT and training base while keeping the
default F32 autoencoder:

```bash
./models.sh --encoding q4_k_m --training-base
```

To quantize the autoencoder too, add `--ae-encoding q4_k_m`. On Windows, use
`models.cmd` with the same flags. Pass the corresponding `--encoding`,
`--t5-encoding`, and `--ae-encoding` choices to the generation tool; their
defaults and model-resolution rules are documented in [DISTRIBUTION.md](DISTRIBUTION.md).

## Samplers

`--sampler auto|pingpong|euler|dpmpp` picks how the DiT's steps are integrated. `auto`, the
default, follows the model, as upstream does: `pingpong` for the distilled `medium`, `small-music`
and `small-sfx`, and `euler` for the base models. `dpmpp` is upstream's other sampler for the base
models. Ping-pong only suits ARC-distilled models, so asking for it on a base model is an error.

Base models also need more steps and guidance than the 8 steps and CFG 1 defaults, which suit the
distilled ones. Upstream's interface starts them at 50 steps and CFG 7:

```bash
sa3-generate --model medium --encoding q4_k_m --dit models/stable-audio-3-medium-base-dit-1.5B-v1.0-Q4_K_M.gguf --steps 50 --cfg-scale 7 --prompt "neo-classical lofi hiphop, 90 BPM, C# minor" --out song.wav
```

## Adapters

`--lora NAME` resolves `lora-NAME-*.gguf` in the adapters directory, which defaults
to the models directory. A file path also works. Repeat `--lora` to compose
adapters; `--lora-strength` sets the strength of the preceding adapter.

```bash
sa3-generate --model medium --lora kev --lora-strength 0.7 --lora keygen --prompt "neo-classical lofi hiphop, 90 BPM, C# minor" --out song.wav
```

`--lora-layer-filter PATTERNS` sets exclusions on the preceding `--lora`. For an automation lane,
`--lane-layer-filter INDEX PATTERNS` selects a 1-based adapter from the preceding `--lane` list.
Use one flag per adapter you want to filter. [Layer filter syntax](SERVER.md#per-adapter-layer-filters)

```bash
sa3-generate --model medium --lora kev --lora-layer-filter "layers.[0-3].cross_attn" --lane kev+keygen --lane-envelope 0:0,10:1 --lane-layer-filter 2 "dit.0.self" --out song.wav
```

`--lora-interval MIN,MAX` sets the preceding DiT adapter's inclusive sigma range in `[0, 1]`.
For example, `--lora kev --lora-interval 0,0.5` applies `kev` during low-noise denoising steps.
Use non-default ranges on generations without LoRA automation. [Interval details](SERVER.md#per-adapter-denoising-intervals)

These example adapters must already be installed. See the [adapter folder guide](../loras/README.md)
and [training guide](TRAINING.md) for importing and creating adapters. The
[automation lanes API](SERVER.md#lora-automation-lanes-lora_lanes-lora_envelope)
documents time-varying strengths, lane prompts, and the CLI envelope flags.

## Latents

`--latent-out FILE.npy` saves the sampled latent (256 x frames, one frame is 4096 samples) and
`--audio-out FILE.npy` the audio as float. `--no-decode` stops at the latent. To run the autoencoder alone:

```bash
sa3-generate --model medium --decode z.npy --audio-out audio.npy
sa3-generate --model medium --encode audio.npy --latent-out z.npy
```

`--encode` takes float audio at 44.1 kHz. `--latent-in` starts a render from a latent, with the length still set
by `--duration`:

```bash
sa3-generate --model medium --duration 30 --latent-in z.npy --init-noise-level 0.5 --prompt "warm piano" --out out.wav
sa3-generate --model medium --duration 30 --latent-in z.npy --regenerate 80:160 --prompt "warm piano" --out out.wav
```

`--regenerate`, `--hold-depth` and `--sigmas` work as the server's
[`regenerate`, `hold_depth` and `sigmas`](SERVER.md#starting-from-a-latent-latent_in).

`--strength-curve 0:0,4:0,6:1` sets how much of `--init` or `--latent-in` each moment keeps, as the server's
[`strength_curve`](SERVER.md#strength-curve-strength_curve).

## Saved conditioning

`--cond-out FILE.npy` saves the text conditioning a render used (256 x 768), and `--cond-in` renders from such a file
in place of `--prompt`. `--encode-prompt` makes one without rendering. `--lane-cond-in` gives one to the preceding
`--lane`, which may have no adapter, so this moves from one saved file to another over 20 seconds:

```bash
sa3-generate --model medium --encode-prompt "warm piano" --cond-out piano.npy
sa3-generate --model medium --duration 20 --cond-in piano.npy --lane "" --lane-cond-in pads.npy --lane-envelope 0:0,20:1 --out out.wav
```

See [saved conditioning](SERVER.md#saved-conditioning-cond_out-cond_in) for what the file holds.

## Sampled conditioning

`--cond-sample cross|bag` renders without a prompt, from conditioning made out of a pool of prompts. `--pool` adds a
prompt file to the pool: a dice `.json` like those in `prompts/`, or a text file with one prompt per line.

```bash
sa3-generate --model medium --lora kev --cond-sample cross --pool prompts/kev.json --sample-seed 11 --out out.wav
```

`--sample-seed` (default the render's seed), `--sample-tokens`, `--sample-sources` and `--sample-temperature` are the
fields described under [sampled conditioning](SERVER.md#sampled-conditioning-cond_sample). Add `--cond-out` to keep the
draw.

## Transform and continue

Transform an existing WAV, keeping its length:

```bash
sa3-generate --model medium --init source.wav --init-noise-level 0.65 --prompt "warm piano with soft tape saturation" --out transformed.wav
```

For a 10-second source, add a 30-second continuation by regenerating up to the
40-second endpoint:

```bash
sa3-generate --model medium --init source.wav --inpaint-start 10 --inpaint-end 40 --prompt "continue the groove with a brighter melody" --out continued.wav
```

The pipeline applies its continuation mask overlap and source splice. See
[CONTINUATION.md](CONTINUATION.md) for the splice controls and how the kept
source is restored.

Transform uses the upstream init-noise schedule by default. Pass
`--legacy-schedule` to compare with the former C++ shift-then-scale schedule.
The server accepts `"legacy_schedule": true`, and libsa3 V1 has the optional
`legacy_schedule` request field. This changes the schedule; transform canvas
padding and output length keep the same behavior.

`--padding-mask` leaves the last 0 to 2 frames of the padded canvas out of
self-attention, the feed-forward layers and the guidance projection, as
stable_audio_3 does when `flash_attn` is installed. Without `flash_attn` it
masks differently, which this does not reproduce. Off by default.

## Configuration

The tools read a `.env` in the working directory; see [`.env.example`](../.env.example).
Precedence is **flag > environment variable > `.env` > default**. Downstream
applications can set environment variables in the process they launch.

| Setting | Environment variable | Corresponding flag | Default |
|---|---|---|---|
| Model GGUFs | `SA3_MODELS_DIR` | `--models-dir` | `models/` |
| Adapters | `SA3_ADAPTERS_DIR` | `--adapters-dir` | Models directory |
| Source adapter exports | `SA3_SOURCE_LORAS_DIR` | `--source-loras-dir` | `loras/` |
| Prompt dice pools | `SA3_PROMPTS_DIR` | `--prompts-dir` | `prompts/` |
| Compute controls | `SA3_DEVICE`, `SA3_GPU`, `SA3_THREADS`, `SA3_FLASH_ATTN` | `--threads` for CPU threads | Automatic device selection |

Flags vary by tool; source-export and prompt-pool flags are server controls.
Output processing is documented in [LOUDNESS.md](LOUDNESS.md), and backend
tuning in [BENCHMARKS.md](BENCHMARKS.md).

## Updating an existing checkout

The one-time ggml URL migration and exact-pin update commands are documented in
[GGML_FORK.md](GGML_FORK.md#updating-existing-clones-and-downstream-forks). That
guide also explains the `not our ref` error caused by a cached submodule URL.

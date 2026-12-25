# the latent forge branch

This is [sa3.cpp](https://github.com/betweentwomidnights/sa3.cpp) by Kev (betweentwomidnights) with additions for
**Latent Forge**, a music workspace built around steering Stable Audio 3. Latent Forge uses it as its engine, so that
people can run the app without installing PyTorch. All the hard parts, the models in ggml, LoRA, training, the
server, are Kev's work; this page covers only what is different here.

- Branch `forge/latents`, on top of Kev's `main`. It is brought up to date by merging, so his history stays intact.
- Same licence as sa3.cpp (MIT). Everything here is meant to be taken back upstream if it is useful.
- Not a general release: no binaries are published from here, and the interfaces below can still change.
- Made by Kim Åke and The Agents (AI coding agents). Questions and bug reports: the issues of this fork.

## contents

1. [What is added](#what-is-added)
2. [What behaves differently from upstream](#what-behaves-differently-from-upstream)
3. [Steering a render](#steering-a-render)
4. [Rendering from a latent](#rendering-from-a-latent)
5. [Memory and speed](#memory-and-speed)
6. [How close it is to PyTorch](#how-close-it-is-to-pytorch)
7. [What is tested, and where](#what-is-tested-and-where)
8. [Limits](#limits)
9. [Building](#building)
10. [Where things are](#where-things-are)

## what is added

| | Where | Details |
|---|---|---|
| **Steering (LatCH)**: small trained heads push a render toward more or less of something, a value or a curve over time | CLI, server | [below](#steering-a-render) |
| **Latents in and out**: get the sampled latent, decode or encode on its own | CLI, server | [SERVER.md](SERVER.md#latents-and-float-audio---work-dir) |
| **Starting from a latent**: audio to audio, inpainting by frame, a different depth for every frame, your own noise schedule | server | [SERVER.md](SERVER.md#starting-from-a-latent-latent_in) |
| **`--dit FILE`**: any DiT in place of the variant's own, such as `medium-base` or a full fine-tune | server | [SERVER.md](SERVER.md#choosing-the-dit-and-the-sampler) |
| **`sampler`**: `auto`, `euler` or `pingpong` | CLI, server | same |
| **Padding mask** as in `stable_audio_3` with `flash_attn` | CLI, server | [CLI.md](CLI.md) |
| **`POST /tokenize`**: how many tokens a prompt has, and how many are read | server | [SERVER.md](SERVER.md#counting-tokens-post-tokenize) |
| **Control adapters** (`--control`) | CLI | experimental, see [limits](#limits) |
| **Converters**: LatCH heads and control adapters to GGUF | `tools/` | [below](#converting-a-head) |
| **Comparison tools** that replay a C++ render in the PyTorch sampler | `tools/` | [below](#how-close-it-is-to-pytorch) |

## what behaves differently from upstream

If you switch from Kev's build to this one, these are the changes you can notice without asking for anything new:

- **The sampler is chosen per model.** Upstream samples Stable Audio 3 with ping-pong, which is right for the
  post-trained models it is made to render; its `*-base` files are published for training. We also render with
  `medium-base` and with full fine-tunes of it, and those are rectified-flow models that need Euler. So `sampler: auto`,
  the default here, takes Euler for a DiT that says `rectified_flow` in `dit.objective` or is marked
  `dit.training_base`, and ping-pong for everything else. The post-trained models sound as they do upstream; a base DiT
  given with `--dit` does not.
- **`tools/convert_dit.py` writes `dit.objective`**, from `diffusion_objective` in the model's config, and refuses a
  config that names none. A full fine-tune converted without it, and not marked as a training base, needs
  `--sampler euler` or a new conversion.
- **`tools/convert_dit.py` keeps a rounded rotary table** of models trained in half precision (`dit.rope_factors`).
  Files without it are read as before.
- **`tools/quantize_gguf.py` leaves an adapter's `te.secs.lora_*` tensors in F32.** The engine reads those as F32 only,
  so an adapter made smaller with this tool did not load.
- **ggml's fast CPU kernels are on by default** (`GGML_LLAMAFILE`): 1.6 to 2 times faster on a Ryzen 9900X, output
  within 0.02 %. A build folder configured earlier keeps its old setting: use a new one, or pass
  `-DGGML_LLAMAFILE=ON`.

Otherwise a request without any of the new fields should give what upstream gives. Splitting the autoencoder steps
out of `generate()` was checked byte for byte; the rest is covered by the tests, not by a full comparison.

## steering a render

LatCH (latent-control heads) comes from
[Low-Resource Guidance for Controllable Latent Audio Diffusion](https://arxiv.org/abs/2603.04366). A head is a small
network that reads the latent *while it is being generated* and estimates one feature of the music over time, such as
the level of the bass. During sampling the latent is nudged so that the estimate moves toward your target. The model
itself is not changed. The PyTorch version this follows is in our
[stable-audio-3 fork](https://github.com/Taikakim/stable-audio-3) (`stable_audio_3/inference/latch_guided.py`); it is
not part of Stability AI's release.

**On the command line**, values run from -1 to 1 over the head's range; one value, or a comma-separated curve that is
stretched over the clip:

```bash
sa3-generate --model medium --dit models/stable-audio-3-medium-base-dit-1.5B-v1.0-F16.gguf \
  --prompt "deep techno, 128 BPM" --duration 20 --steps 12 --cfg-scale 6 --sampler euler --seed 5 \
  --latch bass-F32.gguf:-1,0,1:1.0 --out rising-bass.wav
```

With our bass head this raises the level below 150 Hz from -18.8 to -14.6 dB between the first and the last fifth of the
clip. With the curve turned round (`1,0,-1`) it falls from -12.4 to -14.2, and without the head it goes from -14.9 to
-16.3. Not every seed follows this well: another one, with a longer clip, hardly moved.

`--latch PATH:VALUES[:WEIGHT]` can be repeated. `--latch-rho` and `--latch-mu` are the two gains (default: the head's
own `latch.default_gain`), `--latch-gamma` the noise, `--latch-iter` the inner steps, `--latch-softclip` a soft limit,
`--latch-loss` another loss.

**Over HTTP**, with values in the head's own unit (dB for a loudness head) and only the first 60 % of the steps:

```json
{"prompt": "deep techno, 128 BPM", "duration": 30, "steps": 24, "cfg_scale": 6, "sampler": "auto",
 "latch": [{"path": "bass-F32.gguf", "values": [-20, -8], "raw_units": true, "weight": 1.0, "end_pct": 0.6}]}
```

Worth knowing:

- **Try a few seeds.** The head pulls, it does not decide: over 24 pairs of renders (steered up against down) the mean shift was clear,
  but it ran from 1 to 21 dB between clips.
- **Gain is the thing to listen to.** Too little does nothing; too much breaks the audio before the target is reached.
  The usable range differs per head, and per model: ours were set on `medium-base`.
- `weight` is relative to the other heads of the request; `latch_rho` and `latch_mu` set the overall strength.
- Leave `padding_mask` off while steering. The PyTorch guided sampler has no mask.
- Give a curve's intended length as `latch_frames` if it was drawn for one length; a render of another length is then
  refused, not stretched.
- A misspelt or wrongly typed steering field is an error, never ignored.

### converting a head

```bash
python tools/latch_ckpt_export.py --help                       # .pt -> .safetensors + .json
python tools/convert_latch.py --in head --out head-F32.gguf --f32 --default-gain 512
```

Use `--f32`. Half-precision heads were off by up to 4 % in the worst case, and a head is only about 150 MB. Only heads
with `adaln_zero` time conditioning are supported. No heads are published in this repository.

## rendering from a latent

Start the server with `--work-dir DIR`, and latents (`.npy`, 256 x frames, one frame is 4096 samples) and float audio
pass through that folder. Requests name files inside it, never paths: the server listens on localhost, where any web
page you have open could send it a request.

```bash
sa3-server --model medium --dit models/stable-audio-3-medium-base-dit-1.5B-v1.0-F16.gguf --work-dir work
curl -s localhost:8006/encode   -d '{"audio": "in.npy", "latent_out": "z.npy"}'
curl -s localhost:8006/generate -d '{"prompt": "...", "duration": 30, "steps": 24, "cfg_scale": 6,
  "latent_in": "z.npy", "init_noise_level": 0.5, "latent_out": "z2.npy", "audio_out": "out.npy"}'
```

Both answer with a `session_id` to ask for at `/poll_status/<id>`. All fields are in
[SERVER.md](SERVER.md#starting-from-a-latent-latent_in).

## memory and speed

Measured with Vulkan on a Radeon RX 9070 XT: `medium-base` F16, autoencoder F16, 8 steps, cfg 6. Peak card memory:

| Render | models kept loaded | one at a time (`keep_models: false`) |
|---|---|---|
| 47 s, plain or with an adapter | 6.0 to 6.3 GB | 4.0 to 4.7 GB |
| 47 s, two steering heads | 6.6 GB | 4.0 GB |
| 95 s, two steering heads | 7.2 GB | 4.4 GB |
| 190 s, two steering heads | 9.2 GB | 6.3 GB |

- A 6 GB card is enough one model at a time; it costs about 3 s per render here.
- With the F32 autoencoder add about 1.7 GB when everything stays loaded. Decoded audio differs between the F16 and F32
  autoencoder by -71 dB or less (six clips), so we use F16.
- Steering memory grows faster than the clip gets longer. Several heads share one block of it, so the second head
  costs little more than its own weights.
- **On a processor, set `--threads` to the number of physical cores.** The default is 4. More is not better: on a busy
  12-core Ryzen, 8 steps took 13 s with 12 threads and 189 s with 24.

## how close it is to PyTorch

Compared with our PyTorch fork, in which the model code is Stability AI's. The two draw different noise, so most checks
feed both sides the same noise or replay the C++ render's own model outputs in the PyTorch sampler. "Relative" is the
L2 norm of the difference over that of the PyTorch result.

| What | Difference | Tool |
|---|---|---|
| Inpainting, per-frame hold, custom schedule (everything around the model) | none, bit-exact | `latent_replay.py` |
| The same with steering | 6e-5 relative | `latent_replay.py` |
| Steered Euler and ping-pong, processor | 2e-5 to 4e-5 | `latch_replay.py` |
| Steered Euler, Vulkan | 2e-4; 7e-3 at eight times the gain with a soft limit | `latch_replay.py` |
| One head as F32, processor | up to 2e-3, from the GELU approximation | `latch_parity.py` |
| One head on Vulkan | gradient 1e-3, up to 2e-2 near t = 1; exact again with the three `GGML_VK_DISABLE_F16`, `_COOPMAT`, `_COOPMAT2` set | `latch_parity.py` |
| Whole render, same noise, `medium-base` F16, 24 steps, cfg 7, 20 s | final latent 0.08 | |
| Whole render, our full fine-tune, same settings | final latent 0.15 | |
| Adapters as F16 instead of F32 | within 0.2 % | |

A few per cent on a whole render is not a fault by itself: at high cfg small differences grow from step to step, and
PyTorch on a card and PyTorch on a processor differ from each other as well.

These are measurements. **Listening tests of this branch have not been done yet.**

## what is tested, and where

| System | State |
|---|---|
| Linux, Vulkan, AMD RX 9070 XT | the main development system |
| Linux, processor | rendered, including on a bare Ubuntu 24.04 |
| Linux, ROCm (HIP), RX 9070 XT | checked early on, see [HIP.md](HIP.md) |
| Windows, processor | rendered on a clean Windows Server 2022 |
| Windows, graphics card | builds; **not run yet** |
| macOS, Apple silicon and Intel | builds and passes the tests; **no model has been run** |
| NVIDIA, Intel graphics | **not run yet** with this branch |

`ctest` runs 60 tests without any model files. `tests/forge_server_test.py` and `tests/forge_latent_cli_test.py`
need real models; the start of each file says how to run it.

## limits

- LatCH heads: `adaln_zero` only.
- `--control` adapters are experimental: command line only, not together with lanes, and not compared with PyTorch.
- The new request fields are in the server only, not in the C ABI (`libsa3`), the web studio or the Stable Audio Open
  parts.
- The server takes one DiT per start. `/models/select` is refused while `--dit` is in use.
- `tools/latent_replay.py` also needs a module of Latent Forge, which is not public yet. The other tools need only our
  `stable-audio-3` fork.
- Very long steered clips need a lot of memory (table above).

## building

As upstream, see the [README](../README.md) and [VULKAN.md](VULKAN.md):

```bash
git clone --recursive -b forge/latents https://github.com/Taikakim/sa3.cpp
cd sa3.cpp && ./build.sh vulkan        # or cpu, cuda, metal
```

Two changes to the packaging scripts:

- `ci/package-windows.ps1 -NoCuda` makes the core and Vulkan packages only. CUDA takes about two hours to compile on a
  hosted machine, and Vulkan runs on NVIDIA cards too.
- `ci/package-macos.sh` takes ggml's library names whatever their number. It looked for `*.0.dylib`; the ggml version
  pinned now calls them `*.1.dylib`, and packaging stopped there.

## where things are

| File | What |
|---|---|
| `src/latch.h`, `src/latch_guidance.h` | the head's graph with its backward pass; losses and per-step weights |
| `src/control_adapter.h`, `src/control_signal.h` | control adapters; how values from -1 to 1 map to a feature's range |
| `src/npy.h`, `src/work_dir.h` | latent and audio files; names that cannot leave the work folder |
| `src/sa3_pipeline.h`, `src/dit.h`, `src/sampling.h` | latent start, hold, schedule, padding mask, sampler choice |
| `tools/sa3-server.cpp`, `tools/sa3-generate.cpp` | the new fields, routes and options |
| `tools/latch_*.py`, `tools/latent_replay.py`, `tools/sa3-latch-probe.cpp` | converters and comparisons |
| `tools/control_ckpt_export.py`, `tools/convert_control.py` | control adapter converters |
| `tests/latch_*`, `tests/padding_mask_test.cpp`, `tests/npy_test.cpp`, `tests/work_dir_test.cpp`, `tests/forge_*` | tests |

# libsa3 C ABI V1

`libsa3_v1.h` is the published embedding boundary for sa3.cpp. It replaces the accumulated
`sa3_init*` and `sa3_generate*` entry points with one version negotiation symbol and a stable
function table:

```c
const sa3_api_v1* api = sa3_get_api(SA3_ABI_VERSION_1);
```

A dynamically loaded host only resolves `sa3_get_api`. A statically linked host, including iOS,
uses the same call directly. `NULL` means that the requested ABI major is unavailable.

## Contract

- V1 is a C11-compatible ABI. No C++ type or exception crosses it.
- A `sa3_context` is not reentrant. A host serializes calls that use the same context.
- Strings and request audio are borrowed for the duration of the synchronous call.
- Generated audio is owned by libsa3 and must be released with `result_free`, including across a
  Windows DLL/CRT boundary.
- Initializer functions establish every default. A caller zero-initializes a struct, sets its
  `size` to `sizeof(struct)`, then calls the matching initializer. Meaningful zero values are not
  default sentinels in V1: seed 0, transform noise 0, and continuation overlap 0 remain zero.
- Public structures start with `uint32_t size`. Top-level structs, callback payloads, and strided
  array entries may only be appended, and validation uses named frozen V1 prefix sizes rather than
  a future `sizeof(struct)`. Audio, loudness, and continuation values embedded directly in a request
  are frozen for ABI V1 so growing them cannot shift later request fields. A table is likewise size-
  and major-version-tagged; functions may only be appended or consume reserved slots.
- Callbacks execute synchronously on the thread that called `generate`. Callback strings and
  progress objects are borrowed only until the callback returns.
- `sa3_error_v1` carries a typed status and a stable, copyable message. Functions also return the
  same status so an error object is optional.

## Operations

The operation describes intent, not the model plumbing:

| Operation | Input | `duration_seconds` | Exact returned duration |
| --- | --- | --- | --- |
| Generate | none | requested output length | requested length |
| Transform | required | ignored | resampled input length |
| Continue | required | seconds to add | resampled input + added length |

The library converts seconds to model frames, satisfies SAME-S frame alignment, supplies generation,
transform, or continuation tail headroom, resamples input to 44.1 kHz, performs continuation source splicing,
and trims the planar result to the promised sample count. Frontends should not repeat that logic.

Input may be planar or interleaved. Output V1 audio is always planar at the pipeline's 44.1 kHz
rate. Transform noise is in `[0, 1]`. The initialized request uses an 0.85 transform noise level,
six seconds of generation, transform, and continuation headroom, resident model loading, the LogSNR schedule,
and the tuned loudness and continuation-splice defaults.

For SA3, `legacy_schedule = 1` opts into the former C++ distribution schedule that shifts a
full-noise curve and scales it by `transform_noise_level`. Zero follows upstream, which shifts
the curve after applying the transform noise level. The field is read only when
`request.size >= SA3_REQUEST_V1_LEGACY_SCHEDULE_SIZE`; older V1 callers keep the upstream default.

## SAT variants

A libsa3 built with `SA3_BUILD_SAT=ON` (the `build.cmd`/`build.sh` default) also serves the
classic stable-audio-tools checkpoints through the same table. `context_config.variant` selects
them by name: `stable-audio-open-1.0`, `foundation-1`, `foundation-1.2-keybeds`, or
`foundation-1.2-samples`. Files resolve under `models_dir` with the `sat-generate` names; T5 and
Oobleck tiers default to the DiT tier. A library built without SAT returns `MODEL_ERROR` for
these variants.

SAT variants support Generate only, without adapters. They honor `prompt`, `negative_prompt`,
`duration_seconds` (the exact crop), `steps` (at least 2), `cfg_scale`, `seed`, `residency`,
`loudness`, and both callbacks. Distribution shift, tail padding, and chunk sizes do not apply.
`request_init` fills SA3 defaults, so set `steps` and `cfg_scale` explicitly.

Fields appended after `callback_user` are read only when `request.size >=
SA3_REQUEST_V1_SAT_SIZE`, so V1 callers compiled against the earlier header are unaffected:

| Field | Zero means |
| --- | --- |
| `sampler` | profile sampler (`SA3_SAMPLER_DPMPP_2M_SDE_V1` or `..._3M_SDE_V1`); SA3 variants read this field too, see below |
| `sigma_min`, `sigma_max` | profile sigmas (Keybeds 0.03-500, Foundation-1 0.01-100) |
| `conditioning_seconds_start` | 0 |
| `conditioning_seconds_total` | `ceil(duration_seconds)`; a larger value conditions a longer canvas |

A Foundation keybed chunk of six notes is `duration_seconds = 19.25` with
`conditioning_seconds_total = 20`. `tools/sa3-lib-sat-smoke.c` renders a two-note chunk and
cancels mid-sampling through the ABI.

SA3 variants accept `SA3_SAMPLER_EULER_V1`, `SA3_SAMPLER_DPMPP_V1` and `SA3_SAMPLER_PINGPONG_V1` in
`sampler`. `SA3_SAMPLER_AUTO_V1` is the model's own, ping-pong for the distilled variants. Ping-pong
on a DiT that is not ARC-distilled fails the call. The two
SDE values belong to SAT variants and mean AUTO here. Libraries before 0.2.10 ignore the field for
SA3 variants.

## Adapter and model behavior

`sa3_adapter_v1` accepts either an existing path or a registry name resolved under `adapters_dir`.
Adapters are applied in request order and removed after the call. The GGUF metadata decides whether
an adapter targets the DiT, decoder, or encoder. A frontend should still keep model-family-specific
registries so it never offers a SAME-L adapter to SAME-S or a DiT adapter to the wrong base model.

Safetensors conversion is part of the V1 table because all current hosts import adapters. A null or
empty JSON sidecar means that conversion reads configuration from safetensors metadata.

`adapter_info` reads an adapter's target from its file, without loading tensors or a model, so a
frontend can tell which adapters a menu should offer. It takes a path, not a registry name.

For per-adapter DiT exclusions, check `api->filtered_adapter_init` and use an array of
`sa3_filtered_adapter_v1`. The initializer defaults `layer_filter` to `NULL`, which applies the
adapter to every layer. The filter text is borrowed through `generate` and follows the
[server's layer filter syntax](SERVER.md#per-adapter-layer-filters).

```c
/* After checking api->filtered_adapter_init and initializing request. */
sa3_filtered_adapter_v1 entry = {0};
entry.adapter.size = sizeof entry;
api->filtered_adapter_init(&entry);
entry.adapter.path_or_name = "kev";
entry.layer_filter = "layers.[0-3].cross_attn";
request.adapters = &entry.adapter;
request.adapter_count = 1;
request.adapter_stride = sizeof entry;
```

For a lane, set `lane.adapters`, `lane.adapter_count`, and `lane.adapter_stride` the same way.
The `request_init` and `lane_init` defaults still use the original `sa3_adapter_v1` stride.

For a step-based DiT interval, check `api->scheduled_adapter_init` and use an array of
`sa3_scheduled_adapter_v1`. Its `filtered` prefix also carries the optional layer filter.
The initializer sets `sigma_min` to 0 and `sigma_max` to 1. Both bounds are inclusive.
Use non-default intervals on requests without automation lanes. [Interval details](SERVER.md#per-adapter-denoising-intervals)

```c
/* After checking api->scheduled_adapter_init and initializing request. */
sa3_scheduled_adapter_v1 entry = {0};
entry.filtered.adapter.size = sizeof entry;
api->scheduled_adapter_init(&entry);
entry.filtered.adapter.path_or_name = "kev";
entry.sigma_max = 0.5f;
request.adapters = &entry.filtered.adapter;
request.adapter_count = 1;
request.adapter_stride = sizeof entry;
```

## Automation lanes

`sa3_request_v1.lanes` draws strength curves over the output timeline. It is the same feature as the
server's `lora_lanes`, described in [SERVER.md](SERVER.md#lora-automation-lanes-lora_lanes-lora_envelope),
and it is available to Generate, Transform, and Continue on SA3 variants. SAT variants return
`INVALID_ARGUMENT`.

```c
if (!api->lane_init) { /* this library predates lanes and would ignore the fields */ }

const float curve[] = {0.0f, 0.0f, 20.0f, 1.0f};  /* (seconds, amount) pairs */
sa3_adapter_v1 adapter;  /* size set, adapter_init called, path_or_name set */
sa3_lane_v1 lane;
memset(&lane, 0, sizeof lane);
lane.size = sizeof lane;
api->lane_init(&lane);
lane.adapters = &adapter;
lane.adapter_count = 1;
lane.envelope = curve;
lane.envelope_point_count = 2;
request.lanes = &lane;
request.lane_count = 1;
```

A library that predates lanes ignores the appended request fields rather than failing, so a host
that links dynamically checks `api->lane_init` first. `lane_init` and `adapter_info` consume reserved
table slots, which read as NULL from an older library.

The request's adapters run in every pass and a lane's run only in its own. Decoder adapters belong in
the request; a lane adapter must pass `adapter_info`'s `supports_lanes`, or `generate` fails with
`MODEL_ERROR` once it reaches that adapter. A lane with a prompt and no adapters automates the
prompt. Limits are `SA3_MAX_LANES_V1` and `SA3_MAX_LANE_POINTS_V1`, and a request past them, or with a
non-finite value or an amount outside `[0, 100]`, returns `INVALID_ARGUMENT` before anything loads.

`request_init` sets the recommended blend: `lane_average_until` 0.9, `lane_isolation` 1,
`lane_isolation_until` 0. On the default LogSNR schedule the arrangement forms from each lane's average
over the first half of the steps, and then the curves apply with gentle isolation through the last
step. Sigma thresholds are schedule-dependent: 0.9 covers 2 of 8 steps on Full and 1 of 8 on None.
With Transform, sampling starts at the noise level, so at 0.5 the averaging never runs. The server and
CLI keep their own defaults, which leave isolation and averaging off.

## Consumer coverage

The frozen V1 boundary is exercised by these consumers:

- `sa3.cpp-iplug2-demo`: Windows VST3 and REAPER extension; Generate, Transform, Continue, adapter
  import/selection, cancellation, status errors, exact duration, and DLL unload/reload.
- `sa3-ableton-extension`: the embedded C ABI backend on Windows; Generate, Transform, Continue,
  adapter import/selection, cancellation, exact duration, and native-addon unload/reload.
- `sa3.cpp-ios`: a static device build on the MacBook; context lifecycle, Generate, adapter import,
  cancellation, exact duration, audio ownership, and Training V1 on simulator and device.

## Training capability

Training is intentionally not frozen into the inference table. Hosts resolve the independent
`sa3_get_training_api(SA3_TRAINING_ABI_VERSION_1)` capability from
`libsa3_training_v1.h`. Training can therefore gain a new major without forcing inference-only
hosts to migrate. Its table initializes the shared V1 error type itself, so a training-only host
does not need to resolve the inference table.

The training table provides explicit initialized defaults, a size-tagged configuration and result,
size-tagged optimizer-step reports, cooperative cancellation, log and progress callbacks, and an
optional audio callback for sandboxed hosts that cannot let libsa3 decode dataset files itself.
Callback audio may be planar or interleaved. A tri-state result distinguishes fallback-to-libsa3,
success, and a host decode error. Successful buffers carry an opaque ownership token and libsa3
calls the paired release callback exactly once after copying, even if validation or allocation
fails. This makes buffer lifetime explicit for Swift and other managed-language hosts.

`run` is synchronous and training jobs must be serialized within a process. Both
`SA3_STATUS_OK_V1` and `SA3_STATUS_CANCELLED_V1` return a valid result. A cancelled training phase
may have produced a final adapter/checkpoint, while cancellation during pre-encode may not have.
Callers inspect `cancelled` and `final_adapter` rather than discarding the result.

The optional JSON config is applied first. Initialized scalar fields and non-null string fields in
the V1 config then override their JSON counterparts, while the JSON remains an escape hatch for
advanced trainer options not yet represented in V1.

## Proving a change kept the contract

Two tools, and they cover different halves.

`sa3-lib-v1-contract` is a CTest. It needs no models and checks the shape of the ABI: struct sizes
and frozen prefixes, what the initializers establish, strided adapter walking through a padded
stride, tail preservation for a future caller, and the error paths a host branches on — including
that an unresolvable model set is `MODEL_ERROR_V1`, and that an empty `variant` is passed through
rather than quietly becoming `medium`. Those last ones are pinned precisely because they are easy
to "improve" during a refactor and the change is silent.

`sa3-lib-v1-baseline` is the other half and needs a model set, so it is a tool rather than a test.
It runs eleven core scenarios, or twelve when an adapter path is supplied, and prints exact sample
counts, every reported metadata field, and an FNV-1a hash of the decoded audio. Capture stdout
before a change, capture it after, diff:

```sh
export SA3_MODELS_DIR=/path/to/models
export SA3_BASELINE_DEVICE=cpu SA3_BASELINE_SECONDS=1.0 SA3_BASELINE_STEPS=2
sa3-lib-v1-baseline > before.txt      # then make the change and rebuild
sa3-lib-v1-baseline > after.txt
diff before.txt after.txt
```

The runtime version is written to stderr as provenance. That keeps an intentional version bump out
of the behavioral diff while still recording which library produced each run.

Setting `SA3_BASELINE_DECODER_ADAPTER` to a SAME-L decoder adapter adds a check that the same request
hashes alike across repeated frugal and resident renders on one context, and the tool exits 2 if it
doesn't. A frugal render frees the autoencoder, so its adapter has to be applied again on the next one.

Anything that re-points how a request reaches the pipeline is a change no compiler can check: a
wrong field is a different take, not a build error. This is what catches that.

**Run it on CPU.** GPU backends are not necessarily run-to-run reproducible. On an AMD Radeon Pro
5300M via Metal the same binary and the same seed hash differently every run, because a
float-ordering difference in the first sampling step compounds into a different take — so a GPU
comparison reports drift that is not there. Confirm it on your own hardware by running the tool
twice unchanged before trusting any diff from it.

## No legacy surface

`libsa3.h` and the `sa3_init*` / `sa3_generate*` / `sa3_train` entry points it declared are gone.
All three controlled frontends migrated to V1, so the shims had no consumers left, and V1 no longer
routes through the legacy request structs internally either: `generate` builds the pipeline's own
parameters directly.

That removes the last place where one field meant two things. The shared mapping used to take an
`explicit_values` flag that switched ten fields between "zero means default" and "zero means zero",
because the legacy ABI wanted the first and V1 promises the second. With one ABI there is one
answer, and the initializers are the only thing that decides a default.

It also removes the only per-call state on a context. Generation metadata used to be parked on the
context between the call and a separate getter because the legacy result struct had nowhere to
carry it; `sa3_result_v1` does, so a context now holds models and nothing else.

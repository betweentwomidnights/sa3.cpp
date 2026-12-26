# Maintaining the SA3 ggml fork

`sa3.cpp` pins an exact commit from
[`betweentwomidnights/ggml`](https://github.com/betweentwomidnights/ggml). The fork carries a small
training-oriented patch stack that is not yet available in upstream ggml.

The initial patch branch is `feature/sa3-training-v0.15.3`, based on upstream ggml `v0.15.3`
(`eced84c`). It contains six focused commits:

1. CPU strided-source binary operations.
2. Autodiff backward support for `GGML_OP_CONCAT`.
3. CUDA strided-source/destination unary operations.
4. Additional allocator free-block capacity for large functional LoRA graphs.
5. CPU and CUDA F16-weight support in `OUT_PROD` backward.
6. Contiguous materialization for strided `GGML_OP_CONT` gradients.

Vulkan training is layered on that reviewed pin in
`feature/sa3-training-vulkan-v0.15.3`. Its four additional commits add Vulkan `OUT_PROD`
backward support, tile and thread-tile the shader, cover the new F32/F16 and partial-tile cases in
ggml's backend-op tests, and prevent a stale Windows `MATH_LIBRARY-NOTFOUND` cache entry from
breaking reconfiguration.

The v0.16.0 validation line is `feature/sa3-training-vulkan-v0.16.0`, based on upstream tag
`v0.16.0` (`524f974b`). The complete CPU/CUDA/Vulkan patch stack cherry-picks without conflicts.
At the pre-Metal candidate `9915b8f1`, all three sa3.cpp builds and their 16 registered tests pass,
Vulkan `OUT_PROD` passes 91/91 backend-op cases on both Intel and NVIDIA, and matched Intel inference
and training outputs are byte-identical to the v0.15.3 pin.

Metal training was developed on `feature/sa3-training-metal-v0.16.0` and merged into the v0.16.0
patch line through ggml PR #1. It adds native Metal `REPEAT_BACK`, F32/F16-weight `OUT_PROD`,
`SILU_BACK`, `RMS_NORM_BACK`, and `SOFT_MAX_BACK`; generalizes F32 binary operations for autodiff's
strided views; and fixes the wide-row non-inplace `ACC` copy dispatch. On Apple M4, all 37 registered
tests pass, Metal `OUT_PROD` passes 92/92 cases, small CPU/Metal aggregate gradient cosine is
0.9999853, CPU trainer state resumes on Metal, medium-base trains at 512 frames, and the frozen
inference WAV is byte-identical before and after the patch. A 32x16 threadgroup/SIMD-group
`OUT_PROD` tile reduces the matched medium steady step from 22.364 s to 8.649 s while keeping the
adapter byte-identical and peak RSS at 5.75 GiB. The immutable tag `sa3-training-v1-metal` points to
the exact audited commit `922875a6`; PR #1's merge commit `f75b63f6` has the same source tree.

Four pins have followed on the same v0.16.0 line. None is a new backend milestone, so none carries
a new tag, and all four are merged and reachable from `feature/sa3-training-vulkan-v0.16.0`, which
is what the pin policy below requires. The first three are described here. The fourth, `3d9d897a`,
makes Metal decline `OUT_PROD` on GPUs without SIMD-group matrices (the iOS simulator, A13 and
older), where it had trapped on dispatch.

**Q4_K_M / q5_K `get_rows`** (ggml PR #2, merge `f561ab0d`, pinned at `e9c70fd6`). Fixes k-quant
element dequantization in `get_rows` and adds gguf tensor ndims accessors. Landed with the
quantization work.

**Wide-row non-inplace `SET`** (ggml PR #3, merge `5e4d3a8c`, contains `74d2abbd`).
`ggml_metal_op_set` dispatched only `ne01` threadgroups for its `src0 -> dst` copy while
`kernel_cpy_t_t` derives its row-chunk index as `tgpig[0]/ne01`, pinning that index at 0 and
truncating every row at `nth = min(1024, ne00)` elements. The untouched tail kept whatever the
destination buffer held. sa3's DiT prepends 64 memory tokens to a `[1536, T]` activation with two
non-inplace `ggml_set` calls, so 512 of every row's 1536 channels were stale — zeros on step 1,
since fresh buffers are zeroed, and previous graph data afterwards. Scoped training on Apple was
silently corrupted: `--lora-scope core` completed normally with finite losses and a broken adapter.

Note this is the **same defect the Metal milestone above already fixed in `ACC`** — the two
functions are near-identical copies, `ggml_metal_op_acc` carries the multiplier as `ne01*nwg`, and
`ggml_metal_op_set` was missed. Treat them as a pair when touching either. `test-backend-ops`
passed 12/12 throughout because it exercises `SET` only at `ne00 = 6`, well under the 1024
threshold; `tests/set_wide_row_test.cpp` in this repo covers the real shape on whichever GPU
backend is present.

**Quantized `src0` for `OUT_PROD`** (ggml PR #4, merge `ba817aa1`, contains `2f6e2a7c`; the branch
name `feature/vulkan-out-prod-quant` predates the CUDA and Metal commits on it). This is a new
capability, not a fix: it
is what lets a LoRA train on a quantized base. The backward of `mul_mat` is
`out_prod(W, transpose(grad))`, and with `W` quantized that is the **only** op in the way — the
forward already worked, because a functional adapter never does anything with `W` except pass it to
`mul_mat`, the same property that made quantized inference work.

- **CUDA** (`c162c6ce`) — nearly free. `out-prod.cu` already dequantized a non-f32 `src0` into a
  transient pool buffer for frozen f16 weights and `ggml_get_to_fp32_cuda` covers every k-quant, so
  widening `is f16` to `is not f32` was the change.
- **Vulkan** (`18db5476`, `4d20817d`) — new `out_prod_quant.comp` with inline dequant.
- **Metal** (`2f6e2a7c`) — new `kernel_out_prod_q`, inline dequant, same SIMD-group tiling.

All three are generated for q4_K, q5_K, q6_K and q8_0 only, the types a `q4_k_m` / `q5_k_m` /
`q8_0` mix actually produces. The rest of the type table is deliberately absent until someone
validates it.

**Quantized is faster than F16 on every backend measured**, so there is no accuracy/speed tradeoff
to reason about — steady state, medium with 128 frames and `dora-rows` except where noted:

| backend | q4_K_M | F16 | |
|---|---:|---:|---|
| CUDA | 0.93 s | 1.08 s | mean of steps 6-15 |
| CUDA, 512 frames | 1.143 s | 1.178 s | counterbalanced, see below |
| Metal (M4) | 2.95 s | 3.39 s | counterbalanced, see below |
| Vulkan | 1.72 s | 1.90 s | mean of steps 6-15 |
| CPU | 29.2 s | 46.9 s | 64 frames, plain lora |

Two measurement traps, both of which produced a wrong published number before being caught.

Never trust a two-step mean: it is mostly graph build, and it inverted this exact comparison twice
during development.

**And on the M4, never trust a plain "run A then B".** The machine throttles across a sequence, so
whichever config runs first on a cool machine wins, and the effect is larger than the difference
being measured. Running q4 then F16 back to back produced 2.77 s vs 3.28 s (18%); a counterbalanced
ABBA measurement — q4/F16/F16/q4, twice, 20 steps each with a 75 s cooldown before every run — put
the same comparison at 2.95 s vs 3.39 s (14.7%). Both blocks agreed to 0.1 points and the two
configs' spreads did not overlap (q4 2.907-2.982, F16 3.349-3.412), which is the bar to insist on:
if the spreads overlap, the ordering is still doing the talking.

**512 frames inverted the sign on both machines, for both of us, in the same way.** The M4's single
A-then-B run at 512 frames reported q4 5.4% *slower*; a sequential CUDA run at 512 frames reported
q4 2.3% *slower* (1.023 vs 1.000). Both were published before either was counterbalanced. The CUDA
ABBA rerun — q4/F16/F16/q4, 60 steps each with a 60 s cooldown, mean of steps 11-60 — puts it at
**q4 1.1427 s vs F16 1.1776 s, i.e. q4 3.0% *faster***, with both pairs agreeing in sign
(early 0.974, late 0.967) and order effects of only -1.0% and -0.3%. The per-slot losses reproduce
exactly across the repeated slots (q4 0.7540 twice, F16 0.7260 twice), so the runs are deterministic
and timing is the only thing varying. q4 also had the tighter spread (sd 0.096 vs 0.132).

The lesson is not "512 frames is special" — it is that the sequential-run error is roughly the size
of the effect, so at any crop where the true difference is small it decides the answer. Where the
effect is large (128 frames, ~14%) sequential ordering happens to be survivable; where it is small
it is not, and you cannot know which case you are in before measuring properly.

Worth holding alongside this: quantization on Metal was compute-flat for *inference* (PR #23, Q8_0
1.7% faster and Q4_K_M 2.1% slower). Training gains here because `out_prod` reads the frozen weight
every backward step, so the smaller base buys bandwidth the inference path was not short of. A large
Metal speedup from quantization is not the default expectation and should be measured, not assumed
from the CUDA and Vulkan results.

Two traps are worth carrying forward, because they are the same class of bug wearing different
clothes. On Vulkan, `dequantize()` returns a **pair** whose members depend on `QUANT_R`, and for
`QUANT_R == 1` — every k-quant — `iqs` must be **even**, since the k-quants halve it internally. On
Metal the helpers instead take a *group* index and emit 16 values, so a work item must stage a whole
16-wide run of a row rather than one element; doing it per element repeats the block's scale unpack
sixteen times, and on a k-quant that unpack is the cost, not the element arithmetic. In both cases
**Q8_0 masks the mistake completely** — its layout is insensitive to the index convention — so a
Q8_0 pass is not evidence. Check a k-quant explicitly.

A short probe cannot tell you whether a quantized base *degrades an adapter as training accumulates*,
which is the failure that would matter. A full 2000-step run at 512 frames on Metal against
`train-runs/metal-full-FIXED-512-2000` — same seed, dataset, adapter family and rank, differing only
in the base encoding — says it does not:

| steps | Q4_K_M loss | F16 loss | delta |
|---|---:|---:|---:|
| 1-250 | 0.6853 | 0.6613 | +3.6% |
| 751-1000 | 0.6498 | 0.6309 | +3.0% |
| 1251-1500 | 0.6446 | 0.6285 | +2.6% |
| 1751-2000 | 0.6135 | 0.5985 | +2.5% |

The gap *narrows* monotonically, and per-step loss correlation across all 2000 steps is 0.99890 —
the same trajectory at slightly lower precision, not a different one that averages out similarly.
`tools/compare_runs.py` does this comparison and first checks that both runs drew the same sample
order, since without that the rest of the numbers mean nothing.

The gate is `test-backend-ops -o OUT_PROD`: 128/128 on Metal and 124/124 on both Vulkan devices,
220/220 on CUDA. `base_types` reaches Q4_K and Q8_0 but not Q5_K or Q6_K, and a `q4_k_m` mix emits
Q6_K, so explicit cases for those two were added alongside the Metal kernel. `supports_op` is not
always the only gate: Vulkan has a blanket assert in `ggml_vk_op_f32` permitting a quantized `src0`
only for `GET_ROWS` and `CPY`, which `OUT_PROD` had to join. Metal has no equivalent, but its
`supports_op` and the op's own assert now share `ggml_metal_op_out_prod_supports_src0` so the
supported list cannot drift from the kernel instantiations.

Two routes were rejected on Metal and the reasoning generalizes. Dequantizing to scratch and reusing
the f32 kernel, which is what CUDA does, does not cover the case that matters: Metal's `CPY` accepts
a quantized *source* only for the legacy quants (Q1_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0), so `q4_k_m`
would be left out. And the bulk-dequant plumbing is not a small change on either Vulkan or Metal —
`mul_mat` has a bespoke path precisely because dequant-to-scratch needs two-phase `prealloc` sizing,
which `out_prod` does not have. Inline dequant is smaller and already faster than F16.

## Updating the fork

Keep the official repository as `upstream` and the SA3 fork as `origin` inside the submodule:

```sh
git -C ggml remote add upstream https://github.com/ggml-org/ggml.git
git -C ggml fetch upstream --tags
```

Do not force-push a patch branch after an `sa3.cpp` commit references it. For a new upstream ggml
version, create a new branch such as `feature/sa3-training-v0.16.0`, rebase or cherry-pick the six
patches onto the reviewed upstream commit, and resolve each patch independently. Drop a patch only
after confirming that upstream contains an equivalent implementation.

Before updating the parent repository's gitlink:

1. Build every affected CPU, CUDA, Vulkan, or Metal configuration.
2. Run the registered CTest suite on every affected configuration.
3. Run ggml backend-op coverage for any newly supported operation and device class.
4. Run one medium-base and one small-base training step.
5. Apply each resulting adapter through `sa3-generate`.
6. Push the ggml branch and verify its exact commit is visible on the fork.

Then update the pinned commit in `sa3.cpp`. A fresh-clone check is required before merging:

```sh
git clone --recurse-submodules https://github.com/betweentwomidnights/sa3.cpp.git sa3-clean
git -C sa3-clean/ggml rev-parse HEAD
```

The parent repository intentionally pins a commit instead of following a moving branch. This keeps
builds reproducible while still making the downstream patch lineage explicit.

## Pin and release policy

The gitlink in each `sa3.cpp` commit is the source of truth. Fork branches are development lines,
not dependency selectors: do not add `branch = ...` to `.gitmodules`, and do not ask users to run
`git submodule update --remote`.

Create a new immutable annotated tag for each reviewed backend milestone. Never move an existing
tag when Vulkan, Metal, or another backend adds patches; push a new tag and update the `sa3.cpp`
gitlink to its exact commit. Keep every published pin reachable from the public fork so old
`sa3.cpp` revisions remain buildable.

| sa3.cpp milestone | immutable tag | upstream base | fork branch | pinned commit | trained backends |
| --- | --- | --- | --- | --- | --- |
| trainer v1 | `sa3-training-v1-cpu-cuda` | ggml `v0.15.3` (`eced84c`) | `feature/sa3-training-v0.15.3` | `cfec69c` | CPU, CUDA |
| Vulkan v1 | `sa3-training-v1-vulkan` | ggml `v0.15.3` (`eced84c`) | `feature/sa3-training-vulkan-v0.15.3` | `5a87d69c` | CPU, CUDA, Vulkan |
| Metal v1 | `sa3-training-v1-metal` | ggml `v0.16.0` (`524f974b`) | `feature/sa3-training-vulkan-v0.16.0` (PR #1) | `922875a6` | CPU, CUDA, Vulkan, Metal |
| Q4_K_M `get_rows` fix | — (bug fix) | ggml `v0.16.0` (`524f974b`) | `feature/sa3-training-vulkan-v0.16.0` (PR #2) | `e9c70fd6` | CPU, CUDA, Vulkan, Metal |
| Wide-row `SET` fix | — (bug fix) | ggml `v0.16.0` (`524f974b`) | `feature/sa3-training-vulkan-v0.16.0` (PR #3) | `5e4d3a8c` | CPU, CUDA, Vulkan, Metal |
| Quantized-base training | — (see note) | ggml `v0.16.0` (`524f974b`) | `feature/sa3-training-vulkan-v0.16.0` (PR #4) | `ba817aa1` | CPU, CUDA, Vulkan, Metal |
| Metal `OUT_PROD` SIMD-group guard | — (bug fix) | ggml `v0.16.0` (`524f974b`) | `feature/sa3-training-vulkan-v0.16.0` (direct commit) | `3d9d897a` | CPU, CUDA, Vulkan, Metal |
| Shared 0.17 fork | — (upstream refresh) | ggml `v0.17.0` (`9be31331`) | `feature/shared-sa3-acestep-v0.17` (PR #5) | `19c5421c` | CPU, CUDA, Vulkan, Metal |
| CUDA TF32 opt-out, transposed-copy contiguity | — (bug fix) | ggml `v0.17.0` (`9be31331`) | `feature/shared-sa3-acestep-v0.17` (PR #6) | `fff93d27` | CPU, CUDA, Vulkan, Metal |
| Vulkan `GGML_PREC_F32`, in-place batch stride, `PAD_REFLECT_1D` | — (bug fix) | ggml `v0.17.0` (`9be31331`) | `feature/shared-sa3-acestep-v0.17` (PR #10, with #7–#9) | `07f9348a` | CPU, CUDA, Vulkan, Metal |
| Metal `GGML_PREC_F32` in `mul_mm`, partial-simdgroup norms | — (bug fix) | ggml `v0.17.0` (`9be31331`) | `feature/shared-sa3-acestep-v0.17` (PR #11) | `f30f0cdc` | CPU, CUDA, Vulkan, Metal |
| `GGML_LIBRARY_PREFIX` | — (build) | ggml `v0.17.0` (`9be31331`) | `feature/shared-sa3-acestep-v0.17` (PR #12) | `ca7bcb6f` | CPU, CUDA, Vulkan, Metal |
| Vulkan BF16 training backward, correctness backports | — (see note) | ggml `v0.17.0` (`9be31331`) | `feature/shared-sa3-acestep-v0.17` (PRs #13, #14) | `60f49e09` | CPU, CUDA, Vulkan, Metal |
| Batch-1 `im2col` fast paths | — (performance) | ggml `v0.17.0` (`9be31331`) | `feature/shared-sa3-acestep-v0.17` (PR #15) | `9d0d910b` | CPU, CUDA, Vulkan, Metal |
| Vulkan `CONV_2D` in fp32 under coopmat | — (bug fix) | ggml `v0.17.0` (`9be31331`) | `feature/shared-sa3-acestep-v0.17` (PR #16) | `4ad3b30b` | CPU, CUDA, Vulkan, Metal |
| Upstream 0.27 | — (upstream refresh) | ggml `v0.27.0` (`a05c9922`) | `feature/shared-sa3-acestep-v0.17` (PR #19) | `b77ae790` | CPU, CUDA, Vulkan, Metal |
| Upstream 0.29 | — (upstream refresh) | ggml `v0.29.0` (`57e2c2ca`) | `feature/shared-sa3-acestep-v0.17` (PR #22, with #20, #21) | `e3db5210` | CPU, CUDA, Vulkan, Metal |
| Precompiled Metal libraries | — (build) | ggml `v0.29.0` (`57e2c2ca`) | `feature/shared-sa3-acestep-v0.17` (PR #23) | `a373144b` | CPU, CUDA, Vulkan, Metal |
| Metal `DIAG_MASK_INF` | — (see note) | ggml `v0.29.0` (`57e2c2ca`) | `feature/shared-sa3-acestep-v0.17` (PR #24) | `ccf617d2` | CPU, CUDA, Vulkan, Metal |
| `GGML_METAL_N_CB` | — (Metal setting) | ggml `v0.29.0` (`57e2c2ca`) | `feature/shared-sa3-acestep-v0.17` (PR #25) | `4789417a` | CPU, CUDA, Vulkan, Metal |
| Upstream 1.2 | — (upstream refresh) | ggml `v1.2.0` (`4b326040`) | `feature/shared-sa3-acestep-v0.17` (PR #26) | `ab697e7b` | CPU, CUDA, Vulkan, Metal |
| Pre-Volta CUDA graphs | — (CUDA setting) | ggml `v1.2.0` (`4b326040`) | `feature/shared-sa3-acestep-v0.17` (PR #28) | `3957decb` | CPU, CUDA, Vulkan, Metal |
| CUDA graph partitions | — (optional API) | ggml `v1.2.0` (`4b326040`) | `feature/shared-sa3-acestep-v0.17` (PR #29) | `b0281cbe` | CPU, CUDA, Vulkan, Metal |
| CUDA `OUT_PROD` with one row | — (bug fix) | ggml `v1.2.0` (`4b326040`) | `feature/shared-sa3-acestep-v0.17` (PR #30) | `fe905a4e` | CPU, CUDA, Vulkan, Metal |

The rows from `3d9d897a` on were filled in after the fact, from `git log --first-parent -p -- ggml`.
The fork branch is where each pin is reachable today. The PR is the ggml PR that brought the commit in.

None of them takes a tag. The upstream refreshes carry the same patch stack onto a newer base
instead of bringing up a backend. Vulkan BF16 backward and Metal `DIAG_MASK_INF` are new
capabilities on backends that were already audited, like the quantized-base row. Every pin is
reachable from `feature/shared-sa3-acestep-v0.17`.

The quantized-base row is a new capability rather than a bug fix, but it still takes no tag: it adds a kernel
to three existing backends instead of bringing up a new one, and every backend it touches was
already audited under `sa3-training-v1-metal`.

Add a row when the parent pin changes. Later backend milestones receive new immutable tags and rows
rather than changing any existing trainer-v1 tag. A pin that only fixes a bug on an existing line
gets a row but no tag: the tags mark audited backend milestones, while the requirement that every
published pin stay reachable is met by the fork branch itself.

To read the pin from a checkout rather than trusting this table:

```sh
git -C ggml rev-parse HEAD            # the exact pinned commit
git -C ggml describe --tags           # e.g. sa3-training-v1-metal-11-gba817aa1
```

`describe` is the quick sanity check — the suffix counts commits past the last audited milestone,
so `-11-` means eleven commits have landed since `sa3-training-v1-metal`.

## Updating existing clones and downstream forks

For a direct clone following `main`, disable recursive submodule fetching during the one-time
superproject update, then synchronize the cached URL and check out the exact tested pin:

```sh
git -c fetch.recurseSubmodules=false pull --ff-only
git submodule sync --recursive
git submodule update --init --recursive
```

The fetch override matters during the URL migration: recursive fetching otherwise consults the
old cached `ggml-org/ggml` URL before the new `.gitmodules` file is present and can fail with
`not our ref`.

For a downstream fork, use the same ordering around its normal merge or rebase workflow:

```sh
git -c fetch.recurseSubmodules=false fetch upstream
git merge upstream/main                 # or: git rebase upstream/main
git submodule sync --recursive
git submodule update --init --recursive
```

Fresh `--recurse-submodules` clones already use the correct URL. Later pin-only updates within this
same fork normally require only `submodule update`, but the two-command form is deliberately safe
to repeat and also handles a future URL change.

Normal downstream changes to the server, CLI, or web UI do not conflict with the ggml gitlink. A
submodule conflict occurs only when both sides intentionally change the ggml pin; resolve that by
choosing or integrating the desired ggml commit, validating it, and recording the resulting exact
gitlink. Never use `--force` in general update instructions because downstream contributors may
have local ggml work.

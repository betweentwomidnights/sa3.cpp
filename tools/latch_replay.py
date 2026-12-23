#!/usr/bin/env python3
# Owner: WINTERMUTE (created 2026-12-23)
"""Run stable_audio_3's guided Euler or ping-pong sampler over an sa3.cpp guided render and compare.

The C++ render records its start noise, sigmas and the velocity its DiT returned at each step
(SA3_PARITY_DUMP=<dir>). Here the real PyTorch sampler runs with a stand-in model that hands back
those velocities, so the DiT cancels out and any difference is in the guidance itself: head,
loss, per-step weighting, variance step, mean-guidance iterations or the Euler update.

  SA3_PARITY_DUMP=d sa3-generate ... --sampler euler --latch-gamma 0 --latch-rho R --latch-mu M \
      --latch a-F32.gguf:0.5:1.0 --latch b-F32.gguf:-1,1:0.5
  PYTHONPATH=<stable-audio-3> python tools/latch_replay.py --dump d --rho R --mu M \
      --latch a.pt:a.json:0.5:1.0 --latch b.pt:b.json:-1,1:0.5

--latch takes the checkpoint, the exporter's .json (target range), the values and the weight; values
and weight mean what they do for sa3-generate. Gamma must be 0: the two sides draw different noise.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

IO = 256


def target_from(values, cfg, frames):
    """sa3-generate's mapping: values in [-1, 1] over the clip -> the head's standardised units."""
    u = np.clip(np.array(values, dtype=np.float32), -1.0, 1.0)
    raw = cfg["norm_min"] + 0.5 * (u + 1.0) * (cfg["norm_max"] - cfg["norm_min"])
    if cfg["standardized"]:
        raw = (raw - cfg["std_mean"]) / (cfg["std_std"] if cfg["std_std"] > 1e-8 else 1.0)
    pts = np.interp(np.linspace(0.0, 1.0, frames), np.linspace(0.0, 1.0, max(len(raw), 2)),
                    raw if len(raw) > 1 else np.repeat(raw, 2))
    return torch.from_numpy(pts.astype(np.float32)).view(1, 1, frames)


def rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump", required=True)
    ap.add_argument("--latch", action="append", required=True, metavar="PT:JSON:VALUES:WEIGHT")
    ap.add_argument("--rho", type=float, required=True)
    ap.add_argument("--mu", type=float, required=True)
    ap.add_argument("--iter", type=int, default=4)
    ap.add_argument("--softclip", type=float, default=0.0)
    ap.add_argument("--tanh-gelu", action="store_true", help="give the PyTorch heads the C++ GELU approximation")
    ap.add_argument("--pingpong", action="store_true", help="the render used --sampler pingpong")
    ap.add_argument("--max-rel", type=float, default=1e-3)
    args = ap.parse_args()

    from stable_audio_3.inference.latch_guided import (sample_flow_euler_multi_latch_guided,
                                                       sample_flow_pingpong_multi_latch_guided)
    from stable_audio_3.models.latch import load_latch_from_checkpoint

    dump = Path(args.dump)
    f32 = lambda name: np.fromfile(dump / name, dtype=np.float32)
    bct = lambda name: torch.from_numpy(f32(name).reshape(-1, IO).T.copy())[None]
    sigmas = torch.from_numpy(f32("sigmas.f32"))
    steps = len(sigmas) - 1
    noise = bct("noise0.f32")
    frames = noise.shape[-1]

    guides = []
    for spec in args.latch:
        pt, js, values, weight = spec.split(":")
        cfg = json.loads(Path(js).read_text())
        head = load_latch_from_checkpoint(pt, device="cpu")
        if args.tanh_gelu:
            for m in head.modules():
                if isinstance(m, torch.nn.GELU):
                    m.approximate = "tanh"
        guides.append({"head": head, "weight": float(weight), "start_pct": 0.0, "end_pct": 1.0,
                       "loss_type": cfg["loss_type"],
                       "target": target_from([float(v) for v in values.split(",")], cfg, frames)})

    seen = []

    def stand_in(x, t, **_):
        seen.append(x[0].numpy().T.copy())
        return bct(f"step{len(seen) - 1}_v.f32")

    sampler, real_randn_like = sample_flow_euler_multi_latch_guided, torch.randn_like
    if args.pingpong:      # its only random draw (gamma is 0) is the fresh noise of each step
        sampler = sample_flow_pingpong_multi_latch_guided
        fresh = f32("stepnoise.f32").reshape(steps, frames, IO)
        torch.randn_like = lambda x, *a, **k: torch.from_numpy(fresh[len(seen) - 1].T.copy())[None]
    try:
        out = sampler(stand_in, noise, sigmas, guides, rho=args.rho, mu=args.mu, gamma=0.0, n_iter=args.iter,
                      guide_softclip=args.softclip, disable_tqdm=True)
    finally:
        torch.randn_like = real_randn_like

    worst = 0.0
    for i in range(steps):
        cpp = f32(f"step{i}_x.f32").reshape(-1, IO)
        e = rel(cpp, seen[i])
        worst = max(worst, e)
        print(f"step {i} t={float(sigmas[i]):.4f}  x at the DiT  {e:.2e}")
    cpp = f32("latent.f32").reshape(-1, IO)
    py = out[0].numpy().T
    e = rel(cpp, py)
    worst = max(worst, e)
    unguided = noise[0].numpy().T.copy()
    for i in range(steps):
        t, t_next, v = float(sigmas[i]), float(sigmas[i + 1]), f32(f"step{i}_v.f32").reshape(-1, IO)
        if args.pingpong:
            unguided = (1.0 - t_next) * (unguided - t * v) + t_next * fresh[i]
        else:
            unguided += (t_next - t) * v
    print(f"final latent      {e:.2e}   (the same velocities without guidance differ by {rel(unguided, py):.2e})")
    print(f"worst {worst:.2e} ({'ok' if worst <= args.max_rel else 'MISMATCH'}, limit {args.max_rel:g})")
    return 0 if worst <= args.max_rel else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
# Owner: WINTERMUTE (created 2026-12-23)
"""Compare one LatCH head in sa3.cpp with the same head in stable_audio_3 (PyTorch, CPU, fp32).

  PYTHONPATH=<stable-audio-3> python tools/latch_parity.py --probe build/bin/sa3-latch-probe \
      --ckpt head.pt --gguf head-F32.gguf [--latent z.npy] [--loss smooth_l1]

For each t it prints the relative L2 error ||cpp - torch|| / ||torch|| of the prediction, of the loss
gradient on the prediction, and of the gradient on the latent (the thing guidance actually applies).
--latent takes a (C, T) .npy; without it a standard-normal latent is used.
"""
import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch


def rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--latent", help="(C, T) .npy")
    ap.add_argument("--frames", type=int, default=216)
    ap.add_argument("--t", default="0.0,0.2739,0.7455,0.9944")
    ap.add_argument("--loss", help="override the head's loss type")
    ap.add_argument("--backend", default="cpu", choices=("cpu", "gpu"), help="where the C++ head runs")
    ap.add_argument("--tanh-gelu", action="store_true",
                    help="give the PyTorch head the C++ GELU approximation, to see arithmetic error alone")
    ap.add_argument("--value", type=float, default=1.0, help="target, in standard deviations above the head's mean")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-rel", type=float, default=1e-3, help="exit 1 if any error is above this")
    args = ap.parse_args()

    from stable_audio_3.inference.latch_guided import _make_latch_criterion
    from stable_audio_3.models.latch import load_latch_from_checkpoint

    torch.manual_seed(args.seed)
    head = load_latch_from_checkpoint(args.ckpt, device="cpu")
    if args.tanh_gelu:
        for m in head.modules():
            if isinstance(m, torch.nn.GELU):
                m.approximate = "tanh"
    meta = getattr(head, "metadata", {}) or {}
    loss_type = args.loss or meta.get("loss_type", "mse")
    criterion = _make_latch_criterion(loss_type, meta.get("huber_beta") or 1.0)

    if args.latent:
        x = torch.from_numpy(np.load(args.latent).astype(np.float32))
        x = x.reshape(x.shape[-2], x.shape[-1])[None]
    else:
        x = torch.randn(1, 256, args.frames)
    frames = x.shape[-1]
    channels = head.out_channels
    # A target that varies over time and channels, so pooled and per-frame losses differ.
    ramp = torch.linspace(-1.0, 1.0, frames).view(1, 1, frames)
    target = args.value + ramp.repeat(1, channels, 1) + 0.25 * torch.randn(1, channels, frames)

    worst = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        np.save(tmp / "x.npy", np.ascontiguousarray(x[0].numpy().T))
        np.save(tmp / "target.npy", np.ascontiguousarray(target[0].numpy().T))
        for t in (float(v) for v in args.t.split(",")):
            xin = x.clone().requires_grad_(True)
            pred = head(xin, torch.full((1,), t))
            pred.retain_grad()
            loss = criterion(pred, target)
            loss.backward()

            cmd = [args.probe, "--model", args.gguf, "--x", str(tmp / "x.npy"), "--target",
                   str(tmp / "target.npy"), "--t", repr(t), "--out", str(tmp / "out"),
                   "--backend", args.backend]
            if args.loss:
                cmd += ["--loss", args.loss]
            run = subprocess.run(cmd, capture_output=True, text=True)
            if run.returncode != 0:
                sys.exit(run.stderr)
            cpp_loss = float(run.stdout.strip().split()[-1])

            e_pred = rel(np.load(tmp / "out" / "pred.npy").T, pred.detach()[0].numpy())
            e_up = rel(np.load(tmp / "out" / "up.npy").T, pred.grad[0].numpy())
            e_grad = rel(np.load(tmp / "out" / "grad.npy").T, xin.grad[0].numpy())
            worst = max(worst, e_pred, e_up, e_grad)
            print(f"t={t:<7} loss torch={float(loss):.6g} cpp={cpp_loss:.6g}   "
                  f"pred {e_pred:.2e}   dL/dpred {e_up:.2e}   dL/dx {e_grad:.2e}")
    print(f"{loss_type}: worst {worst:.2e} ({'ok' if worst <= args.max_rel else 'MISMATCH'}, limit {args.max_rel:g})")
    return 0 if worst <= args.max_rel else 1


if __name__ == "__main__":
    sys.exit(main())

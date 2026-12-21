#!/usr/bin/env python3
"""Export a tensor-only SA3 control adapter checkpoint (scalar or timeseries) with PyTorch.

Mirrors tools/lora_ckpt_export.py: strips optimizer/EMA state and writes a safe
.safetensors + .json pair (never modifies the original checkpoint, never falls back
to unrestricted pickle execution).

Usage:
  python tools/control_ckpt_export.py --ckpt riffer_final.pt --out out/film_avp_release
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file


def export_control(checkpoint, output, norm_min=None, norm_max=None, unit=None, allow_unsafe_pickle=False):
    data = torch.load(checkpoint, map_location="cpu", weights_only=not allow_unsafe_pickle)
    if not isinstance(data, dict):
        raise ValueError("checkpoint must be a dict containing 'state'")
    state = data.get("state") or data.get("state_dict")
    if not isinstance(state, dict) or not state:
        raise ValueError("checkpoint needs a nonempty 'state' tensor dictionary")

    args = data.get("args") or {}
    mode = str(data.get("control_mode") or args.get("control_mode") or "scalar")
    scalar_norm = data.get("scalar_norm")
    raw_mean = float(scalar_norm[0]) if scalar_norm and len(scalar_norm) >= 2 else 0.0
    raw_std = float(scalar_norm[1]) if scalar_norm and len(scalar_norm) >= 2 else 1.0
    standardized = bool(scalar_norm is not None or mode == "scalar")

    if norm_min is None:
        norm_min = raw_mean - 2.0 * raw_std if standardized else -1.0
    if norm_max is None:
        norm_max = raw_mean + 2.0 * raw_std if standardized else 1.0

    # Infer adapter count & dimensions from tensors
    n_layers = len({int(k.split(".")[1]) for k in state if k.startswith("adapter.")})
    k0 = state.get("adapter.0.to_k.weight")
    inner_dim, control_dim = (int(k0.shape[0]), int(k0.shape[1])) if k0 is not None else (1536, int(args.get("control_dim", 768)))
    n_tokens = int(state["conditioner.tokens"].shape[0]) if "conditioner.tokens" in state else int(args.get("n_tokens", 16))
    hidden = int(state["conditioner.film.0.weight"].shape[0]) if "conditioner.film.0.weight" in state else (
        int(state["conditioner.net.0.weight"].shape[0]) if "conditioner.net.0.weight" in state else int(args.get("hidden", 256))
    )
    in_channels = int(state["conditioner.net.0.weight"].shape[1]) if "conditioner.net.0.weight" in state else 1
    conv_downs = sum(1 for k in state if k.startswith("conditioner.net.") and k.endswith(".weight")) - 2
    downsample = 2 ** max(0, conv_downs) if mode == "timeseries" else 1

    config = {
        "mode": mode,
        "field": str(data.get("scalar_field") or args.get("scalar_field") or data.get("control_feature") or ""),
        "unit": str(unit or ""),
        "control_dim": control_dim,
        "inner_dim": inner_dim,
        "depth": n_layers,
        "n_tokens": n_tokens,
        "in_channels": in_channels,
        "hidden": hidden,
        "downsample": downsample,
        "position_encoding": bool(args.get("position_encoding", True)),
        "standardized": standardized,
        "raw_mean": raw_mean,
        "raw_std": raw_std,
        "norm_min": float(norm_min),
        "norm_max": float(norm_max),
    }

    flat = {}
    for key, tensor in state.items():
        if not isinstance(key, str) or not isinstance(tensor, torch.Tensor):
            continue
        if tensor.layout != torch.strided:
            raise ValueError(f"tensor {key} must use strided storage")
        val = tensor.detach().cpu()
        if val.is_floating_point():
            val = val.float()
        flat[key] = val.contiguous().clone()

    config_json = json.dumps(config, indent=2, allow_nan=False)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    targets = [output.with_suffix(".safetensors"), output.with_suffix(".json")]
    with tempfile.TemporaryDirectory(prefix=".sa3-ctrl-", dir=output.parent) as staging:
        staged = Path(staging) / "control.safetensors"
        save_file(flat, str(staged), metadata={"control_config": config_json})
        for src, dst in ((staged, targets[0]),):
            if dst.exists():
                dst.unlink()
            shutil.copyfile(src, dst)
        targets[1].write_text(config_json, encoding="utf-8")
    return len(flat), config


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True, help="output basename (.safetensors + .json)")
    ap.add_argument("--norm-min", type=float, default=None, help="raw value mapped to normalized -1.0")
    ap.add_argument("--norm-max", type=float, default=None, help="raw value mapped to normalized +1.0")
    ap.add_argument("--unit", default=None, help="informational display unit (e.g. onsets/s, dB)")
    ap.add_argument("--allow-unsafe-pickle", action="store_true",
                    help="allow weights_only=False ONLY for trusted local training checkpoints containing optimizer objects")
    args = ap.parse_args()
    n, cfg = export_control(args.ckpt, args.out, args.norm_min, args.norm_max, args.unit, args.allow_unsafe_pickle)
    print(f"exported {n} tensors -> {args.out}.safetensors / .json  mode={cfg['mode']} depth={cfg['depth']} dim={cfg['control_dim']}")


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Export a tensor-only SA3 LatCH head checkpoint (.pt -> .safetensors + .json).

Mirrors tools/lora_ckpt_export.py and tools/control_ckpt_export.py: zero-pickle default
(weights_only=True), writes all self-describing metadata for rate-agnostic [-1, 1] steering.
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file


def export_latch(checkpoint, output, norm_min=None, norm_max=None, unit=None,
                 default_gain=512.0, allow_unsafe_pickle=False):
    data = torch.load(checkpoint, map_location="cpu", weights_only=not allow_unsafe_pickle)
    if not isinstance(data, dict):
        raise ValueError("checkpoint must be a dict containing 'state_dict'")
    state = data.get("state_dict")
    if not isinstance(state, dict) or not state:
        raise ValueError("checkpoint needs a nonempty 'state_dict'")
    # Same reading as stable_audio_3's load_latch_from_checkpoint: a Schedule-Free checkpoint's
    # averaged weights are the model to run, merged over state_dict so the buffers come along.
    if isinstance(data.get("averaged_state_dict"), dict):
        state = {**state, **data["averaged_state_dict"]}

    in_ch = int(data.get("in_channels") or state["latent_proj.weight"].shape[1])
    dim = int(state["latent_proj.weight"].shape[0])
    out_ch = int(data.get("out_channels") or state["out_proj.weight"].shape[0])
    depth = len({int(k.split(".")[1]) for k in state if k.startswith("blocks.")})
    mlp_dim = int(state["blocks.0.mlp.0.weight"].shape[0]) if "blocks.0.mlp.0.weight" in state else dim * 4
    freq_dim = int(state["t_embedder.mlp.0.weight"].shape[1]) if "t_embedder.mlp.0.weight" in state else 256
    # The rotary buffer's length is the head width / 2; most checkpoints do not store num_heads,
    # and dim // 64 is wrong for every 256-wide head (8 heads of 32).
    if "rotary_emb.inv_freq" in state:
        heads = dim // (2 * int(state["rotary_emb.inv_freq"].shape[0]))
    else:
        heads = int(data.get("num_heads") or max(1, dim // 64))
    t_inj = str(data.get("t_injection") or("adaln_zero" if "blocks.0.adaLN_mod.1.weight" in state else "concat"))
    standardized = bool(data.get("standardized", True))
    std_mean = float(data.get("std_mean", 0.0))
    std_std = float(data.get("std_std", 1.0))

    if norm_min is None:
        norm_min = std_mean - 2.0 * std_std if standardized else -1.0
    if norm_max is None:
        norm_max = std_mean + 2.0 * std_std if standardized else 1.0

    config = {
        "feature_name": str(data.get("feature_name") or ""),
        "unit": str(unit or ""),
        "t_injection": t_inj,
        "loss_type": str(data.get("loss_type") or "mse"),       # stable_audio_3's default
        "huber_beta": float(data.get("huber_beta") or 1.0),
        "in_channels": in_ch,
        "out_channels": out_ch,
        "dim": dim,
        "depth": depth,
        "heads": heads,
        "mlp_dim": mlp_dim,
        "freq_dim": freq_dim,
        "standardized": standardized,
        "std_mean": std_mean,
        "std_std": std_std,
        "norm_min": float(norm_min),
        "norm_max": float(norm_max),
        "default_gain": float(default_gain),
    }
    # Facts about the training that an app can show; absent when the checkpoint does not record them.
    for key, kind in (("epoch", int), ("avg_loss", float), ("val_loss", float), ("selected_on", str),
                      ("target_kind_default", str)):
        if data.get(key) is not None:
            config[key] = kind(data[key])

    flat = {}
    for k, v in state.items():
        if not isinstance(k, str) or not isinstance(v, torch.Tensor):
            continue
        t = v.detach().cpu()
        if t.is_floating_point():
            t = t.float()
        flat[k] = t.contiguous().clone()

    config_json = json.dumps(config, indent=2, allow_nan=False)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    targets = [output.with_suffix(".safetensors"), output.with_suffix(".json")]
    with tempfile.TemporaryDirectory(prefix=".sa3-latch-", dir=output.parent) as staging:
        staged = Path(staging) / "latch.safetensors"
        save_file(flat, str(staged), metadata={"latch_config": config_json})
        if targets[0].exists():
            targets[0].unlink()
        shutil.copyfile(staged, targets[0])
        targets[1].write_text(config_json, encoding="utf-8")
    return len(flat), config


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--norm-min", type=float, default=None)
    ap.add_argument("--norm-max", type=float, default=None)
    ap.add_argument("--unit", default=None)
    ap.add_argument("--default-gain", type=float, default=512.0,
                    help="default auto rho/mu guidance gain (matches eval/head_meta.py; 512 for medium heads)")
    ap.add_argument("--allow-unsafe-pickle", action="store_true")
    args = ap.parse_args()
    n, cfg = export_latch(args.ckpt, args.out, args.norm_min, args.norm_max, args.unit,
                          args.default_gain, args.allow_unsafe_pickle)
    print(f"exported {n} tensors -> {args.out}.safetensors / .json  feat={cfg['feature_name']} "
          f"d={cfg['dim']} depth={cfg['depth']} out={cfg['out_channels']} t_inj={cfg['t_injection']}")


if __name__ == "__main__":
    sys.exit(main())

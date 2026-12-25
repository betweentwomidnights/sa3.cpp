#!/usr/bin/env python3
# Owner: WINTERMUTE (created 2026-12-23)
"""The LatCH exporter must read a checkpoint the way stable_audio_3's loader does.

    python tests/latch_export_test.py        (needs torch and safetensors)
"""
import json
import sys
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from latch_ckpt_export import export_latch  # noqa: E402


def state(dim, heads, fill):
    """Just the keys the exporter looks at, with the rotary buffer a real head carries."""
    return {
        "latent_proj.weight": torch.full((dim, 256), fill),
        "out_proj.weight": torch.full((12, dim), fill),
        "blocks.0.attn.qkv.weight": torch.full((3 * dim, dim), fill),
        "blocks.0.mlp.0.weight": torch.full((4 * dim, dim), fill),
        "blocks.0.adaLN_mod.1.weight": torch.full((6 * dim, dim), fill),
        "t_embedder.mlp.0.weight": torch.full((dim, 256), fill),
        "rotary_emb.inv_freq": torch.ones(dim // heads // 2),
    }


def export(checkpoint):
    with tempfile.TemporaryDirectory() as tmp:
        pt = Path(tmp) / "head.pt"
        torch.save(checkpoint, pt)
        _, cfg = export_latch(pt, Path(tmp) / "out")
        return cfg, load_file(str(Path(tmp) / "out.safetensors")), json.loads((Path(tmp) / "out.json").read_text())


def main():
    failures = []

    # 256 wide with 8 heads of 32, and no num_heads stored: the shape of most heads in use.
    cfg, _, written = export({"state_dict": state(256, 8, 1.0)})
    if cfg["heads"] != 8 or written["heads"] != 8:
        failures.append(f"heads: expected 8 from rotary_emb.inv_freq, got {cfg['heads']}")

    # Schedule-Free checkpoints carry the deployable weights separately; they win, buffers come along.
    averaged = {k: v for k, v in state(256, 8, 2.0).items() if k != "rotary_emb.inv_freq"}
    cfg, tensors, _ = export({"state_dict": state(256, 8, 1.0), "averaged_state_dict": averaged})
    if float(tensors["latent_proj.weight"][0, 0]) != 2.0:
        failures.append("averaged_state_dict was ignored")
    if "rotary_emb.inv_freq" not in tensors or cfg["heads"] != 8:
        failures.append("buffers missing from the averaged export")

    # What the PyTorch side reads from a checkpoint and its defaults: no loss named means MSE.
    cfg, _, _ = export({"state_dict": state(256, 8, 1.0)})
    if cfg["loss_type"] != "mse" or cfg["huber_beta"] != 1.0 or "epoch" in cfg:
        failures.append(f"defaults: {cfg['loss_type']}, beta {cfg.get('huber_beta')}, epoch {cfg.get('epoch')}")
    cfg, _, _ = export({"state_dict": state(256, 8, 1.0), "loss_type": "smooth_l1", "huber_beta": 0.25, "epoch": 18,
                        "avg_loss": 0.1, "val_loss": None, "selected_on": "val_loss", "target_kind_default": "beat_grid"})
    got = {k: cfg.get(k) for k in ("loss_type", "huber_beta", "epoch", "avg_loss", "selected_on", "target_kind_default")}
    if got != {"loss_type": "smooth_l1", "huber_beta": 0.25, "epoch": 18, "avg_loss": 0.1, "selected_on": "val_loss",
               "target_kind_default": "beat_grid"} or "val_loss" in cfg:
        failures.append(f"training facts were not carried over: {got}")

    for f in failures:
        print("FAIL", f)
    if not failures:
        print("latch_export_test: ok")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

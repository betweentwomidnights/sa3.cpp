#!/usr/bin/env python3
"""convert_dit.py must keep what decides how a DiT is sampled: the objective and a rounded rotary table.

Run with the converter env (gguf + safetensors): .venv-convert/bin/python tests/convert_dit_test.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from gguf import GGUFReader
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[1]
EXACT = (10000.0 ** (-np.arange(16) / 16)).astype(np.float32)


def convert(tmp, objective, inv_freq):
    cfg = {"model": {"diffusion": {"diffusion_objective": objective, "config": {
        "io_channels": 256, "embed_dim": 1536, "depth": 24, "num_heads": 24, "cond_token_dim": 768,
        "num_memory_tokens": 64, "attn_kwargs": {"differential": True}, "local_add_cond_dim": 257}}}}
    (tmp / "c.json").write_text(json.dumps(cfg))
    save_file({"model.model.transformer.rotary_pos_emb.inv_freq": inv_freq,
               "model.model.transformer.memory_tokens": np.ones((64, 8), np.float32)}, str(tmp / "m.safetensors"))
    subprocess.run([sys.executable, ROOT / "tools/convert_dit.py", "--src", tmp / "m.safetensors", "--config", tmp / "c.json",
                    "--out", tmp / "o.gguf"], check=True, capture_output=True)
    r = GGUFReader(tmp / "o.gguf")
    f = r.fields.get("dit.objective")
    return (bytes(f.parts[f.data[0]]).decode() if f else None), {t.name: np.array(t.data) for t in r.tensors}


with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    for objective in ("rectified_flow", "rf_denoiser"):
        got, tensors = convert(d, objective, EXACT)
        assert got == objective, f"dit.objective is {got}, the config says {objective}"
        assert "dit.rope_factors" not in tensors, "an exact table needs no factors"
    rounded = (EXACT.view(np.uint32) & 0xFFFF0000).view(np.float32)      # bf16
    _, tensors = convert(d, "rectified_flow", rounded.copy())
    np.testing.assert_allclose(EXACT / tensors["dit.rope_factors"], rounded, rtol=1e-6)
print("convert_dit_test: ok")

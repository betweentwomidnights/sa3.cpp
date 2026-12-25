#!/usr/bin/env python3
"""Convert an exported LatCH head (.safetensors + .json) to a GGUF (arch = "sa3-latch")."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from gguf import GGUFWriter


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", required=True, help="basename of exported .safetensors/.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--default-gain", type=float, default=None,
                    help="override latch.default_gain metadata (default: JSON value or 512.0)")
    ap.add_argument("--f32", action="store_true", help="store all weights in F32 (default: F16 matrices, F32 biases/norms)")
    args = ap.parse_args()

    inp = Path(args.inp)
    cfg = json.loads(inp.with_suffix(".json").read_text())
    sd = load_file(str(inp.with_suffix(".safetensors")))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(str(out), arch="sa3-latch")
    w.add_name(f"sa3 latch ({cfg.get('feature_name', 'attr')})")
    w.add_string("latch.feature_name", str(cfg.get("feature_name", "")))
    w.add_string("latch.unit", str(cfg.get("unit", "")))
    w.add_string("latch.t_injection", str(cfg.get("t_injection", "adaln_zero")))
    w.add_string("latch.loss_type", str(cfg.get("loss_type", "smooth_l1")))
    w.add_float32("latch.huber_beta", float(cfg.get("huber_beta", 1.0)))
    for key, add in (("epoch", w.add_uint32), ("avg_loss", w.add_float32), ("val_loss", w.add_float32),
                     ("selected_on", w.add_string), ("target_kind_default", w.add_string)):
        if cfg.get(key) is not None:
            add("latch." + key, cfg[key])
    w.add_uint32("latch.in_channels", int(cfg.get("in_channels", 256)))
    w.add_uint32("latch.out_channels", int(cfg.get("out_channels", 1)))
    w.add_uint32("latch.dim", int(cfg.get("dim", 512)))
    w.add_uint32("latch.depth", int(cfg.get("depth", 8)))
    w.add_uint32("latch.heads", int(cfg.get("heads", 8)))
    w.add_uint32("latch.mlp_dim", int(cfg.get("mlp_dim", 2048)))
    w.add_uint32("latch.freq_dim", int(cfg.get("freq_dim", 256)))
    w.add_bool("latch.standardized", bool(cfg.get("standardized", True)))
    w.add_float32("latch.std_mean", float(cfg.get("std_mean", 0.0)))
    w.add_float32("latch.std_std", float(cfg.get("std_std", 1.0)))
    w.add_float32("latch.norm_min", float(cfg.get("norm_min", -1.0)))
    w.add_float32("latch.norm_max", float(cfg.get("norm_max", 1.0)))
    default_gain = args.default_gain if args.default_gain is not None else float(cfg.get("default_gain", 512.0))
    w.add_float32("latch.default_gain", float(default_gain))

    n_written = 0
    for k, arr in sorted(sd.items()):
        # Keep rotary buffers out (recomputed natively in ggml_rope_ext)
        if k.endswith(".inv_freq"):
            continue
        is_host_f32 = k.startswith("t_embedder.") or ".adaLN_mod." in k or arr.ndim == 1
        dtype = np.float32 if (args.f32 or is_host_f32) else np.float16
        w.add_tensor(k, np.ascontiguousarray(arr.astype(dtype)))
        n_written += 1

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out} ({n_written} tensors, feat={cfg.get('feature_name')}, "
          f"norm=[{cfg.get('norm_min')}, {cfg.get('norm_max')}])")


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Convert an exported SA3 control adapter (.safetensors + .json) to a GGUF (arch = "sa3-control").

Mirrors tools/convert_lora.py. Renames:
  adapter.<l>.{to_k,to_v,to_out}.weight -> ctrl.<l>.{to_k,to_v,to_out}.weight
  conditioner.<k>                       -> cond.<k>

Emits F16 by default (--f32 for F32) so control adapters stay compact (~239 MB for 24-layer medium).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from gguf import GGUFWriter


def rename_key(k: str):
    if k.startswith("adapter."):
        return "ctrl." + k[len("adapter."):]
    if k.startswith("conditioner."):
        return "cond." + k[len("conditioner."):]
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="inp", required=True, help="basename of exported .safetensors/.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--f32", action="store_true", help="store tensors as F32 (default: F16 for adapter weights, F32 for conditioner)")
    args = ap.parse_args()

    inp = Path(args.inp)
    cfg = json.loads(inp.with_suffix(".json").read_text())
    sd = load_file(str(inp.with_suffix(".safetensors")))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(str(out), arch="sa3-control")
    w.add_name(f"sa3 {cfg.get('mode', 'scalar')} control ({cfg.get('field', 'attr')})")
    w.add_string("control.mode", str(cfg.get("mode", "scalar")))
    w.add_string("control.field", str(cfg.get("field", "")))
    w.add_string("control.unit", str(cfg.get("unit", "")))
    w.add_uint32("control.dim", int(cfg.get("control_dim", 768)))
    w.add_uint32("control.inner_dim", int(cfg.get("inner_dim", 1536)))
    w.add_uint32("control.depth", int(cfg.get("depth", 24)))
    w.add_uint32("control.n_tokens", int(cfg.get("n_tokens", 16)))
    w.add_uint32("control.in_channels", int(cfg.get("in_channels", 1)))
    w.add_uint32("control.hidden", int(cfg.get("hidden", 256)))
    w.add_uint32("control.downsample", int(cfg.get("downsample", 1)))
    w.add_bool("control.position_encoding", bool(cfg.get("position_encoding", True)))
    w.add_bool("control.standardized", bool(cfg.get("standardized", False)))
    w.add_float32("control.raw_mean", float(cfg.get("raw_mean", 0.0)))
    w.add_float32("control.raw_std", float(cfg.get("raw_std", 1.0)))
    w.add_float32("control.norm_min", float(cfg.get("norm_min", -1.0)))
    w.add_float32("control.norm_max", float(cfg.get("norm_max", 1.0)))

    n_written = 0
    for k, arr in sorted(sd.items()):
        name = rename_key(k)
        if name is None:
            print(f"  ! skipped unknown key: {k}")
            continue
        is_cond = name.startswith("cond.")
        dtype = np.float32 if (args.f32 or is_cond or arr.ndim == 1) else np.float16
        w.add_tensor(name, np.ascontiguousarray(arr.astype(dtype)))
        n_written += 1

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {out} ({n_written} tensors, mode={cfg.get('mode')}, depth={cfg.get('depth')}, "
          f"norm=[{cfg.get('norm_min')}, {cfg.get('norm_max')}])")


if __name__ == "__main__":
    sys.exit(main())

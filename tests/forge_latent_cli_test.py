#!/usr/bin/env python3
"""Latents out of sa3-generate, and decode/encode on their own.

Needs real models, so it is skipped unless SA3_TEST_MODELS names a folder holding them.

    SA3_TEST_MODELS=models python3 tests/forge_latent_cli_test.py build/bin/sa3-generate
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

MODELS = os.environ.get("SA3_TEST_MODELS")


def pick(models: Path, *patterns: str) -> Path:
    for pattern in patterns:
        hits = sorted(p for p in models.glob(pattern) if "base" not in p.name)
        if hits:
            return hits[0]
    raise SystemExit(f"no model matching {patterns} in {models}")


def model_args(models: Path) -> list:
    return ["--dit", str(pick(models, "dit-medium-F32.gguf", "stable-audio-3-medium-dit-*.gguf")),
            "--same", str(pick(models, "same-l-F32.gguf", "stable-audio-3-medium-same-l-*.gguf")),
            "--cond", str(pick(models, "cond-medium.gguf", "stable-audio-3-medium-conditioner-*.gguf")),
            "--t5", str(pick(models, "t5gemma.gguf", "t5gemma-*-encoder-*.gguf")),
            "--tok", str(pick(models, "tokenizer.gguf", "t5gemma-*-vocab.gguf"))]


def run(exe, *args, check=True):
    r = subprocess.run([exe, *map(str, args)], capture_output=True, text=True, timeout=1800)
    if check and r.returncode != 0:
        raise AssertionError(f"exit {r.returncode}: {' '.join(map(str, args))}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r


def main() -> int:
    if not MODELS:
        print("skipped: set SA3_TEST_MODELS")
        return 0
    exe = str(Path(sys.argv[1]).resolve())
    models = Path(MODELS).resolve()
    keep = os.environ.get("SA3_TEST_KEEP")
    tmp = Path(keep) if keep else Path(tempfile.mkdtemp(prefix="sa3-forge-"))
    tmp.mkdir(parents=True, exist_ok=True)
    common = [*model_args(models), "--prompt", "drums", "--duration", "3", "--steps", "4", "--seed", "7",
              "--decode-chunk-size", "128", "--no-peak-normalize", "--no-limiter"]

    run(exe, *common, "--out", tmp / "a.wav", "--latent-out", tmp / "a.npy", "--audio-out", tmp / "a.audio.npy")
    z, a = np.load(tmp / "a.npy"), np.load(tmp / "a.audio.npy")
    assert z.ndim == 2 and z.shape[0] == 256 and z.dtype == np.float32, z.shape
    assert a.ndim == 2 and a.shape[0] == 2 and a.shape[1] == 3 * 44100, a.shape
    assert np.isfinite(z).all() and np.isfinite(a).all()
    assert 0.3 < z.std() < 3.0, z.std()
    print(f"latents out: {z.shape}, std {z.std():.3f}; audio {a.shape}")

    run(exe, *common, "--out", tmp / "a2.wav", "--latent-out", tmp / "a2.npy", "--audio-out", tmp / "a2.audio.npy")
    assert np.array_equal(z, np.load(tmp / "a2.npy")) and np.array_equal(a, np.load(tmp / "a2.audio.npy"))
    print("same seed, same files")

    # the codec on its own: no text encoder or DiT involved
    codec = model_args(models)
    off = ["--no-peak-normalize", "--no-limiter"]
    run(exe, *codec, "--decode", tmp / "a.npy", "--audio-out", tmp / "b.audio.npy", *off)
    b = np.load(tmp / "b.audio.npy")
    n = a.shape[1]                       # the render is trimmed to the requested length; decode is not
    assert b.shape[0] == 2 and b.shape[1] == z.shape[1] * 4096, b.shape
    assert np.abs(a - b[:, :n]).max() <= 1e-6, np.abs(a - b[:, :n]).max()
    print("decode of a render's latent gives the render")

    run(exe, *codec, "--encode", tmp / "b.audio.npy", "--latent-out", tmp / "c.npy")
    c = np.load(tmp / "c.npy")
    assert c.shape == z.shape, (c.shape, z.shape)
    cos = float((c * z).sum() / (np.linalg.norm(c) * np.linalg.norm(z)))
    assert cos > 0.8, cos
    print(f"encode of that audio: cosine {cos:.3f} with the latent it came from")

    # tiled decode and encode agree with themselves on a latent longer than one tile
    run(exe, *codec, "--decode", tmp / "a.npy", "--audio-out", tmp / "d.audio.npy",
        "--decode-chunk-size", "32", "--decode-overlap", "8", *off)
    d = np.load(tmp / "d.audio.npy")
    assert d.shape == b.shape and np.abs(d - b).max() < 0.2, np.abs(d - b).max()

    bad = run(exe, *codec, "--decode", tmp / "b.audio.npy", "--audio-out", tmp / "x.npy", check=False)
    assert bad.returncode != 0 and "256" in bad.stderr and not (tmp / "x.npy").exists(), bad.stderr[-500:]
    print("a file that is not a latent is refused")
    print("forge_latent_cli_test: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())

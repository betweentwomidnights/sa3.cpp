#!/usr/bin/env python3
"""sa3-server: latents, conditioning and float audio through the work folder, /decode, /encode, --dit.

Needs real models, so it is skipped unless SA3_TEST_MODELS names a folder holding them.

    SA3_TEST_MODELS=models python3 tests/forge_server_test.py build/bin/sa3-server
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

import numpy as np

MODELS = os.environ.get("SA3_TEST_MODELS")
FIVE = {  # published name -> names this may have locally
    "stable-audio-3-medium-dit-1.5B-v1.0-F32.gguf": ["dit-medium-F32.gguf", "stable-audio-3-medium-dit-1.5B-v1.0-F32.gguf"],
    "stable-audio-3-medium-same-l-v1.0-F32.gguf": ["same-l-F32.gguf", "stable-audio-3-medium-same-l-v1.0-F32.gguf"],
    "stable-audio-3-medium-conditioner-v1.0-F32.gguf": ["cond-medium.gguf", "stable-audio-3-medium-conditioner-v1.0-F32.gguf"],
    "t5gemma-b-b-ul2-encoder-0.3B-v1.0-F32.gguf": ["t5gemma.gguf", "t5gemma-b-b-ul2-encoder-0.3B-v1.0-F32.gguf"],
    "t5gemma-b-b-ul2-v1.0-vocab.gguf": ["tokenizer.gguf", "t5gemma-b-b-ul2-v1.0-vocab.gguf"],
}
PLAIN = {"peak_normalize_db": None, "limiter_ceiling_db": None, "decode_chunk_size": 128, "decode_overlap": 32}


def model_dir(into: Path, skip=()) -> Path:
    into.mkdir()
    for published, locals_ in FIVE.items():
        if published in skip:
            continue
        src = next(Path(MODELS).resolve() / n for n in locals_ if (Path(MODELS) / n).exists())
        try:
            (into / published).symlink_to(src)
        except OSError:         # Windows without the symlink privilege
            os.link(src, into / published)
    return into


class Server:
    def __init__(self, exe, models, extra, log):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.log = open(log, "w")
        self.proc = subprocess.Popen([exe, "--port", str(self.port), "--models-dir", str(models),
                                      "--encoding", "f32", *extra], stdout=self.log, stderr=subprocess.STDOUT,
                                     cwd=str(Path(log).parent))
        for _ in range(200):
            try:
                self.call("GET", "/health")
                return
            except (urllib.error.URLError, ConnectionError):
                time.sleep(0.05)
        raise AssertionError(f"server did not start, see {log}")

    def call(self, method, path, body=None):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", method=method,
                                     data=None if body is None else json.dumps(body).encode())
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")

    def job(self, path, body, timeout=900):
        status, reply = self.call("POST", path, body)
        assert status == 200, (path, status, reply)
        end = time.time() + timeout
        while time.time() < end:
            _, poll = self.call("GET", f"/poll_status/{reply['session_id']}")
            if poll["status"] in ("completed", "failed"):
                return poll
            time.sleep(0.2)
        raise AssertionError(f"{path}: job did not finish")

    def stop(self):
        self.proc.terminate()
        self.proc.wait(timeout=30)
        self.log.close()


def latent_ops(srv, work, render, z):
    """latent_in, regenerate, hold_depth, sigmas, decode: the render works on a given latent."""
    T = z.shape[1]
    base = {**render, "conditioning_seconds_total": 3.0, "latent_out": "o.npy", "decode": False}

    def run(**over):
        done = srv.job("/generate", {**base, **over})
        assert done["status"] == "completed", (over, done)
        assert "audio_data" not in done and not done.get("audio_file"), "decode: false still made audio"
        out = np.load(work / "o.npy")
        assert out.shape == (256, T) and np.isfinite(out).all(), out.shape
        return out

    def off(a, b, frames=slice(None)):
        return float(np.linalg.norm(a[:, frames] - b[:, frames]) / np.linalg.norm(b[:, frames]))

    plain = run()
    assert np.array_equal(plain, z), "decode: false must not change the latent"
    src = {"latent_in": "g.npy"}
    low, high = run(**src, init_noise_level=0.2, seed=8), run(**src, init_noise_level=0.9, seed=8)
    assert off(low, z) < 0.5 * off(high, z), (off(low, z), off(high, z))

    # hold: tools/latent_replay.py compares it with PyTorch; here, that it acts per frame. The last step still takes
    # the model's estimate, as in PyTorch, and the caller splices the held frames back.
    level = {"init_noise_level": 0.9, "seed": 8}
    half = run(**src, **level, hold_depth=[0.0] * (T // 2) + [0.9] * (T - T // 2))
    first, second = slice(0, T // 2), slice(T // 2 + 4, T)
    assert off(half, z, first) < 0.8 * off(high, z, first) and off(half, high, first) > off(half, high, second), \
        ("hold is not per frame", off(half, z, first), off(high, z, first))
    assert np.array_equal(run(**src, **level, hold_depth=[1.0] * T), high)

    # regenerate: two windows; the kept part follows the source, the windows do not
    windows = [[20, 40], [60, 98]]
    inp = run(**src, seed=8, regenerate=windows)
    assert off(inp, z, slice(0, 16)) < off(inp, z, slice(22, 38)), (off(inp, z, slice(0, 16)), off(inp, z, slice(22, 38)))
    assert not np.array_equal(inp, run(**src, seed=8, regenerate=[[20, 40]])), "only the first window counts"
    short = z[:, :50]
    np.save(work / "short.npy", short)
    run(latent_in="short.npy", seed=8, regenerate=[[50, 98]])

    # a short latent goes on as encoded silence, which is not a zero latent
    np.save(work / "quiet.npy", np.zeros((2, T * 4096), np.float32))
    assert srv.job("/encode", {"audio": "quiet.npy", "latent_out": "quiet.z.npy"})["status"] == "completed"
    quiet = np.load(work / "quiet.z.npy")
    np.save(work / "padded.npy", np.concatenate([short, quiet[:, 50:]], axis=1))
    np.save(work / "zeros.npy", np.concatenate([short, np.zeros_like(short, shape=(256, T - 50))], axis=1))
    for how in ({"init_noise_level": 0.5}, {"regenerate": [[20, 40]]}):
        padded = run(latent_in="padded.npy", seed=8, **how)
        ours, zeros = (off(run(latent_in=name, seed=8, **how), padded) for name in ("short.npy", "zeros.npy"))
        # relative only: Vulkan's 16-bit maths moves encoded silence by several percent with its position
        assert ours < 0.2 * zeros, (how, ours, zeros)
        print(f"short latent, {next(iter(how))}: {ours:.4f} from silence, a zero latent would be {zeros:.2f}")

    # unless every padded frame is regenerated: then the padding is never read
    windows = {"regenerate": [[50, 70], [70, T]]}
    assert np.array_equal(run(latent_in="short.npy", seed=8, **windows), run(latent_in="zeros.npy", seed=8, **windows))

    lin = [1.0, 0.75, 0.5, 0.25, 0.0]
    assert off(run(sigmas=lin), z) > 1e-3
    for bad, named in (({"regenerate": [[1, 2]]}, "latent_in"), ({"hold_depth": [0.5] * T}, "latent_in"),
                       ({**src, "regenerate": [[5, 5]]}, "regenerate"), ({**src, "regenerate": [[-1, 5]]}, "regenerate"),
                       ({**src, "regenerate": [[1, 2]], "hold_depth": [0.5] * T}, "hold_depth"),
                       ({**src, "hold_depth": ["x"]}, "hold_depth"), ({"latent_in": "no.npy"}, "no.npy"),
                       ({"sigmas": lin[:-1]}, "sigmas"), ({"sigmas": [1, .5, .6, .1, 0]}, "sigmas"),
                       ({"sigmas": [1, .5, .4, .1, .05]}, "sigmas"), ({"decode": 0}, "decode"),
                       ({"decode": False, "latent_out": None}, "latent_out"), ({"decode": False, "audio_out": "p.npy"}, "audio_out"),
                       ({**src, "latent_out": "g.npy"}, "overwrite")):
        status, reply = srv.call("POST", "/generate", {**base, **bad})
        assert status == 400 and named in reply.get("error", ""), (bad, status, reply)
    done = srv.job("/generate", {**base, **src, "init_noise_level": 0.5, "hold_depth": [0.5] * (T - 1)})
    assert done["status"] == "failed" and "hold_depth" in done["error"], done
    print(f"latent in: re-noise 0.2 / 0.9 moves it {off(low, z):.2f} / {off(high, z):.2f}, "
          f"inpaint keeps {off(inp, z, slice(0, 16)):.2f} and changes {off(inp, z, slice(22, 38)):.2f}")


def cond_ops(srv, work, render, z):
    """cond_out, cond_in, /encode_prompt: saved conditioning stands in for the prompt it came from."""
    def run(**over):
        done = srv.job("/generate", {**render, "latent_out": "co.npy", "decode": False, **over})
        assert done["status"] == "completed", (over, done)
        return np.load(work / "co.npy")

    def off(a, b):
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))

    other = "slow ambient pads"
    for prompt, name in ((render["prompt"], "drums.npy"), (other, "pads.npy")):
        done = srv.job("/encode_prompt", {"prompt": prompt, "cond_out": name})
        assert done["status"] == "completed" and done["cond_file"] == name, done
    drums, pads = np.load(work / "drums.npy"), np.load(work / "pads.npy")
    assert drums.shape == (256, 768) and drums.dtype == np.float32, drums.shape
    assert not np.array_equal(drums[0], pads[0]) and np.array_equal(drums[-1], pads[-1]), "the padding differs by prompt"

    assert np.array_equal(run(cond_out="used.npy"), z) and np.array_equal(np.load(work / "used.npy"), drums)
    given = {"prompt": "", "cond_in": "drums.npy"}
    assert np.array_equal(run(**given, cond_out="used.npy"), z), "saved conditioning is not the prompt"
    assert np.array_equal(np.load(work / "used.npy"), drums)
    guided = {"cfg_scale": 4.0, "negative_prompt": "vocals"}
    assert np.array_equal(run(**given, **guided), run(**guided)), "cond_in with a negative prompt"

    np.save(work / "half.npy", drums.astype(np.float16))
    half, pad = off(run(prompt="", cond_in="half.npy"), z), off(run(prompt="", cond_in="pads.npy"), z)
    assert half < 0.3 * pad, (half, pad)

    def lane(**how):
        return {"lora_lanes": [{"envelope": [[0, 0], [3, 1]], **how}]}
    mixed = run(**lane(prompt=other))
    assert not np.array_equal(mixed, z)
    assert np.array_equal(run(**given, **lane(cond_in="pads.npy")), mixed), "a lane's cond_in is not its prompt"

    for array, named in ((z, "(256, 768)"), (np.full_like(drums, np.nan), "non-finite")):
        np.save(work / "bad.npy", array)
        done = srv.job("/generate", {**render, "prompt": "", "cond_in": "bad.npy"})
        assert done["status"] == "failed" and named in done["error"], done
    print(f"conditioning files: exact in float32, {half:.3f} off in float16, another prompt {pad:.2f}")


def sample_ops(srv, work, render):
    """cond_sample: conditioning drawn from a pool of prompts."""
    def run(sample, path="/generate", **over):
        body = {"cond_out": "s.npy", "cond_sample": sample}
        if path == "/generate":
            body = {**render, "prompt": "", "latent_out": "so.npy", "decode": False, **body, **over}
        done = srv.job(path, body)
        assert done["status"] == "completed", (sample, done)
        return done["cond_sample"], np.load(work / "s.npy"), np.load(work / "so.npy")

    pool = ["slow ambient pads, warm tape", "drum and bass, chopped amen break", "solo jazz piano", "acid techno"]
    rows = {}
    for p in pool:
        assert srv.job("/encode_prompt", {"prompt": p, "cond_out": "p.npy"})["status"] == "completed"
        rows[p] = np.load(work / "p.npy")
    pad = rows[pool[0]][-1]

    ask = {"prompts": pool, "seed": 3, "sources": 2, "tokens": 12}
    info, cross, z = run(ask)
    assert info["sampler"] == "cross" and info["tokens"] == 12 and info["seed"] == 3 and len(info["sources"]) == 2, info
    for i, row in enumerate(cross[:12]):
        assert (rows[info["sources"][i % 2]] == row).all(1).any(), f"token {i} is not one of its source's"
    assert (cross[12:] == pad).all() and np.isfinite(z).all()
    again, same, z2 = run(ask, seed=8)
    assert again == info and np.array_equal(same, cross) and not np.array_equal(z2, z), "the draw moved with the render's seed"
    assert np.array_equal(run(ask, "/encode_prompt")[1], cross)
    assert srv.job("/generate", {**render, "prompt": "", "cond_in": "s.npy", "latent_out": "si.npy", "decode": False})[
        "status"] == "completed" and np.array_equal(np.load(work / "si.npy"), z), "a saved draw is not the draw"

    info, default, _ = run({"prompts": pool})
    assert info["seed"] == render["seed"] and len(info["sources"]) == 3, info
    info, bag, z = run({**ask, "sampler": "bag", "sources": None})
    assert info == {"sampler": "bag", "seed": 3, "tokens": 12} and (bag[12:] == pad).all() and np.isfinite(z).all(), info
    mean = run({"sampler": "bag", "prompts": pool, "tokens": 2, "temperature": 0}, "/encode_prompt")[1][:2]
    tokens = np.concatenate([r[~(r == pad).all(1)] for r in rows.values()])
    assert np.abs(mean - tokens.mean(0)).max() < 1e-3 * np.abs(tokens).max(), "temperature 0 is not the mean token"
    print("cond_sample: cross deals real tokens, bag centres on the pool, both repeat")


def curve_ops(srv, work, render, z):
    """strength_curve: kept, regenerated and in-between stretches of a latent and of a WAV."""
    T, fps = z.shape[1], 44100 / 4096
    base = {**render, "prompt": "slow ambient pads", "seed": 8, "steps": 8, "latent_out": "cu.npy"}

    def run(**over):
        done = srv.job("/generate", {**base, **over})
        assert done["status"] == "completed", (over, done)
        return np.load(work / "cu.npy")

    def off(a, b, frames=slice(None)):
        return float(np.linalg.norm(a[:, frames] - b[:, frames]) / np.linalg.norm(b[:, frames]))

    src = {"latent_in": "g.npy", "decode": False, "conditioning_seconds_total": 3.0}
    edge = [[0, 0], [20 / fps, 0], [20 / fps, 1]]
    hard, old = run(**src, strength_curve=edge), run(**src, regenerate=[[20, T]])
    assert np.array_equal(hard[:, :20], z[:, :20]), "kept frames are not the source"
    assert np.array_equal(hard[:, 20:], old[:, 20:]), "a 0/1 curve is not the same inpaint as regenerate"
    assert np.array_equal(run(**src, strength_curve=[[0, 0]]), z), "strength 0 is not the source"
    flat = {s: run(**src, strength_curve=[[0, s]]) for s in (0.2, 0.4, 0.6, 0.8, 1.0)}
    moved = [off(x, z) for x in flat.values()]
    assert moved[0] < 0.6 * moved[-1] and all(a < b + 0.05 for a, b in zip(moved, moved[1:])), moved
    # Free at the start, held later: each end against the same frames of a flat curve.
    fall, start, later = run(**src, strength_curve=[[0, 1], [1, 0.1]]), slice(0, 8), slice(12, 24)
    assert off(fall, z, start) > 1.5 * off(flat[0.2], z, start), "the free end of the curve is held"
    assert off(fall, z, later) < 0.5 * off(flat[1.0], z, later), "the held end of the curve is free"

    # a WAV: kept audio comes back sample for sample, and a curve past the end continues it
    seconds = 4.3
    t = np.arange(int(seconds * 44100)) / 44100
    wav = (0.3 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 2 * t)) * 16000).astype("<i2")
    with wave.open(str(work / "tone.wav"), "wb") as w:
        w.setnchannels(2), w.setsampwidth(2), w.setframerate(44100)
        w.writeframes(np.repeat(wav, 2).tobytes())
    tone = np.repeat(wav[None] / 32768, 2, 0)
    for curve, end in (([[0, 0], [1, 0], [1, 1], [2, 1], [2, 0]], seconds), ([[0, 0], [4, 0], [4, 1], [6, 1]], 6)):
        run(init_path=str(work / "tone.wav"), strength_curve=curve, audio_out="cu.audio.npy")
        a = np.load(work / "cu.audio.npy")
        assert a.shape == (2, round(end * 44100)) and np.isfinite(a).all(), (a.shape, end)
        keep = slice(0, 35000) if end == seconds else slice(0, int(3.7 * 44100))
        assert np.abs(a[:, keep] - tone[:, keep]).max() < 1e-4, "kept audio is not the source"
        new = slice(48000, 80000) if end == seconds else slice(5 * 44100, 6 * 44100)
        assert np.abs(a[:, new]).max() > 1e-3 and (end > seconds or np.abs(a[:, new] - tone[:, new]).max() > 1e-2), "nothing was regenerated"
    print("strength_curve: " + " / ".join(f"{m:.2f}" for m in moved) + " from the source at 0.2 to 1, kept audio exact")


def main() -> int:
    if not MODELS:
        print("skipped: set SA3_TEST_MODELS")
        return 0
    exe = str(Path(sys.argv[1]).resolve())
    tmp = Path(tempfile.mkdtemp(prefix="sa3-forge-server-"))
    work = tmp / "work folder å"
    work.mkdir()
    render = {"prompt": "drums", "duration": 3, "steps": 4, "seed": 7, "cfg_scale": 1.0, **PLAIN}

    srv = Server(exe, model_dir(tmp / "models"), ["--work-dir", str(work)], tmp / "server.log")
    try:
        done = srv.job("/generate", {**render, "latent_out": "g.npy", "audio_out": "g.audio.npy"})
        assert done["status"] == "completed", done
        assert "audio_data" not in done and done["audio_file"] == "g.audio.npy" and done["latent_file"] == "g.npy", done
        z, a = np.load(work / "g.npy"), np.load(work / "g.audio.npy")
        assert z.shape[0] == 256 and a.shape == (2, 3 * 44100) and np.isfinite(z).all(), (z.shape, a.shape)
        print(f"render to files: latent {z.shape}, audio {a.shape}")

        done = srv.job("/decode", {"latent": "g.npy", "audio_out": "d.npy"})
        assert done["status"] == "completed", done
        d = np.load(work / "d.npy")
        assert d.shape == (2, z.shape[1] * 4096) and np.abs(d[:, :a.shape[1]] - a).max() <= 1e-6, d.shape
        print("/decode of the latent gives the render")

        done = srv.job("/encode", {"audio": "d.npy", "latent_out": "e.npy"})
        assert done["status"] == "completed" and done["latent_file"] == "e.npy", done
        e = np.load(work / "e.npy")
        cos = float((e * z).sum() / (np.linalg.norm(e) * np.linalg.norm(z)))
        assert e.shape == z.shape and cos > 0.8, (e.shape, cos)
        print(f"/encode: cosine {cos:.3f}")

        # padding_mask: 3 s of drums sit in a 98-frame canvas of which 97 are valid
        done = srv.job("/generate", {**render, "padding_mask": True, "latent_out": "m.npy", "audio_out": "m.audio.npy"})
        m = np.load(work / "m.npy")
        assert done["status"] == "completed" and m.shape == z.shape and np.isfinite(m).all(), done
        assert not np.array_equal(m, z), "the padding_mask field does nothing"
        status, reply = srv.call("POST", "/generate", {**render, "padding_mask": "yes"})
        assert status == 400 and "padding_mask" in reply["error"], (status, reply)
        print(f"padding_mask changes the latent by {np.linalg.norm(m - z) / np.linalg.norm(z):.3f}")

        latent_ops(srv, work, render, z)
        cond_ops(srv, work, render, z)
        sample_ops(srv, work, render)
        curve_ops(srv, work, render, z)

        # the counts the Hugging Face tokenizer of the model gives
        for text, n in (("", 0), ("drums", 1), ("drum and bass, 174 BPM", 9), ("word " * 400, 401),
                        ("Ääniä, köyhä öljy – 🎵\nnew line", 16)):
            status, reply = srv.call("POST", "/tokenize", {"text": text})
            assert status == 200 and reply["max_tokens"] == 256, reply
            assert reply["tokens"] == n, (text[:20], reply)
        assert srv.call("POST", "/tokenize", {"text": 3})[0] == 400

        # names, never paths
        for path, body in (("/generate", {**render, "latent_out": "../x.npy"}),
                           ("/generate", {**render, "audio_out": str(tmp / "x.npy")}),
                           ("/decode", {"latent": "../g.npy", "audio_out": "y.npy"}),
                           ("/decode", {"latent": "g.npy"}),
                           ("/decode", {"latent": "nothing.npy", "audio_out": "y.npy"}),
                           ("/encode", {"audio": "d.npy"})):
            status, reply = srv.call("POST", path, body)
            assert status == 400 and reply.get("error"), (path, body, status, reply)
        assert not (tmp / "x.npy").exists()

        np.save(work / "wrong.npy", np.zeros((128, 10), np.float32))
        done = srv.job("/decode", {"latent": "wrong.npy", "audio_out": "y.npy"})
        assert done["status"] == "failed" and "256" in done["error"] and not (work / "y.npy").exists(), done
        bad = z.copy()
        bad[3, 5] = np.nan
        np.save(work / "nan.npy", bad)
        done = srv.job("/decode", {"latent": "nan.npy", "audio_out": "y.npy"})
        assert done["status"] == "failed" and not (work / "y.npy").exists(), done
        print("paths, missing files, wrong shapes and NaN are refused")
    finally:
        srv.stop()

    srv = Server(exe, tmp / "models", [], tmp / "no-work-dir.log")
    try:
        for path, body in (("/generate", {**render, "latent_out": "g.npy"}), ("/decode", {"latent": "g.npy", "audio_out": "d.npy"})):
            status, reply = srv.call("POST", path, body)
            assert status == 400 and "--work-dir" in reply["error"], (status, reply)
        print("without --work-dir the file features are refused")
    finally:
        srv.stop()

    # --dit stands in for the variant's own DiT; this folder has none. With the base model this is medium-base.
    base = sorted(Path(MODELS).resolve().glob("stable-audio-3-medium-base-dit-*.gguf"))
    dit = base[0] if base else Path(MODELS).resolve() / "dit-medium-F32.gguf"
    nodit = model_dir(tmp / "nodit", skip=("stable-audio-3-medium-dit-1.5B-v1.0-F32.gguf",))
    srv = Server(exe, nodit, ["--work-dir", str(work), "--dit", str(dit)], tmp / "dit.log")
    try:
        done = srv.job("/generate", {**render, "cfg_scale": 6.0 if base else 1.0, "latent_out": "b.npy", "audio_out": "b.audio.npy"})
        assert done["status"] == "completed", done
        b = np.load(work / "b.npy")
        assert b.shape == z.shape and np.isfinite(b).all(), b.shape
        # the override is really what ran: a different DiT gives a different latent, the same file the same one
        assert np.array_equal(b, z) == (not base), (dit.name, b.std())
        print(f"--dit {dit.name}: latent std {b.std():.3f}")
        if base:    # medium-base is rectified flow: left to itself the engine must take Euler, as stable_audio_3 does
            runs = {}
            for sampler in ("euler", "dpmpp"):
                done = srv.job("/generate", {**render, "cfg_scale": 6.0, "sampler": sampler, "latent_out": f"{sampler}.npy",
                                             "audio_out": f"{sampler}.audio.npy"})
                assert done["status"] == "completed", done
                assert done["meta"]["sampler"] == sampler, done["meta"]
                runs[sampler] = np.load(work / f"{sampler}.npy")
            assert not np.array_equal(runs["euler"], runs["dpmpp"]), "the sampler field does nothing"
            done = srv.job("/generate", {**render, "decode": False, "latent_out": "nodecode.npy"})
            assert done["status"] == "completed" and done["meta"]["sampler"] == "euler", done    # not "auto"
            assert np.array_equal(b, runs["euler"]), "auto did not pick Euler for the base model"
            status, reply = srv.call("POST", "/generate", {**render, "sampler": "heun"})
            assert status == 400, (status, reply)
            print("base model samples with Euler")
    finally:
        srv.stop()

    print("forge_server_test: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())

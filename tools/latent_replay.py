#!/usr/bin/env python3
"""Replay a C++ render that started from a latent in stable_audio_3's own sampler (PyTorch, CPU).

The server records its noise, schedule, conditioning and the velocity of every step (SA3_PARITY_DUMP). The PyTorch
sampler then runs with a stand-in model that hands those velocities back, so what is compared is everything around
the model: the re-noised start, the per-frame hold, the inpaint conditioning, the schedule and the step rule.

  PYTHONPATH=<stable-audio-3>:<SAO/eval> python tools/latent_replay.py --server build/bin/sa3-server \\
      --models-dir models [--dit medium-base.gguf] [--head latch.gguf --head-ckpt latch.pt]

Needs PyTorch, stable_audio_3 and Latent Forge's forge.holdpass on the path. Exits 1 above --max-rel.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

IO, HOP, SR = 256, 4096, 44100


def rel(a, b):
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


class Server:
    def __init__(self, a, work, dump):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.url = f"http://127.0.0.1:{s.getsockname()[1]}"
        extra = ["--dit", a.dit] if a.dit else []
        self.log = open(work / "server.log", "w")
        self.proc = subprocess.Popen([a.server, "--port", self.url.rsplit(":", 1)[1], "--models-dir", a.models_dir, "--model",
                                      "medium", "--encoding", a.encoding, "--work-dir", str(work), *extra],
                                     stdout=self.log, stderr=subprocess.STDOUT, env={**os.environ, "SA3_PARITY_DUMP": str(dump)})
        for _ in range(200):
            try:
                self.call("/health")
                return
            except OSError:
                time.sleep(0.05)
        raise SystemExit("the server did not start: " + (work / "server.log").read_text()[-500:])

    def call(self, path, body=None):
        req = urllib.request.Request(self.url + path, None if body is None else json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())

    def job(self, body):
        sid = self.call("/generate", body)["session_id"]
        while True:
            poll = self.call(f"/poll_status/{sid}")
            if poll["status"] == "completed":
                return
            if poll["status"] == "failed":
                raise SystemExit(poll["error"])
            time.sleep(0.1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--dit", default="")
    ap.add_argument("--encoding", default="f32")
    ap.add_argument("--head", default="", help="a head GGUF: also replay a steered hold")
    ap.add_argument("--head-ckpt", default="", help="the same head as a PyTorch checkpoint")
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--max-rel", type=float, default=2e-3)
    a = ap.parse_args()

    from forge.holdpass import make_hold_callback, make_hold_renoise_hook  # noqa: F401
    from stable_audio_3.inference import sampling
    from stable_audio_3.inference.latch_guided import sample_flow_euler_multi_latch_guided

    tmp = Path(tempfile.mkdtemp(prefix="sa3-latent-replay-"))
    dump = tmp / "dump"
    dump.mkdir()
    f32 = lambda name: np.fromfile(dump / name, np.float32)
    bct = lambda flat: torch.from_numpy(flat.reshape(-1, IO).T.copy())[None]
    srv = Server(a, tmp, dump)
    base = {"prompt": "drums and bass", "duration": 3, "conditioning_seconds_total": 3.0, "steps": a.steps, "seed": 5,
            "cfg_scale": 1.0, "latent_out": "o.npy", "decode": False}
    worst = 0.0
    try:
        srv.job({**base, "latent_out": "src.npy"})
        z = np.load(tmp / "src.npy")
        T = z.shape[1]
        ref = torch.from_numpy(z)[None]
        depth = np.where(np.arange(T) % 20 < 8, 0.0, np.linspace(0.1, 0.8, T)).astype(np.float32)

        def check(name, got, want):
            nonlocal worst
            e = rel(got, want)
            worst = max(worst, e)
            print(f"{name:44s} {e:.2e}")

        def replay(label, extra, guides=None, fn=sampling.sample_discrete_euler, **hp):
            steps_v = []
            srv.job({**base, "latent_in": "src.npy", "init_noise_level": 0.8, "hold_depth": depth.tolist(), **extra})
            sig = torch.from_numpy(f32("sigmas.f32"))
            eps = bct(f32("hold_noise.f32"))

            def model(x, t, **_):
                steps_v.append(x.detach().clone())
                return bct(f32(f"step{len(steps_v) - 1}_v.f32"))
            x0 = bct(f32("noise0.f32"))
            if guides:
                out = sample_flow_euler_multi_latch_guided(model, x0, sig, guides, disable_tqdm=True,
                                                           callback=make_hold_callback(ref, eps, depth), **hp)
            else:
                out = fn(model, x0, sig, disable_tqdm=True, callback=make_hold_callback(ref, eps, depth))
            for i in (1, len(steps_v) - 1):
                check(f"{label}: x at step {i}", f32(f"step{i}_x.f32").reshape(-1, IO).T, steps_v[i][0].numpy())
            check(f"{label}: result", np.load(tmp / "o.npy"), out[0].numpy())

        replay("hold, Euler", {"sampler": "euler"})
        replay("hold, DPM++", {"sampler": "dpmpp"}, fn=sampling.sample_flow_dpmpp)
        curve = np.linspace(0.8, 0.0, a.steps + 1) ** 1.3 * 0.8 ** -0.3
        replay("hold, Euler, own schedule", {"sampler": "euler", "sigmas": curve.tolist()})
        check("own schedule: sigmas used", f32("sigmas.f32"), curve.astype(np.float32))

        # ping-pong draws new noise each step, so only the held frames are predictable: source + the fixed noise
        try:
            srv.job({**base, "latent_in": "src.npy", "init_noise_level": 0.8, "hold_depth": depth.tolist(), "sampler": "pingpong"})
        except SystemExit as e:                         # a base model refuses it
            if "ARC-distilled" not in str(e):
                raise
            print("hold, ping-pong: skipped, this DiT is not distilled")
        else:
            sig, eps = f32("sigmas.f32"), bct(f32("hold_noise.f32"))[0].numpy()
            for i in (1, a.steps - 1):
                held = depth < sig[i]
                check(f"hold, ping-pong: held frames at step {i}", f32(f"step{i}_x.f32").reshape(-1, IO).T[:, held],
                      ((1 - sig[i]) * z + sig[i] * eps)[:, held])

        if a.head:
            from stable_audio_3.models.latch import load_latch_from_checkpoint
            head = load_latch_from_checkpoint(a.head_ckpt, device="cpu")
            m = head.metadata
            srv_guides = [{"path": a.head, "values": [-8.0], "raw_units": True, "end_pct": 0.6}]
            target = torch.full((1, 1, T), (-8.0 - m["std_mean"]) / m["std_std"])
            replay("hold, steered Euler", {"sampler": "euler", "latch": srv_guides, "latch_rho": 512, "latch_mu": 512,
                                           "latch_gamma": 0.0},
                   guides=[{"head": head, "target": target, "weight": 1.0, "start_pct": 0.0, "end_pct": 0.6,
                            "loss_type": m["loss_type"]}], rho=512.0, mu=512.0, gamma=0.0, n_iter=4)

        # inpaint: the mask and masked latent the DiT is conditioned on, as model.py builds them from seconds
        windows = [(0.5, 1.2), (2.0, 2.6)]
        n = T * HOP
        mask = torch.ones(1, n)
        for s, e in windows:
            mask[:, int(s * SR):int(e * SR)] = 0
        mask[:, int(3.0 * SR):] = 0                     # past the conditioned length
        keep = torch.nn.functional.interpolate(mask[:, None], size=T, mode="nearest")[0, 0].numpy()
        edges = np.flatnonzero(np.diff(np.concatenate([[0], keep == 0, [0]]).astype(int)))
        srv.job({**base, "latent_in": "src.npy", "regenerate": edges.reshape(-1, 2).tolist()})
        local = f32("local.f32").reshape(T, IO + 1)
        check("inpaint: mask", local[:, 0], keep)
        check("inpaint: masked latent", local[:, 1:].T, z * keep)
    finally:
        srv.proc.terminate()
        srv.proc.wait()
    print(f"worst {worst:.2e} ({'ok' if worst <= a.max_rel else 'TOO FAR'}, limit {a.max_rel:g})")
    return 0 if worst <= a.max_rel else 1


if __name__ == "__main__":
    sys.exit(main())

"""Validate unified /generate splice controls without model downloads."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def request(port, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def main():
    executable = str(Path(sys.argv[1]).resolve())
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix="sa3-http-contract-") as directory:
        adapter = Path(directory) / "adapter.gguf"
        adapter.touch()
        (Path(directory) / "prompts").mkdir()
        (Path(directory) / "prompts" / "mine.json").write_text('{"dice": {"drums": ["a", "b"], "keys": ["c"]}}')
        env = os.environ.copy()
        # Model lookup must not inherit a developer's real model paths or .env.
        env["SA3_DEVICE"] = "cpu"
        env["SA3_CONTINUE_MASK_OVERLAP"] = "0.2"
        env["SA3_CONTINUE_SPLICE_XFADE"] = "0.03"
        process = subprocess.Popen(
            [executable, "--models-dir", str(Path(directory) / "missing-models"),
             "--port", str(port), "--work-dir", directory], cwd=directory, env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            for _ in range(100):
                if process.poll() is not None:
                    raise AssertionError("server exited before startup")
                try:
                    status, health = request(port, "/health")
                    assert status == 200
                    break
                except (OSError, TimeoutError):
                    time.sleep(0.1)
            else:
                raise AssertionError("server did not start")

            offline = json.loads(subprocess.check_output(
                [executable, "--control-info"], cwd=directory, env=env,
                text=True, timeout=10))
            assert health["capabilities"] == offline["capabilities"]
            assert health["capabilities"]["model_lifecycle"] is True
            assert health["capabilities"]["lora_layer_filter"] is True
            assert health["capabilities"]["lora_interval"] is True
            assert health["capabilities"]["cond_files"] is True
            assert health["capabilities"]["cond_sample"] is True
            assert health["capabilities"]["strength_curve"] is True
            assert health["loaded"] is False and health["loading"] is False and health["error"] is None
            status, ready = request(port, "/ready")
            assert status == 503 and ready["ready"] is False and ready["error"] is None
            for path in ("/load", "/reload"):
                status, failure = request(port, path, {})
                assert status == 503 and failure["success"] is False and failure["error"], (path, status, failure)
                status, health = request(port, "/health")
                assert status == 200 and health["error"] == failure["error"] and health["loading"] is False
                assert health["active_generations"] == 0 and health["lifecycle_busy"] is False
                status, ready = request(port, "/ready")
                assert status == 503 and ready["error"] == failure["error"]
                status, unloaded = request(port, "/unload", {})
                assert status == 200 and unloaded["success"] is True and unloaded["loaded"] is False
                _, health = request(port, "/health")
                assert health["error"] is None

            for path in ("/generate", "/generate/loop"):
                for payload, message in [
                    ([], "JSON object required"),
                    ({"mask_overlap": -0.1}, "mask_overlap"),
                    ({"mask_overlap": "nan"}, "finite number"),
                    ({"splice_xfade": -0.1}, "xfade"),
                    ({"splice_xfade": "inf"}, "finite number"),
                    ({"splice_source": "false"}, "must be a boolean"),
                    ({"splice_gain_match": 1}, "must be a boolean"),
                    ({"fixed_prefix": "true"}, "must be a boolean"),
                    ({"fixed_prefix": True}, "requires init_path"),
                    ({"conditioning_seconds_total": -1}, "duration limit"),
                    ({"inpaint_padding_sec": 61}, "[0, 60]"),
                    ({"inpaint_padding_sec": "nan"}, "finite number"),
                    ({"seed": 1.5}, "integer"),
                    ({"sampler": "eular"}, "sampler must be"),
                    ({"sampler": "dpmpp-3m-sde"}, "sampler must be"),
                    ({"sampler": 1}, "sampler must be"),
                    # work files: the same rules on both routes
                    ({"latent_out": "../x.npy"}, "file names"),
                    ({"latent_in": "missing.npy"}, "no such file"),
                    ({"latent_in": "adapter.gguf", "latent_out": "ADAPTER.gguf"}, "overwrite"),
                    ({"decode": False}, "needs latent_out"),
                    ({"decode": False, "latent_out": "z.npy", "audio_out": "a.npy"}, "no audio_out"),
                    ({"regenerate": [[0, 4]]}, "need latent_in"),
                    ({"latent_in": "adapter.gguf", "regenerate": [[0, 4]], "hold_depth": [0.5]}, "cannot be combined"),
                    ({"cond_out": "../x.npy"}, "file names"),
                    ({"cond_out": "a.npy", "audio_out": "A.npy"}, "audio_out and cond_out must be different"),
                    ({"cond_in": "missing.npy"}, "no such file"),
                    ({"cond_in": "adapter.gguf", "cond_out": "ADAPTER.gguf"}, "overwrite cond_in"),
                    ({"cond_in": "adapter.gguf", "prompt": "drums"}, "prompt and cond_in"),
                    ({"lora_lanes": [{"envelope": [[0, 1]], "cond_in": "missing.npy"}]}, "no such file"),
                    ({"lora_lanes": [{"envelope": [[0, 1]], "cond_in": "adapter.gguf"}],
                      "latent_out": "adapter.gguf"}, "overwrite cond_in"),
                    ({"lora_lanes": [{"envelope": [[0, 1]]}, {"envelope": [[0, 1]], "prompt": "x", "cond_in": "adapter.gguf"}]},
                     "prompt and cond_in"),
                    # automation lanes: rejected before queueing, never a silent take
                    ({"lora_lanes": [{"envelope": [[0, 1e100]]}]}, "finite number"),
                    ({"lora_lanes": [{"envelope": [[1e100, 1]]}]}, "finite number"),
                    ({"lora_lanes": [{"envelope": [[0, "nan"]]}]}, "finite number"),
                    ({"lora_lanes": [{"envelope": [[0, -0.5]]}]}, "[0, 100]"),
                    ({"lora_lanes": [{"envelope": [[0, 500]]}]}, "[0, 100]"),
                    ({"lora_lanes": [{"envelope": [[0]]}]}, "[seconds, amount]"),
                    ({"strength_curve": 0.5}, "must be an array"),
                    ({"strength_curve": []}, "must be an array"),
                    ({"strength_curve": [[0]]}, "strength_curve: each point"),
                    ({"strength_curve": [[0, 1]]}, "needs a source"),
                    ({"strength_curve": [[0, 1.5]], "latent_in": "adapter.gguf"}, "from 0 to 1"),
                    ({"strength_curve": [[9999, 1]], "latent_in": "adapter.gguf"}, "within"),
                    ({"strength_curve": [[0, 1]], "latent_in": "adapter.gguf", "regenerate": [[0, 4]]}, "takes the place of"),
                    ({"strength_curve": [[0, 1]], "latent_in": "adapter.gguf", "inpaint_start": 1}, "takes the place of"),
                    ({"cond_sample": "cross"}, "must be an object"),
                    ({"cond_sample": {}}, "pool is empty"),
                    ({"cond_sample": {"prompts": ["a", 3]}}, "array of strings"),
                    ({"cond_sample": {"prompts": ["a", " "]}}, "empty prompt"),
                    ({"cond_sample": {"pool": "nobody"}}, "no prompt pool named nobody"),
                    ({"cond_sample": {"pool": "../prompts/mine"}}, "no prompt pool"),
                    ({"cond_sample": {"pool": "mine", "bucket": "vocals"}}, "pool is empty"),
                    ({"cond_sample": {"pool": "mine", "sampler": "pca"}}, "cross or bag"),
                    ({"cond_sample": {"pool": "mine", "sources": 4}}, "sources"),
                    ({"cond_sample": {"pool": "mine", "tokens": 257}}, "1 to 256"),
                    ({"cond_sample": {"pool": "mine", "tokens": 1, "sources": 2}}, "at least sources"),
                    ({"cond_sample": {"pool": "mine", "tokens": 0}}, "tokens"),
                    ({"cond_sample": {"pool": "mine", "temperature": 2}}, "bag sampler"),
                    ({"cond_sample": {"pool": "mine", "seed": "x"}}, "seed"),
                    ({"cond_sample": {"pool": "mine"}, "prompt": "drums"}, "takes the place of prompt"),
                    ({"cond_sample": {"pool": "mine"}, "cond_in": "adapter.gguf"}, "takes the place of prompt"),
                    ({"lora_lanes": [{"envelope": []}]}, "needs an envelope"),
                    ({"lora_lanes": [{"envelope": [[0, 1]]}] * 9}, "at most 8 lanes"),
                    ({"lora_lanes": [{"envelope": [[t, 1] for t in range(257)]}]}, "at most 256"),
                    ({"lora_envelope": [[0, 1e100]]}, "finite number"),
                    ({"loras": [{"name": "x", "strength": 1e100}]}, "finite number"),
                    ({"loras": [{"name": "x", "layer_filter": None}]}, "layer_filter must be text"),
                    ({"loras": [{"name": "x", "layer_filter": "[0-4096]"}]}, "4096 patterns"),
                    ({"loras": [{"name": "x", "interval": None}]}, "array of two numbers"),
                    ({"loras": [{"name": "x", "interval": ["0", 1]}]}, "array of two numbers"),
                    ({"loras": [{"name": "x", "interval": [0.7, 0.3]}]}, "0 <= min <= max <= 1"),
                    ({"loras": [{"name": "x", "interval": [-0.1, 1]}]}, "0 <= min <= max <= 1"),
                    ({"loras": [{"name": "x", "interval": [0, 1.1]}]}, "0 <= min <= max <= 1"),
                    ({"loras": [{"path": str(adapter), "interval": [0.5, 1]}],
                      "lora_envelope": [[0, 1]]}, "without LoRA automation"),
                    ({"lora_lanes": [{"loras": [{"path": str(adapter), "interval": [0, 0.5]}],
                                      "envelope": [[0, 1]]}]}, "without LoRA automation"),
                    ({"lora_lanes": [{"loras": [{"name": "x", "layer_filter": []}],
                                      "envelope": [[0, 1]]}]}, "layer_filter must be text"),
                    ({"lora_lanes": [{"loras": [{"name": "x", "layer_filter": "[0-100][0-100]"}],
                                      "envelope": [[0, 1]]}]}, "4096 patterns"),
                    ({"lane_isolation": "inf"}, "finite number"),
                    ({"lane_isolation": -1}, "lane_isolation"),
                    ({"lane_average_until": "nan"}, "finite number"),
                    ({"lora_envelope_mode": "bogus"}, "'velocity' or 'layer'"),
                ]:
                    status, body = request(port, path, payload)
                    assert status == 400 and message in body["error"], (path, status, body)

            for path, payload in (("/decode", {"latent": "adapter.gguf", "audio_out": "Adapter.gguf"}),
                                  ("/encode", {"audio": "adapter.gguf", "latent_out": "adapter.GGUF"})):
                status, body = request(port, path, payload)
                assert status == 400 and "overwrite" in body["error"], (path, status, body)

            for payload, message in (({}, "prompt"), ({"prompt": "x"}, "cond_out is required"),
                                     ({"prompt": "x", "cond_out": "../c.npy"}, "file names"), ([], "prompt"),
                                     ({"prompt": "x", "cond_sample": {"pool": "mine"}}, "not both"),
                                     ({"cond_sample": {"pool": "mine"}}, "cond_out is required")):
                status, body = request(port, "/encode_prompt", payload)
                assert status == 400 and message in body["error"], (payload, status, body)

            for overrides in ({"seed": 4294967295}, {"splice_source": False, "splice_gain_match": False,
                                    "mask_overlap": 0, "splice_xfade": 0.05}):
                status, body = request(port, "/generate", {"prompt": "test", "duration": 1,
                                                            "steps": 1, **overrides})
                assert status == 200 and body["success"], (status, body)
                if "seed" in overrides:
                    assert body["seed"] == overrides["seed"], body
                for _ in range(100):
                    status, poll = request(port, "/poll_status/" + body["session_id"])
                    if poll["status"] == "failed":
                        assert "error" in poll
                        break
                    time.sleep(0.05)
                else:
                    raise AssertionError("missing-model job did not fail promptly")
            _, health = request(port, "/health")
            assert health["loaded"] is False and health["error"]
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


if __name__ == "__main__":
    main()

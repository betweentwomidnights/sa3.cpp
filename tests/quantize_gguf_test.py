"""tools/quantize_gguf.py must leave in F32 every tensor the engine reads only as F32.

    python tests/quantize_gguf_test.py        (needs gguf)
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from gguf import GGUFReader, GGUFWriter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import quantize_gguf  # noqa: E402


def quantized_types(tensors):
    with tempfile.TemporaryDirectory() as scratch:
        source, target = Path(scratch) / "in.gguf", Path(scratch) / "out.gguf"
        w = GGUFWriter(str(source), arch="sa3-lora")
        for name, shape in tensors.items():
            w.add_tensor(name, np.ones(shape, np.float32))
        w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
        with mock.patch.object(sys, "argv", ["quantize_gguf.py", "--in", str(source), "--out", str(target)]):
            quantize_gguf.main()
        reader = GGUFReader(str(target))
        types = {t.name: t.tensor_type.name for t in reader.tensors}
        del reader                       # Windows cannot delete a mapped file
        return types


class QuantizeGgufTest(unittest.TestCase):
    def test_adapter_seconds_tensors_stay_f32(self):
        types = quantized_types({
            "dit.0.self.qkv.lora_A": (4, 8), "dit.0.self.qkv.U": (8, 4),
            "te.secs.lora_A": (4, 8), "te.secs.lora_B": (8, 4), "te.secs.magnitude": (8,),
            "te.secs.U": (8, 4), "te.secs.V": (8, 4), "te.secs.M_xs": (4, 4),
        })
        self.assertEqual({n for n, t in types.items() if t == "F16"},
                         {"dit.0.self.qkv.lora_A", "dit.0.self.qkv.U"})

    def test_conditioner_weight_still_shrinks(self):
        types = quantized_types({"te.secs.weight": (8, 4), "te.secs.bias": (8,), "dit.memory_tokens": (4, 8)})
        self.assertEqual(types, {"te.secs.weight": "F16", "te.secs.bias": "F32", "dit.memory_tokens": "F32"})


if __name__ == "__main__":
    unittest.main()

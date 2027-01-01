import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402

from ai369.config import ModelConfig, canonical_tensor_specs  # noqa: E402
from ai369.numpy_forward import NumpyModel  # noqa: E402
from ai369.quantize import QuantizedWeights, export_weights  # noqa: E402


def tiny_config():
    return ModelConfig(name="369AI-tiny", vocab_size=128, d_model=32,
                       n_layer=2, n_head=4, n_kv_head=2, ffn_dim=64,
                       max_seq_len=64)


def random_weights(cfg, seed=369):
    rng = np.random.default_rng(seed)
    weights = {}
    for name, shape in canonical_tensor_specs(cfg):
        if name.endswith("layernorm.weight"):
            weights[name] = (1.0 + 0.05 * rng.standard_normal(shape)).astype(np.float32)
        else:
            weights[name] = (0.08 * rng.standard_normal(shape)).astype(np.float32)
    return weights


class TestConfig(unittest.TestCase):
    def test_canonical_param_count(self):
        cfg = ModelConfig.from_json(
            Path(__file__).resolve().parent.parent / "configs" / "369ai-10m.json")
        self.assertEqual(cfg.estimate_params(), 9_771_264)
        specs_total = sum(int(np.prod(shape)) for _, shape in canonical_tensor_specs(cfg))
        self.assertEqual(specs_total, cfg.estimate_params())

    def test_estimated_sizes(self):
        cfg = ModelConfig()
        self.assertLess(cfg.estimated_bytes(4), 6_000_000)
        self.assertLess(cfg.estimated_bytes(8), 11_000_000)


class TestNumpyForward(unittest.TestCase):
    def test_logits_shape_and_cache_consistency(self):
        cfg = tiny_config()
        model = NumpyModel(random_weights(cfg), cfg)
        ids = [3, 10, 42, 7, 90]
        full = model.logits(ids)
        self.assertEqual(full.shape, (len(ids), cfg.vocab_size))
        cache = model.new_cache()
        last = None
        for t in ids:
            last = model.step(t, cache)
        self.assertLess(float(np.max(np.abs(last - full[-1]))), 1e-5)

    def test_greedy_is_deterministic(self):
        cfg = tiny_config()
        model = NumpyModel(random_weights(cfg), cfg)
        a = model.generate_greedy([1, 2, 3], 5)
        b = model.generate_greedy([1, 2, 3], 5)
        self.assertEqual(a, b)
        self.assertEqual(len(a), 8)


class TestExport(unittest.TestCase):
    def test_fp32_export_is_lossless(self):
        cfg = tiny_config()
        weights = random_weights(cfg)
        with tempfile.TemporaryDirectory() as d:
            export_weights(weights, cfg, d, bits=32)
            loaded = QuantizedWeights.load(Path(d) / "weights.json").as_dict()
            for name in weights:
                self.assertTrue(
                    np.allclose(loaded[name], weights[name], atol=0),
                    f"{name} not lossless")

    def test_int8_and_int4_roundtrip_error_bounded(self):
        cfg = tiny_config()
        weights = random_weights(cfg)
        with tempfile.TemporaryDirectory() as d:
            for bits, tol in ((8, 0.02), (4, 0.08)):
                sub = Path(d) / f"b{bits}"
                manifest = export_weights(weights, cfg, sub, bits=bits)
                self.assertEqual(manifest["total_params"], cfg.estimate_params())
                loaded = QuantizedWeights.load(sub / "weights.json").as_dict()
                self.assertLess(float(np.max(np.abs(loaded["token_embedding.weight"]
                                                    - weights["token_embedding.weight"]))), tol)
                model = NumpyModel(loaded, cfg)
                logits = model.logits([1, 2, 3, 4])
                self.assertEqual(logits.shape, (4, cfg.vocab_size))

    def test_int4_file_is_about_half_int8(self):
        cfg = tiny_config()
        weights = random_weights(cfg)
        with tempfile.TemporaryDirectory() as d:
            m8 = export_weights(weights, cfg, Path(d) / "i8", bits=8)
            m4 = export_weights(weights, cfg, Path(d) / "i4", bits=4)
            self.assertLess(m4["file_size_bytes"], m8["file_size_bytes"] * 0.7)


class TestTorchModel(unittest.TestCase):
    def test_param_count_and_parity(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed (pip install torch to run training)")
        from ai369.model import Model369AI

        cfg = ModelConfig.from_json(
            Path(__file__).resolve().parent.parent / "configs" / "369ai-10m.json")
        torch_model = Model369AI(cfg)
        self.assertEqual(torch_model.count_parameters(), cfg.estimate_params())

        tiny = tiny_config()
        torch.manual_seed(0)
        tm = Model369AI(tiny).eval()
        state = tm.state_dict()
        weights = {n: state[n].detach().numpy().copy()
                   for n, _ in canonical_tensor_specs(tiny)}
        nm = NumpyModel(weights, tiny)
        ids = torch.tensor([[3, 10, 42, 7, 90, 1, 2, 50]])
        with torch.no_grad():
            logits, _, _ = tm(ids)
        np_logits = nm.logits(ids[0].tolist())
        self.assertLess(float(np.max(np.abs(logits[0].numpy() - np_logits))), 1e-5)

        # KV-cache path agrees with the full forward
        with torch.no_grad():
            _, _, cache = tm(ids[:, :3], use_cache=True)
            stepped, _, _ = tm(ids[:, 3:4], kv_cache=cache, use_cache=True)
        self.assertLess(float((stepped[0, -1] - logits[0, 3]).abs().max()), 1e-5)

        out = tm.generate(ids, 4, temperature=0)
        self.assertEqual(tuple(out.shape), (1, 12))


if __name__ == "__main__":
    unittest.main()

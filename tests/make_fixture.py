#!/usr/bin/env python3
"""Build a tiny deterministic fixture for the JS parity test.

Usage:
  python tests/make_fixture.py --out /tmp/369ai-fixture
  node tests/js_parity.mjs /tmp/369ai-fixture

Creates a 2-layer mini-369AI with random (seeded) weights, exports it
in fp32 + int8 web format, and records reference logits from the
NumPy implementation plus tokenizer encodings for sample texts.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402

from ai369.config import ModelConfig, canonical_tensor_specs  # noqa: E402
from ai369.numpy_forward import NumpyModel  # noqa: E402
from ai369.quantize import export_weights  # noqa: E402
from ai369.tokenizer import ByteTokenizer, train_bpe  # noqa: E402

TEXTS = [
    "Hello world, this is 369AI!",
    "What is 137 * 29?<|endoftext|><|assistant|>\n<tool_call>{}</tool_call>",
    "नमस्ते दुनिया! 12345",
    "<|system|>\nYou are 369AI.<|endoftext|>\n<|user|>\nHi there<|endoftext|>\n<|assistant|>\n",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/369ai-fixture")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    corpus = (Path(__file__).resolve().parent.parent / "data" / "sample_corpus.txt"
              ).read_text(encoding="utf-8")
    tok = train_bpe([corpus] + TEXTS * 30, vocab_size=384, min_pair_count=2)
    tok.save(out / "tokenizer.json")

    cfg = ModelConfig(name="369AI-tiny-test", vocab_size=tok.vocab_size,
                      d_model=32, n_layer=2, n_head=4, n_kv_head=2,
                      ffn_dim=64, max_seq_len=64)
    rng = np.random.default_rng(369)
    weights = {}
    for name, shape in canonical_tensor_specs(cfg):
        if name.endswith("layernorm.weight"):
            weights[name] = (1.0 + 0.05 * rng.standard_normal(shape)).astype(np.float32)
        else:
            weights[name] = (0.08 * rng.standard_normal(shape)).astype(np.float32)

    for bits, sub in ((32, "fp32"), (8, "int8")):
        export_weights(weights, cfg, out / sub, bits=bits,
                       tokenizer_name="../tokenizer.json",
                       metadata={"trained": False, "fixture": True})

    model = NumpyModel(weights, cfg)
    payload = {"texts": TEXTS, "encodings": {}, "logits": {}}
    for i, text in enumerate(TEXTS):
        ids = tok.encode(text)
        payload["encodings"][str(i)] = ids
        if i == 0:
            payload["logits"]["seq0"] = model.logits(ids).tolist()
            payload["logits"]["seq0_ids"] = ids
    (out / "expected.json").write_text(json.dumps(payload), encoding="utf-8")
    print(f"fixture -> {out} (vocab={tok.vocab_size}, params={cfg.estimate_params():,})")


if __name__ == "__main__":
    main()

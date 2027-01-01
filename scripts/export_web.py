#!/usr/bin/env python3
"""Export a trained checkpoint to the quantized web format.

Writes ``weights.bin`` + ``weights.json`` (and can copy the tokenizer,
unless ``--tokenizer`` is None semantics are wanted: pass
``--no-tokenizer-copy``).  The browser engine in ``web/369ai.js``
consumes exactly this format.

Examples:
  # 4-bit: ~5 MB download for the canonical model (recommended)
  python scripts/export_web.py --checkpoint checkpoints/sft/last.pt \
      --out web/demo-model --bits 4

  # 8-bit: ~10 MB, higher fidelity
  python scripts/export_web.py --checkpoint checkpoints/sft/last.pt \
      --out web/demo-model --bits 8

  # demo random-init bundle (untrained, for checking the web path)
  python scripts/export_web.py --random-demo --out web/demo-model --bits 4
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ai369.config import ModelConfig, canonical_tensor_specs  # noqa: E402
from ai369.quantize import export_weights  # noqa: E402
from ai369.tokenizer import ByteTokenizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--random-demo", action="store_true",
                    help="export a randomly initialised model (NOT trained)")
    ap.add_argument("--config", default="configs/369ai-10m.json",
                    help="used with --random-demo; vocab is overridden by the tokenizer")
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--out", default="web/demo-model")
    ap.add_argument("--bits", type=int, default=4, choices=[4, 8, 32])
    ap.add_argument("--trained", action="store_true",
                    help="assert this checkpoint is actually trained (sets manifest flag)")
    args = ap.parse_args()

    tok = ByteTokenizer.load(args.tokenizer)
    metadata = {"trained": bool(args.trained and not args.random_demo)}

    if args.random_demo:
        from ai369.model import Model369AI
        cfg = ModelConfig.from_json(args.config)
        cfg.vocab_size = tok.vocab_size
        cfg.name = "369AI-10M-demo-random"
        torch.manual_seed(369)
        model = Model369AI(cfg)
        state = model.state_dict()
        weights = {name: state[name].detach().cpu().numpy()
                   for name, _ in canonical_tensor_specs(cfg)}
        metadata.update({"trained": False,
                         "notes": "Randomly initialised demo weights (seed 369). "
                                  "Output will be gibberish until you pretrain + SFT. "
                                  "Replace with scripts/export_web.py --trained "
                                  "after training."})
        ckpt_step = None
    else:
        if not args.checkpoint:
            ap.error("--checkpoint is required unless --random-demo is given")
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg = ModelConfig.from_dict(ckpt["config"])
        if tok.vocab_size != cfg.vocab_size:
            raise SystemExit(f"tokenizer vocab {tok.vocab_size} != checkpoint vocab "
                             f"{cfg.vocab_size}")
        state = ckpt["model"]
        weights = {}
        for name, _ in canonical_tensor_specs(cfg):
            if name not in state:
                raise SystemExit(f"checkpoint missing tensor {name}")
            weights[name] = state[name].detach().cpu().numpy()
        def _jsonable(v):
            # NaN/Infinity are not valid JSON (browsers reject them)
            return v if isinstance(v, (int, float)) and v == v and abs(v) != float("inf") else (
                None if isinstance(v, float) else v)
        metadata.update({"trained": bool(args.trained),
                         "checkpoint_step": ckpt.get("step"),
                         "checkpoint_val_loss": _jsonable(ckpt.get("val_loss")),
                         "training": {
                             "stage": (ckpt.get("extra") or {}).get("stage", "pretrain"),
                             "tokens_seen": (ckpt.get("extra") or {}).get("tokens_seen"),
                             "examples": (ckpt.get("extra") or {}).get("examples"),
                         }})
        ckpt_step = ckpt.get("step")

    out = Path(args.out)
    tok_rel = "../tokenizer/tokenizer.json" if out.parent.name == "web" else "tokenizer.json"
    manifest = export_weights(weights, cfg, out, bits=args.bits,
                              tokenizer_name=tok_rel, metadata=metadata)
    print(f"exported {cfg.name} ({manifest['total_params']:,} params, "
          f"{args.bits}-bit) step={ckpt_step} trained={manifest['trained']}")
    print(f"  {out/'weights.bin'}  {manifest['file_size_bytes']/1e6:.2f} MB")
    print(f"  {out/'weights.json'}")
    print("serve the repo root and open /web/:")
    print("  python3 -m http.server 8000 --bind 0.0.0.0   # then http://localhost:8000/web/")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Dequantize an exported web bundle (int4/int8) back to a PyTorch checkpoint.

Used to bootstrap local (CPU) training from the currently deployed model
when the Phase-1 GPU checkpoint is not reachable (e.g. too large to pull
out of Drive). Produces {"config": {...}, "model": state_dict} — the same
format train.py --init / train_sft.py --init expect.

Example:
  python scripts/dequantize_web_bundle.py --bundle web/demo-model \
      --out checkpoints/local-init/init.pt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch  # noqa: E402

from ai369.config import ModelConfig  # noqa: E402
from ai369.model import Model369AI  # noqa: E402
from ai369.quantize import QuantizedWeights  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="web/demo-model",
                    help="dir containing weights.json + weights.bin")
    ap.add_argument("--out", default="checkpoints/local-init/init.pt")
    args = ap.parse_args()

    qw = QuantizedWeights.load(Path(args.bundle) / "weights.json",
                               Path(args.bundle) / "weights.bin")
    cfg = qw.config
    print("bundle config:", cfg.to_dict() if hasattr(cfg, "to_dict") else qw.manifest["config"])
    sd_np = qw.as_dict()

    model = Model369AI(cfg)
    msd = model.state_dict()
    missing = [k for k in msd if k not in sd_np]
    extra = [k for k in sd_np if k not in msd]
    for k in extra:
        print(f"warning: bundle tensor {k!r} not in model, dropped")
    for k in missing:
        # Tied embedding head: lm_head weight is the embedding weight.
        if cfg.tie_embeddings and ("lm_head" in k or k.endswith("head.weight")):
            donor = next((m for m in msd
                          if "embed" in m and tuple(msd[m].shape) == tuple(msd[k].shape)), None)
            if donor is not None and donor in sd_np:
                print(f"filling tied {k!r} from {donor!r}")
                sd_np[k] = sd_np[donor]
                continue
        raise SystemExit(f"bundle is missing tensor {k!r} and no donor found")
    sd = {}
    for k, v in msd.items():
        arr = sd_np[k]
        assert tuple(arr.shape) == tuple(v.shape), (k, arr.shape, tuple(v.shape))
        sd[k] = torch.tensor(arr, dtype=torch.float32)
    model.load_state_dict(sd, strict=True)
    print(f"strict load OK ({len(sd)} tensors)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": qw.manifest["config"], "model": sd}, out)
    print(f"wrote {out} ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()

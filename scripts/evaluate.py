#!/usr/bin/env python3
"""Evaluate a checkpoint: validation loss/perplexity on a .bin file."""
import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ai369.config import ModelConfig  # noqa: E402
from ai369.model import Model369AI  # noqa: E402


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", default="data/bin/val.bin")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--batches", type=int, default=30)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "mps"])
    args = ap.parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "mps" if args.device == "auto" and torch.backends.mps.is_available()
        else args.device if args.device != "auto" else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = Model369AI(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    data = np.memmap(args.data, dtype=np.uint16, mode="r")
    seq = min(args.seq_len, cfg.max_seq_len)
    if data.size <= seq + 1:
        raise SystemExit(f"{args.data} has only {data.size} tokens; need more than "
                         f"seq_len+1={seq + 1}. Use --seq-len {max(8, data.size // 4)} "
                         f"or a larger dataset.")
    rng = np.random.default_rng(7)
    losses = []
    for _ in range(args.batches):
        ix = rng.integers(0, data.size - seq - 1, size=args.batch_size)
        x = torch.from_numpy(np.stack([data[i:i + seq] for i in ix])).long().to(device)
        y = torch.from_numpy(np.stack([data[i + 1:i + seq + 1] for i in ix])).long().to(device)
        _, loss, _ = model(x, y)
        losses.append(loss.item())
    mean = float(np.mean(losses))
    print(f"checkpoint step={ckpt.get('step')} params={model.count_parameters():,}")
    print(f"data={args.data} seq_len={seq} batches={args.batches}")
    print(f"val_loss={mean:.4f} perplexity={math.exp(min(mean, 20)):.2f}")
    print("(random/uniform baseline would be ln(vocab) ~= "
          f"{math.log(cfg.vocab_size):.2f} nats)")


if __name__ == "__main__":
    main()

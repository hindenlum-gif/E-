#!/usr/bin/env python3
"""Supervised fine-tune 369AI for chat + tool-calling behaviour.

Trains on JSONL conversations (``data/agentic_examples.jsonl`` ships
with examples).  Loss is applied **only to assistant tokens**
(including the assistant's tool calls and its terminating EOS);
system/user/tool_result tokens are context only.

Example:
  python scripts/train_sft.py --init checkpoints/pretrain/best.pt \
      --data data/agentic_examples.jsonl --epochs 3 --lr 3e-4 \
      --out checkpoints/sft
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ai369.agent import default_tools  # noqa: E402
from ai369.config import ModelConfig  # noqa: E402
from ai369.data import encode_conversation  # noqa: E402
from ai369.model import Model369AI  # noqa: E402
from ai369.tokenizer import ByteTokenizer  # noqa: E402
from train import make_optimizer, save_checkpoint  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True, help="pretrained checkpoint (.pt)")
    ap.add_argument("--data", nargs="+", default=["data/agentic_examples.jsonl"])
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--out", default="checkpoints/sft")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup-steps", type=int, default=20)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "mps"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=0,
                    help="torch CPU threads (0 = leave default)")
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    tok = ByteTokenizer.load(args.tokenizer)

    examples = []
    for path in args.data:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                examples.append(json.loads(line))
    print(f"{len(examples)} conversations from {args.data}")
    tools = default_tools()
    encoded = [encode_conversation(ex, tok, tools=tools, max_len=args.max_len)
               for ex in examples]
    n_supervised = sum(sum(1 for t in labels if t != -100) for _, labels in encoded)
    print(f"supervised tokens (assistant only): {n_supervised:,}")

    ckpt = torch.load(args.init, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["config"])
    if tok.vocab_size != cfg.vocab_size:
        raise SystemExit(f"tokenizer vocab {tok.vocab_size} != checkpoint vocab {cfg.vocab_size}")
    model = Model369AI(cfg)
    model.load_state_dict(ckpt["model"])

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "mps" if args.device == "auto" and torch.backends.mps.is_available()
        else args.device if args.device != "auto" else "cpu")
    model.to(device).train()
    optimizer = make_optimizer(model, args.lr, args.weight_decay)

    steps_per_epoch = math.ceil(len(encoded) / args.batch_size)
    total_steps = max(1, steps_per_epoch * args.epochs)
    pad_id = tok.pad_token_id
    step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        order = list(range(len(encoded)))
        rng.shuffle(order)
        epoch_loss, nb = 0.0, 0
        for s in range(0, len(order), args.batch_size):
            # linear warmup then cosine decay across the whole run
            if step < args.warmup_steps:
                lr = args.lr * (step + 1) / args.warmup_steps
            else:
                p = min(1.0, (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps))
                lr = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))
            for g in optimizer.param_groups:
                g["lr"] = lr
            batch = [encoded[i] for i in order[s:s + args.batch_size]]
            maxlen = max(len(ids) for ids, _ in batch)
            input_ids = np.full((len(batch), maxlen), pad_id, dtype=np.int64)
            labels = np.full((len(batch), maxlen), -100, dtype=np.int64)
            for r, (ids, labs) in enumerate(batch):
                input_ids[r, :len(ids)] = ids
                labels[r, :len(labs)] = labs
            # model convention: targets shifted by one position
            x = torch.from_numpy(input_ids[:, :-1]).to(device)
            y = torch.from_numpy(labels[:, 1:]).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                _, loss, _ = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
            nb += 1
            step += 1
            if step % 20 == 0:
                print(f"epoch {epoch} step {step}/{total_steps} "
                      f"loss {epoch_loss/max(nb,1):.4f} lr {lr:.2e}", flush=True)
        print(f"[epoch {epoch}] mean loss {epoch_loss/max(nb,1):.4f} "
              f"({time.time()-t0:.0f}s elapsed)")

    out = Path(args.out)
    save_checkpoint(out / "last.pt", model, optimizer, cfg, step, float("nan"),
                    {"stage": "sft", "examples": len(examples)})
    print(f"saved {out/'last.pt'}")
    print("next: python scripts/export_web.py --checkpoint "
          f"{out/'last.pt'} --out web/demo-model --bits 4")


if __name__ == "__main__":
    main()

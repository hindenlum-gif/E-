#!/usr/bin/env python3
"""Pretrain 369AI-10M on tokenized .bin data (train.bin / val.bin).

Heavy-training recipe baked in:

* AdamW (betas 0.9/0.95, weight decay on matrices only), grad-clip 1.0
* LR warmup + cosine decay to 10% of peak
* bf16 autocast on CUDA (fp32 master weights), optional torch.compile
* periodic validation loss, checkpointing + --resume
* token-throughput logging so you can project a full run

Sizing guidance for a *serious* run (see docs/TRAINING.md):
  ~10M params -> Chinchilla-optimal is ~200M tokens, but small models
  benefit from training well past that (2-20x) if you will serve them
  a lot.  A single modern GPU does this comfortably; even a laptop
  GPU can smoke-train on the bundled sample corpus.

Example (smoke run, CPU):
  python scripts/prepare_data.py --input data/sample_corpus.txt \
      --tokenizer tokenizer/tokenizer.json --out data/bin
  python scripts/train.py --config configs/369ai-10m.json \
      --batch-size 8 --seq-len 256 --max-steps 200 --device cpu
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from ai369.config import ModelConfig  # noqa: E402
from ai369.model import Model369AI  # noqa: E402
from ai369.tokenizer import ByteTokenizer  # noqa: E402


def get_lr(step, warmup, max_steps, peak, min_ratio=0.1):
    if step < warmup:
        return peak * (step + 1) / warmup
    if max_steps <= 0:
        return peak
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return peak * (min_ratio + (1 - min_ratio) * cosine)


def make_optimizer(model, lr, weight_decay, betas=(0.9, 0.95)):
    decay, nodecay = [], []
    for _, p in model.named_parameters():
        if p.ndim >= 2:
            decay.append(p)
        else:
            nodecay.append(p)
    fused = torch.cuda.is_available()
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay},
         {"params": nodecay, "weight_decay": 0.0}],
        lr=lr, betas=betas, eps=1e-8, fused=fused)


@torch.no_grad()
def evaluate(model, data, batch_size, seq_len, device, dtype, n_batches=20, seed=1234):
    model.eval()
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(n_batches):
        ix = rng.integers(0, data.size - seq_len - 1, size=batch_size)
        x = torch.from_numpy(np.stack([data[i:i + seq_len] for i in ix])).long().to(device)
        y = torch.from_numpy(np.stack([data[i + 1:i + seq_len + 1] for i in ix])).long().to(device)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
            _, loss, _ = model(x, y)
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


def save_checkpoint(path, model, optimizer, config, step, val_loss, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "config": config.to_dict(),
        "step": step,
        "val_loss": val_loss,
        "format": "369ai-checkpoint-v1",
    }
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/369ai-10m.json")
    ap.add_argument("--data-dir", default="data/bin")
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--out", default="checkpoints/pretrain")
    ap.add_argument("--init", default=None,
                    help="checkpoint to initialise weights from (no optimizer state)")
    ap.add_argument("--resume", default=None, help="checkpoint to resume training from")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=None, help="default: config max_seq_len")
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "mps"])
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--compile", action="store_true", help="torch.compile the model")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=0, help="0 = only at end + best val")
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0,
                    help="torch CPU threads (0 = leave default)")
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    cfg = ModelConfig.from_json(args.config)
    seq_len = args.seq_len or cfg.max_seq_len
    if seq_len > cfg.max_seq_len:
        raise SystemExit(f"--seq-len {seq_len} > config max_seq_len {cfg.max_seq_len}")

    tok_path = Path(args.tokenizer)
    if tok_path.exists():
        tok = ByteTokenizer.load(tok_path)
        if tok.vocab_size != cfg.vocab_size:
            raise SystemExit(
                f"tokenizer vocab ({tok.vocab_size:,}) != config vocab_size "
                f"({cfg.vocab_size:,}). Fix configs/369ai-10m.json vocab_size "
                f"to {tok.vocab_size}, or train a tokenizer with "
                f"--vocab-size {cfg.vocab_size} on a bigger corpus.")
        print(f"tokenizer: {tok_path} (vocab {tok.vocab_size:,})")
    else:
        print(f"WARNING: tokenizer not found at {tok_path}; assuming config vocab matches.")

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "mps" if args.device == "auto" and torch.backends.mps.is_available()
        else args.device if args.device != "auto" else "cpu")
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": None}[args.dtype]
    if device.type == "cpu" and dtype == torch.float16:
        print("fp16 autocast on CPU is poorly supported; falling back to fp32")
        dtype = None
    print(f"device={device} dtype={args.dtype} config={args.config}")

    train_data = np.memmap(Path(args.data_dir) / "train.bin", dtype=np.uint16, mode="r")
    if train_data.size <= seq_len + 1:
        raise SystemExit(f"train.bin has only {train_data.size} tokens; "
                         f"need more than seq_len+1={seq_len + 1}. Use a bigger "
                         f"corpus or a smaller --seq-len.")
    val_path = Path(args.data_dir) / "val.bin"
    val_data = None
    if val_path.exists() and val_path.stat().st_size >= 2:
        candidate = np.memmap(val_path, dtype=np.uint16, mode="r")
        if candidate.size > seq_len + 1:
            val_data = candidate
        else:
            print(f"warning: val.bin too small ({candidate.size} tokens) for "
                  f"seq_len={seq_len}; skipping validation")
    print(f"train tokens: {train_data.size:,}")
    print(f"val tokens: {val_data.size:,}" if val_data is not None else "val tokens: (none)")

    model = Model369AI(cfg)
    n = model.count_parameters()
    print(f"parameters: {n:,} (config estimate {cfg.estimate_params():,})")
    assert n == cfg.estimate_params(), "param count mismatch between model and config!"

    start_step = 0
    optimizer = make_optimizer(model, args.lr, args.weight_decay)
    resume_path = args.resume or args.init
    if resume_path:
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"loaded weights from {resume_path} (step {ckpt.get('step')})")
        if args.resume and ckpt.get("optimizer") is not None:
            optimizer.load_state_dict(ckpt["optimizer"])
            start_step = int(ckpt.get("step", 0))
            print(f"resumed optimizer state at step {start_step}")

    model.to(device)
    model.train()
    raw_model = model
    if args.compile:
        model = torch.compile(model)
        print("torch.compile enabled (first steps will be slow)")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tokens_per_step = args.batch_size * seq_len * args.grad_accum
    print(f"tokens/step: {tokens_per_step:,} | total planned: "
          f"{tokens_per_step * max(args.max_steps - start_step, 0):,} "
          f"({train_data.size / max(tokens_per_step,1):,.0f} steps/epoch)")

    best_val = float("inf")
    running = []
    t0 = time.time()
    tokens_seen = 0
    for step in range(start_step, args.max_steps):
        lr = get_lr(step, args.warmup_steps, args.max_steps, args.lr, args.min_lr_ratio)
        for g in optimizer.param_groups:
            g["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            ix = rng.integers(0, train_data.size - seq_len - 1, size=args.batch_size)
            x = torch.from_numpy(np.stack([train_data[i:i + seq_len] for i in ix])).long().to(device)
            y = torch.from_numpy(np.stack([train_data[i + 1:i + seq_len + 1] for i in ix])).long().to(device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
                _, loss, _ = model(x, y)
            (loss / args.grad_accum).backward()
            step_loss += loss.item() / args.grad_accum
        if args.grad_clip:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
        optimizer.step()
        running.append(step_loss)
        tokens_seen += tokens_per_step

        if step % args.log_every == 0 or step == args.max_steps - 1:
            elapsed = time.time() - t0
            recent = float(np.mean(running[-max(1, args.log_every):])) if running else step_loss
            print(f"step {step:6d}/{args.max_steps} loss {recent:.4f} "
                  f"lr {lr:.2e} tok/s {tokens_seen / max(elapsed, 1e-9):,.0f} "
                  f"elapsed {elapsed/60:.1f}m", flush=True)
        if val_data is not None and args.eval_every and (step + 1) % args.eval_every == 0:
            vloss = evaluate(raw_model, val_data, args.batch_size, seq_len, device, dtype)
            print(f"  [eval] step {step+1} val_loss {vloss:.4f} "
                  f"(perplexity {math.exp(min(vloss, 20)):.1f})", flush=True)
            if vloss < best_val:
                best_val = vloss
                save_checkpoint(out_dir / "best.pt", raw_model, optimizer, cfg,
                                step + 1, vloss, {"tokens_seen": tokens_seen})
        if args.save_every and (step + 1) % args.save_every == 0:
            save_checkpoint(out_dir / f"step{step+1}.pt", raw_model, optimizer, cfg,
                            step + 1, best_val, {"tokens_seen": tokens_seen})

    final_val = evaluate(raw_model, val_data, args.batch_size, seq_len, device, dtype) \
        if val_data is not None else float("nan")
    save_checkpoint(out_dir / "last.pt", raw_model, optimizer, cfg,
                    args.max_steps, final_val, {"tokens_seen": tokens_seen})
    if (math.isfinite(final_val) and final_val < best_val) or not (out_dir / "best.pt").exists():
        # 'best' falls back to 'last' when there is no usable validation
        # signal, so downstream steps can always point at best.pt.
        best_val = min(best_val, final_val) if math.isfinite(final_val) else final_val
        save_checkpoint(out_dir / "best.pt", raw_model, optimizer, cfg,
                        args.max_steps, final_val, {"tokens_seen": tokens_seen})
    def _jsonable(x):
        return x if isinstance(x, float) and math.isfinite(x) else None
    summary = {"final_step": args.max_steps, "tokens_seen_this_run": tokens_seen,
               "val_loss": _jsonable(final_val), "best_val_loss": _jsonable(best_val),
               "params": n, "elapsed_sec": round(time.time() - t0, 1)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("done:", summary)
    print(f"checkpoint: {out_dir/'last.pt'} | best: {out_dir/'best.pt'}")


if __name__ == "__main__":
    main()

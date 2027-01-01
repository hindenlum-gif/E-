#!/usr/bin/env python3
"""Generate text with a 369AI checkpoint (one-shot or interactive chat).

Examples:
  python scripts/generate.py --checkpoint checkpoints/pretrain/best.pt \
      --prompt "The capital of France is"
  python scripts/generate.py --checkpoint checkpoints/sft/last.pt --chat
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch  # noqa: E402

from ai369.agent import format_messages, render_system_prompt  # noqa: E402
from ai369.config import ModelConfig  # noqa: E402
from ai369.model import Model369AI  # noqa: E402
from ai369.tokenizer import ByteTokenizer  # noqa: E402


def load_model(checkpoint, device):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = Model369AI(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, cfg, ckpt


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--prompt", default=None, help="one-shot prompt (raw completion mode)")
    ap.add_argument("--chat", action="store_true",
                    help="interactive chat using the 369AI role format")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=0, help="0 = disabled")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "mps"])
    args = ap.parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "mps" if args.device == "auto" and torch.backends.mps.is_available()
        else args.device if args.device != "auto" else "cpu")
    tok = ByteTokenizer.load(args.tokenizer)
    model, cfg, ckpt = load_model(args.checkpoint, device)
    print(f"# {args.checkpoint} step={ckpt.get('step')} val_loss={ckpt.get('val_loss')} "
          f"params={model.count_parameters():,} device={device}", file=sys.stderr)
    eos = tok.eos_token_id

    def generate_text(prompt: str) -> str:
        ids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
        out = model.generate(ids, args.max_new_tokens, temperature=args.temperature,
                             top_k=args.top_k or None, top_p=args.top_p,
                             eos_token_id=eos, seed=args.seed)
        return tok.decode(out[0, ids.shape[1]:].tolist())

    if args.chat:
        history = [{"role": "system", "content": render_system_prompt()}]
        print("369AI chat -- Ctrl+C / empty line twice to exit", file=sys.stderr)
        try:
            while True:
                user = input("\nuser> ").strip()
                if not user:
                    break
                history.append({"role": "user", "content": user})
                prompt = format_messages(history, add_generation_prompt=True)
                reply = generate_text(prompt).split("<|endoftext|>")[0].strip()
                print(f"\nassistant> {reply}")
                history.append({"role": "assistant", "content": reply})
        except (KeyboardInterrupt, EOFError):
            pass
    else:
        prompt = args.prompt or "Hello"
        reply = generate_text(prompt)
        print(reply.split("<|endoftext|>")[0])


if __name__ == "__main__":
    main()

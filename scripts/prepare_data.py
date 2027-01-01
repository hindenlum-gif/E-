#!/usr/bin/env python3
"""Tokenize a text corpus into train.bin / val.bin (uint16 memmaps)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ai369.data import prepare_dataset  # noqa: E402
from ai369.tokenizer import ByteTokenizer  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", nargs="+", required=True,
                    help="text file(s) or directory/directories of text")
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--out", default="data/bin")
    ap.add_argument("--val-frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tok = ByteTokenizer.load(args.tokenizer)
    print(f"tokenizer vocab={tok.vocab_size:,} from {args.tokenizer}")
    stats = prepare_dataset(args.input, tok, args.out,
                            val_frac=args.val_frac, seed=args.seed)
    print(stats)
    print(f"wrote {args.out}/train.bin ({stats['train_tokens']:,} tokens) and "
          f"{args.out}/val.bin ({stats['val_tokens']:,} tokens)")
    print(f"note: at 10M params, {stats['train_tokens']:,} tokens is a "
          f"smoke-scale run; a serious run wants roughly 0.2-2B tokens "
          f"(Chinchilla-style ~20 tokens/param is 200M).")


if __name__ == "__main__":
    main()

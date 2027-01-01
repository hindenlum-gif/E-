#!/usr/bin/env python3
"""Train the 369AI byte-level BPE tokenizer.

Examples:
  # tiny smoke tokenizer from the bundled sample corpus
  python scripts/train_tokenizer.py --input data/sample_corpus.txt \
      --vocab-size 1024 --out tokenizer/tokenizer.json

This automates the training pipeline end-to-end (tokenizer ->
pretrain -> SFT -> web export):

  # 1. tokenizer (do this on your real training corpus, vocab 8192)
  python scripts/train_tokenizer.py --input path/to/corpus \
      --vocab-size 8192 --out tokenizer/tokenizer.json

  # 2. tokenize the corpus into train/val .bin files
  python scripts/prepare_data.py --input path/to/corpus \
      --tokenizer tokenizer/tokenizer.json --out data/bin

  # 3. pretrain (see scripts/train.py --help)
  # 4. SFT for chat/tool behaviour (see scripts/train_sft.py --help)
  # 5. export for the web (see scripts/export_web.py --help)

If the corpus runs out of repeated pairs before the target vocab,
the saved tokenizer is smaller than requested -- the training script
checks the tokenizer against the model config and tells you to fix
the config's ``vocab_size`` to match.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ai369.data import iter_input_files, read_documents  # noqa: E402
from ai369.tokenizer import train_bpe  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", required=True,
                    help="text files or directories of .txt/.md/.py/.jsonl ...")
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--min-pair-count", type=int, default=2)
    ap.add_argument("--max-documents", type=int, default=0,
                    help="0 = all documents (sampling a subset speeds this up)")
    ap.add_argument("--out", default="tokenizer/tokenizer.json")
    args = ap.parse_args()

    files = iter_input_files(args.input)
    print(f"found {len(files)} files")
    docs = []
    for f in files:
        docs.extend(read_documents(f))
        if args.max_documents and len(docs) >= args.max_documents:
            docs = docs[:args.max_documents]
            break
    total_chars = sum(len(d) for d in docs)
    print(f"training on {len(docs):,} documents ({total_chars:,} chars) "
          f"-> target vocab {args.vocab_size:,}")
    tok = train_bpe(docs, vocab_size=args.vocab_size,
                    min_pair_count=args.min_pair_count)
    tok.save(args.out)
    print(f"saved {args.out}: vocab_size={tok.vocab_size:,} "
          f"({len(tok.merges):,} merges + {len(tok.specials)} specials + 256 bytes)")
    if tok.vocab_size < args.vocab_size:
        print("WARNING: corpus exhausted before target vocab size. "
              "Either add more/diverse text or reduce vocab_size in the "
              "model config to this tokenizer's size before training.")


if __name__ == "__main__":
    main()

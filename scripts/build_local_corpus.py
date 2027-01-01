#!/usr/bin/env python3
"""Build a Phase-2-style conversation corpus from locally reachable data.

Formats Stanford Alpaca Q&A (52k examples) into the same chat text format
the Phase-2 Colab notebook uses for UltraChat/OpenAssistant:
    <|user|>\n...<|endoftext|>\n<|assistant|>\n...<|endoftext|>\n

Usage:
  curl -sL https://codeload.github.com/tatsu-lab/stanford_alpaca/tar.gz/refs/heads/main | tar xz -C /tmp/ghdata
  python scripts/build_local_corpus.py \
      --alpaca /tmp/ghdata/stanford_alpaca-main/alpaca_data.json \
      --out data/corpus_local.txt
"""
import argparse
import json
import random
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpaca", default="/tmp/ghdata/stanford_alpaca-main/alpaca_data.json")
    ap.add_argument("--out", default="data/corpus_local.txt")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-chars", type=int, default=4000)
    args = ap.parse_args()

    data = json.loads(Path(args.alpaca).read_text(encoding="utf-8"))
    docs = []
    skipped = 0
    for e in data:
        instr = (e.get("instruction") or "").strip()
        inp = (e.get("input") or "").strip()
        out = (e.get("output") or "").strip()
        if not instr or not out:
            skipped += 1
            continue
        user = instr + (f"\n{inp}" if inp else "")
        if len(user) > args.max_chars or len(out) > args.max_chars:
            skipped += 1
            continue
        docs.append(f"<|user|>\n{user}<|endoftext|>\n<|assistant|>\n{out}<|endoftext|>\n")
    random.Random(args.seed).shuffle(docs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(docs)
    out_path.write_text(text, encoding="utf-8")
    print(f"docs={len(docs):,} skipped={skipped:,} chars={len(text):,} "
          f"bytes={out_path.stat().st_size:,} est_tokens~{len(text)//4:,}")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

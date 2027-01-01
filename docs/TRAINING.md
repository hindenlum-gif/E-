# Training 369AI — from smoke test to a serious run

369AI is built so one person can run the whole pipeline. This guide
scales from "does it work?" (minutes, CPU) to "a model that actually
behaves" (hours–days, one GPU).

## 0. Install

```bash
pip install -e ".[train]"    # numpy + torch
# GPU users: install torch with your CUDA index first if needed, e.g.
# pip install torch --index-url https://download.pytorch.org/whl/cpu  (CPU-only example)
```

## 1. Tokenizer

Train on the *same kind of text* you will pretrain on:

```bash
python scripts/train_tokenizer.py --input path/to/corpus \
    --vocab-size 8192 --out tokenizer/tokenizer.json
```

Notes:

- Byte-level BPE: base alphabet is 256 UTF-8 bytes, so nothing is
  ever un-tokenizable; merges are learned from your corpus.
- If the corpus is small, training stops below 8,192 vocab
  (`min_pair_count=2`). The printed vocab size is what matters:
  **set `vocab_size` in `configs/369ai-10m.json` to the tokenizer's
  vocab** before pretraining — `train.py` refuses to run on a mismatch.
- For a quick smoke test the bundled corpus + `--vocab-size 1024` works.

## 2. Data preparation

```bash
python scripts/prepare_data.py --input path/to/corpus \
    --tokenizer tokenizer/tokenizer.json --out data/bin
```

Produces `train.bin` / `val.bin` (uint16 token arrays, memmap-friendly).
Documents are EOS-separated; the split is by document, seeded.

Use corpora you have the rights to train on. Good starting points
(sources vary in license — check each dataset's terms): general web
text (e.g. FineWeb-style corpora), books/code from public-domain or
permissively licensed collections, and your own text. *Keep a record
of what you used — fill in `MODEL_CARD.md`.* More notes in
`docs/DATA.md`.

## 3. Pretraining — how much?

Rule-of-thumb sizing for a ~10M model:

| Run | Tokens | Expectation |
|---|---|---|
| Smoke | 1–10M | Pipeline check; model spells common words, little else |
| Small but real | 100–300M | Coherent short text, basic facts/code patterns; ~Chinchilla-optimal for 10M is ~200M |
| Serious | 1–2B | Much stronger language modelling; small models keep improving well past Chinchilla when serving cost matters more than training cost |
| Heavy (this repo's intent) | multi-B | Best possible 10M-class model; repeated epochs on high-quality data beat one epoch of noisy data at this scale |

Practical settings (`scripts/train.py` defaults are a sane recipe):

```bash
python scripts/train.py \
    --batch-size 32 --seq-len 1024 \
    --max-steps 20000 --lr 3e-3 \
    --device cuda --dtype bf16 \
    --eval-every 1000 --save-every 5000 \
    --out checkpoints/pretrain
```

- Effective batch = `--batch-size × --seq-len × --grad-accum`.
  Aim for ~0.25–0.5M tokens/step for a serious run (adjust grad-accum).
- Watch `tok/s` in the log and project total wall time before committing.
- `--resume checkpoints/pretrain/last.pt` continues with optimizer state.
- CPU smoke: `--device cpu --dtype fp32 --batch-size 8 --seq-len 256 --max-steps 200`.

## 4. SFT — chat and tool behaviour

```bash
python scripts/train_sft.py --init checkpoints/pretrain/best.pt \
    --data data/agentic_examples.jsonl path/to/your_chats.jsonl \
    --epochs 3 --lr 3e-4 --out checkpoints/sft
```

Loss is applied only to assistant tokens. Example JSONL format and
the exact chat/tool rendering are documented in `docs/AGENT_FORMAT.md`.
Write your own examples in the same format: the model learns the
protocol from repetitions of *format*, and correctness from good data.

Order-of-magnitude: hundreds of examples teach the format; thousands
to tens of thousands teach reliable behaviour across tasks.

## 5. Evaluate

```bash
python scripts/evaluate.py --checkpoint checkpoints/pretrain/best.pt --data data/bin/val.bin
python scripts/generate.py --checkpoint checkpoints/sft/last.pt --chat
python scripts/agent_cli.py --checkpoint checkpoints/sft/last.pt --task "What is 137 * 29?"
```

(Random-init baseline val loss ≈ ln(vocab) ≈ 9.0 nats at 8,192 vocab.)

## 6. Export for the web

```bash
python scripts/export_web.py --checkpoint checkpoints/sft/last.pt \
    --out web/demo-model --bits 4 --trained
python3 -m http.server 8000 --bind 0.0.0.0    # open /web/
```

See `docs/WEB.md` for the format. `--bits 8` if int4 quality loss
bothers you on your checkpoint; measure with `generate.py` before/after.

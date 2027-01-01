# 369AI

**A ~10M-parameter language model that trains anywhere and runs in your browser.**

[![License: Apache 2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Params: 9,771,264](https://img.shields.io/badge/params-9%2C771%2C264-6ee7ff.svg)](#architecture)
[![Web bundle: ~5 MB int4](https://img.shields.io/badge/web%20bundle-%7E5%20MB%20int4-a78bfa.svg)](docs/WEB.md)
[![Tests](https://github.com/hindenlum-gif/E-/actions/workflows/test.yml/badge.svg)](https://github.com/hindenlum-gif/E-/actions/workflows/test.yml)

369AI is a small decoder-only transformer built from scratch to be:

- **Trainable** end-to-end (tokenizer → pretraining → SFT → export) on one modest GPU — or a CPU smoke run in minutes.
- **Super-compressed**: the full model is **≈5 MB at int4** (≈10 MB int8, ≈39 MB fp32).
- **Browser-native**: a dependency-free JavaScript engine loads the quantized bundle and generates locally — no server, no GPU, no API key, works offline.
- **Agent-ready**: trained (SFT stage included) to follow a strict `<tool_call>` JSON protocol, with a host-side agent loop, safe calculator tool, and example trajectories.
- **Properly licensed**: Apache-2.0 for code, tokenizer, sample data and released weights (see [LICENSE](LICENSE) / [NOTICE](NOTICE)). Model card in [MODEL_CARD.md](MODEL_CARD.md).

> **Trained release (`369AI-10M-real`):** `web/demo-model/` contains a model
> pretrained on **49,987,584 tokens** of free real English (TinyStories +
> Project Gutenberg, val loss 4.70) via the one-click Colab notebook below,
> then SFT-tuned for chat + calculator tool calls. Chat behaviours (greetings,
> jokes, tool use) work; general factual knowledge is still weak at this
> scale — see the honest sample list in [MODEL_CARD.md](MODEL_CARD.md).
> (The earlier template-corpus `369AI-10M-basics` remains reproducible via
> `configs/369ai-10m-basics.json`.)

> **Train the real-data model (50M tokens, one click):** open
> [`369AI_Train_50M.ipynb`](369AI_Train_50M.ipynb) in Google Colab, select a free
> T4 GPU, and *Run all*. It downloads free basic-English data (TinyStories +
> Project Gutenberg), trains the tokenizer + model + chat SFT with everything
> saved to your Google Drive (`MyDrive/369AI/`), and zips the 4.9 MB web bundle
> for download. No local GPU or GitHub token needed — the notebook is
> self-contained and resumable.
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hindenlum-gif/E-/blob/arena/adbc50f4-e/369AI_Train_50M.ipynb)
>
> **Phase 2 (+100M tokens):** [`369AI_Train_Phase2_100M.ipynb`](369AI_Train_Phase2_100M.ipynb)
> continues from the Phase-1 checkpoint with ~50M tokens of real multi-turn
> conversations (UltraChat + OpenAssistant) and ~50M+ tokens of English
> (more TinyStories + Gutenberg), then SFT v3. Same deal: T4 GPU → Run all → "exported".
>
> **Phase 2 on Kaggle:** [`369AI_Train_Phase2_100M_Kaggle.ipynb`](369AI_Train_Phase2_100M_Kaggle.ipynb)
> is the same run on Kaggle's free GPU (Settings → GPU T4/P100 + Internet ON → Run all).
> Starting weights auto-resolve: attach an optional private dataset with `best.pt` +
> `tokenizer.json` from Drive for the exact Phase-1 checkpoint, or just run — it downloads
> the deployed web bundle from GitHub and dequantizes it as the init. The finished
> `369AI-web-bundle-v2.zip` lands in the notebook's Output tab.

## Quick start (5 minutes, CPU-friendly)

```bash
pip install -e ".[train]"        # numpy + torch (CPU torch is fine for the smoke run)

# 1) tokenizer on the bundled sample corpus
python scripts/train_tokenizer.py --input data/sample_corpus.txt \
    --vocab-size 1024 --out tokenizer/tokenizer.json

# 2) tokenize -> train.bin / val.bin
python scripts/prepare_data.py --input data/sample_corpus.txt \
    --tokenizer tokenizer/tokenizer.json --out data/bin

# 3) a few training steps (config vocab must match your tokenizer!)
python -c "import json; p='configs/369ai-10m.json'; c=json.load(open(p)); c['vocab_size']=1024; json.dump(c, open('/tmp/cfg.json','w'))"
python scripts/train.py --config /tmp/cfg.json --tokenizer tokenizer/tokenizer.json \
    --batch-size 8 --seq-len 256 --max-steps 200 --device cpu --out checkpoints/smoke

# 4) export the ~5 MB web bundle and open it
python scripts/export_web.py --checkpoint checkpoints/smoke/last.pt \
    --tokenizer tokenizer/tokenizer.json --out web/demo-model --bits 4
python3 -m http.server 8000 --bind 0.0.0.0     # → http://localhost:8000/web/
```

Prefer zero install? The trained basics bundle is already in
`web/demo-model/` — just serve and open `/web/` and chat with it.

## Architecture

Canonical config: [`configs/369ai-10m.json`](configs/369ai-10m.json) — **9,771,264 unique parameters**.

| Component | Setting | Parameters |
|---|---|---:|
| Token embedding (tied LM head) | 8,192 × 256 | 2,097,152 |
| Attention / layer (GQA) | 4 Q-heads / 2 KV-heads, head_dim 64, RoPE | 196,608 |
| SwiGLU MLP / layer | 3 × 256 × 576 | 442,368 |
| Norms / layer | 2 × 256 (RMSNorm) | 512 |
| 12 layers | | 7,673,856 |
| Final norm | | 256 |
| **Total** | d_model=256, context 2,048 | **9,771,264** |

Design choices, briefly:

- **Depth over width** (12 layers × 256): multi-step composition is what agent behaviour will be built on.
- **Grouped-query attention** halves KV-cache cost vs multi-head — at 2,048 context the cache is ≈25 MB (fp16).
- **Tied embeddings** save ~2M params (the single biggest line item) for free at this scale.
- **Byte-level BPE** (base alphabet = 256 UTF-8 bytes): lossless for English, code, Nepali/Devanagari, emoji — anything. 9 special tokens reserve the chat/tool protocol (`<|user|>`, `<|assistant|>`, `<|tool_result|>`, …).
- **RMSNorm + RoPE + SwiGLU, no biases** — the modern small-model recipe, implemented identically in PyTorch, NumPy and JavaScript (parity-tested).

Full rationale: [`src/ai369/config.py`](src/ai369/config.py) and [`docs/WEB.md`](docs/WEB.md).

## The full pipeline

```
your text corpus
  └─ scripts/train_tokenizer.py   → tokenizer/tokenizer.json        (byte BPE, target vocab 8192)
  └─ scripts/prepare_data.py      → data/bin/{train,val}.bin        (uint16 memmaps)
  └─ scripts/train.py             → checkpoints/pretrain/*.pt       (AdamW, cosine LR, bf16, resume)
  └─ scripts/train_sft.py         → checkpoints/sft/last.pt         (chat + tool-call SFT)
  └─ scripts/export_web.py        → web/demo-model/weights.{json,bin}   (int4 ≈5 MB)
  └─ web/index.html + 369ai.js    → inference in the browser tab
```

- **Pretraining scale**: ~200M tokens is Chinchilla-scale for 10M params; 1–2B+ tokens is where a serious, heavily-trained 369AI lives. A single GPU handles this comfortably. See [`docs/TRAINING.md`](docs/TRAINING.md).
- **SFT**: loss on assistant tokens only; teaches chat format and the `<tool_call>` protocol from `data/agentic_examples.jsonl` + your own examples ([`docs/AGENT_FORMAT.md`](docs/AGENT_FORMAT.md)).
- **Agents**: `src/ai369/agent.py` provides the host loop (generate → parse call → execute → feed result → repeat) with safe starter tools; CLI at `scripts/agent_cli.py`; the web playground's *Agent* mode does the same in-browser with a safe calculator.
- **Evaluation**: `scripts/evaluate.py` (val loss/perplexity), `scripts/generate.py` (completion + chat REPL).

## Repository map

```
configs/369ai-10m.json     canonical architecture (9,771,264 params)
src/ai369/
  config.py                architecture + exact parameter accounting
  tokenizer.py             byte-level BPE (pure stdlib; JS-identical)
  model.py                 PyTorch transformer (training)
  numpy_forward.py         NumPy reference inference (no torch needed)
  quantize.py              int4/int8 web export format (369ai-web-v1)
  data.py                  corpus → .bin, SFT conversation encoding
  agent.py                 tool protocol, safe calculator, agent loop
scripts/                   train_tokenizer / prepare_data / train / train_sft /
                           generate / evaluate / agent_cli / export_web
web/                       simple chat UI + browser engine (369ai.js) + trained basics bundle
data/                      sample corpus + agentic SFT examples (original, Apache-2.0)
tokenizer/                 basics tokenizer.json (vocab 6,735, trained on the generated corpus)
tests/                     unit tests + make_fixture.py + js_parity.mjs
docs/                      TRAINING / WEB / AGENT_FORMAT / DATA / ROADMAP
```

## Tests

```bash
pip install -e ".[train]"
python -m unittest discover -s tests -v          # 27 tests: tokenizer, agent, model,
                                                  # export, data, torch↔numpy parity
python tests/make_fixture.py --out /tmp/369ai-fixture
node tests/js_parity.mjs /tmp/369ai-fixture      # JS engine ↔ NumPy logits parity
make test js-test                                # or via Makefile
```

CI (`.github/workflows/test.yml`) runs unit tests, JS parity, and an
end-to-end CPU smoke run (tokenizer → data → 30 training steps → export).

## Serve the web demo

```bash
python3 -m http.server 8000 --bind 0.0.0.0
# open http://localhost:8000/web/
```

(Serve the repo *root* so the page can load `tokenizer/tokenizer.json`.
Any static host works; the page can also load locally-selected export files.)

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
Sample corpus and example data in `data/` are original works released
under the same license. Training on third-party corpora is up to you:
check each dataset's terms for training and redistribution rights,
and record what you used in your copy of `MODEL_CARD.md`.

Contributions welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).
Security notes: [SECURITY.md](SECURITY.md). Citation: [CITATION.cff](CITATION.cff).

# Changelog

All notable changes to 369AI are recorded here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- 369AI-10M architecture: 9,771,264-parameter decoder-only transformer
  (d_model=256, 12 layers, GQA 4Q/2KV heads, RoPE, SwiGLU, tied
  8,192-token embeddings, 2,048 context).
- Byte-level BPE tokenizer (pure stdlib), trained with an incremental
  pair-index algorithm; identical Python and JavaScript encoders.
- Pretraining pipeline (`scripts/train.py`): AdamW with matrix-only
  weight decay, warmup+cosine LR, bf16 autocast, KV-cached generation,
  checkpoint/resume, validation perplexity.
- SFT pipeline (`scripts/train_sft.py`) with loss on assistant tokens
  only, teaching chat + `<tool_call>` protocol.
- Agent host loop (`src/ai369/agent.py`) with safe AST calculator,
  UTC clock and word-count tools; CLI in `scripts/agent_cli.py`.
- Web export format `369ai-web-v1`: per-row symmetric int4/int8/fp32
  quantization (~5 MB at int4 for the canonical model).
- Dependency-free JavaScript inference engine + playground
  (`web/369ai.js`, `web/index.html`), including in-browser agent mode.
- NumPy reference implementation with PyTorch/NumPy/JS parity tests.
- Random-initialisation demo bundle for instant web smoke tests
  (explicitly marked untrained in its manifest).
- **Trained basics release (`369AI-10M-basics`)**: generated 10.1M-token
  basics corpus (`scripts/generate_basics_corpus.py`), 6,735-token BPE,
  one epoch pretraining (val loss 0.367) + chat/tool SFT, exported as a
  4.85 MB int4 bundle serving a simple chat UI (`web/index.html`).
- Fixed generation-prompt token-boundary bug: prompts now end at
  `<|assistant|>` with no trailing newline (matching BPE training
  tokenisation); regression test added.
- Apache-2.0 licensing (`LICENSE`, `NOTICE`), model card, citation,
  CI (unit tests, JS parity, end-to-end CPU smoke run).

### Known limitations
- The basics release is trained on synthetic template-generated text;
  it handles basic facts/arithmetic/code patterns but creative and
  out-of-distribution prompts remain weak (see `MODEL_CARD.md`).
  A larger natural corpus run is the path to a stronger model
  (see `docs/TRAINING.md` for sizing).
- Web inference currently uses the pure-JS engine (single thread);
  WebGPU/WASM backends are on the roadmap (`docs/ROADMAP.md`).

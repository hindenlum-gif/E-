# Model card — 369AI-10M

## Overview

369AI is a decoder-only transformer language model with
**9,771,264 unique parameters**, designed to be:

- **trainable** from scratch on a single modest GPU (or CPU for smoke runs),
- **compressible** to ≈5 MB (int4) / ≈10 MB (int8),
- **runnable entirely in a web browser** with a dependency-free
  JavaScript engine (no server round-trips),
- **fine-tunable for tool-using agent behaviour** via a strict,
  machine-parseable `<tool_call>` protocol.

| | |
|---|---|
| Architecture | Decoder-only transformer, pre-norm |
| d_model / layers | 256 / 12 |
| Attention | Grouped-query: 4 Q heads, 2 KV heads, head_dim 64, RoPE (θ=10⁴), causal SDPA |
| MLP | SwiGLU, hidden 576, no biases |
| Norm | RMSNorm (ε=10⁻⁵) |
| Embeddings | Tied input/output, 8,192-token byte-level BPE |
| Context | 2,048 tokens (RoPE; longer needs fine-tuning/evaluation) |
| License | Apache-2.0 (code, tokenizer, sample data, and — when released under this repo — weights) |
| Parameters | 9,771,264 (fp32 ≈39 MB · int8 ≈10 MB · int4 ≈5 MB) |

## Status of the weights in this repo

**Released: `369AI-10M-real`** — the bundle in `web/demo-model/`
(manifest `trained: true`) is trained on free real English data via
the one-click Colab notebook (`369AI_Train_50M.ipynb`). Canonical
8,192-vocab config: **9,771,264 parameters**, **5,045,248-byte** int4
bundle. This replaces the earlier `369AI-10M-basics` template-corpus
model (kept reproducible via `configs/369ai-10m-basics.json` +
`scripts/generate_basics_corpus.py`).

Training run (2027-01-01, Google Colab T4, artifacts in Drive):

| Stage | Detail |
|---|---|
| Corpus | TinyStories (230 MB prefix, simple-English stories) + Project Gutenberg public-domain books (~25 titles), joined with `<|endoftext|>` |
| Tokens | **49,987,584 seen** (3,051 steps × 32 × 512), 98/2 train/val split |
| Tokenizer | Byte BPE on a 15 MB corpus sample → vocab **8,192** (full) |
| Pretraining | AdamW lr 3e-3 cosine → 3e-4, warmup 150, bf16 on T4, ~43 min |
| Pretrain val loss | **4.70 nats** (perplexity ~110; random baseline ln(8192) ≈ 9.01). Real text is far less predictable than the old template corpus (0.367) — the numbers are not comparable. |
| SFT | `scripts/make_chat_sft.py` v2: 4,405 conversations (casual greetings, small talk, jokes, ambiguous-fragment clarifications, varied facts, beginner code, Nepali basics; calculator tool trajectories 39%), 2 epochs, lr 3e-4 |
| Export | int4 symmetric per-row quantization, `trained: true` |

Verified greedy generations from the exported JS bundle in Node
(`web/369ai.js`, temperature 0) — **mixed, reported honestly**:

Works:
- `hey` → “Hey! How can I help you today?” ✓ (the old model failed here)
- `who is it?` → “It's me, 369AI! How can I help you?” ✓ (no spurious calculator)
- `Tell me a joke.` → “Why did the bicycle fall over? Because it was two tired!” ✓
- Capital of Nepal ✓ · photosynthesis ✓ · `137 * 29` → correct calculator tool call ✓

Still wrong (general knowledge is undertrained at 50M tokens / 3k steps):
- “largest planet” → “Jakarta is the largest planet…” ✗
- “How many legs does a dog have?” / “Who wrote Romeo and Juliet?” /
  “What colour is a banana?” → confident nonsense ✗
- `58 + 37` → answered directly (should tool-call) and wrongly (105) ✗
- Haiku / Nepali thank-you → garbled ✗

Verdict: real-data pretraining + v2 SFT fixed the chat behaviours,
but factual recall needs substantially more training (resume the
Colab run for more steps/epochs and/or richer fact SFT).

When you publish your own trained weights, fill in the evaluation
table below and export with `--trained` so the manifest says so.

## Intended use

- Research and education: studying every stage of LLM training at a
  scale one person can run end-to-end.
- On-device / in-browser assistants with narrow, well-scoped tasks.
- A base for tool-calling experiments: calculator, lookup and
  workflow tools supplied by the host program.
- Benchmarking quantization and browser inference on a known-small model.

## Out of scope / limitations

- **Not a frontier assistant.** At ~10M parameters, knowledge,
  reasoning and instruction-following are limited and emerge only
  with substantial training. Expect confident errors, repetition,
  and weak arithmetic *in the weights* — which is precisely why the
  agent design routes arithmetic to a deterministic calculator tool.
- **English/code-first by default.** The byte-level tokenizer handles
  any UTF-8 text, but quality in a language follows its share of the
  training corpus. Add data (e.g. Nepali) and retrain the tokenizer.
- **2,048-token context.** Long-document agents need continued
  training at longer lengths and evaluation for degradation.
- **No safety tuning is bundled.** SFT data you supply decides
  behaviour. Do not deploy publicly without your own evaluation and
  guardrails (treat model-proposed tool arguments as untrusted).

## Training data guidance

Use text you have the rights to train on and redistribute models
trained on. The bundled `data/sample_corpus.txt` (original, Apache-2.0)
is only large enough for pipeline smoke tests. For a real run, see
`docs/TRAINING.md`; record your corpus, its license, token count and
hyperparameters here when you release weights:

| Field | Your run here |
|---|---|
| Pretraining corpus + license | TinyStories (HF dataset) + Project Gutenberg public-domain texts, downloaded by `369AI_Train_50M.ipynb` |
| Tokens trained | 49,987,584 tokens seen (one pass over ~50M-token bin, random windows) |
| SFT data | 4,405 conversations from `scripts/make_chat_sft.py` v2 (39% calculator tool trajectories) |
| Peak LR / schedule | Pretrain 3e-3, warmup 150, cosine → 3e-4; SFT 3e-4, 2 epochs |
| Final val loss / perplexity | Pretrain 4.70 nats / ppl ~110 (held-out tail of same corpus; random = 9.01) |
| Hardware + wall time | Google Colab free T4 GPU: pretrain ~43 min, SFT ~1 min |

## Evaluation

Report at least: validation loss/perplexity on held-out text
(`scripts/evaluate.py`), a few fixed generation prompts with sampling
settings, and — for agent claims — tool-call accuracy on held-out
tasks (valid JSON rate, correct tool choice, correct final answer
after tool execution). There is no bundled benchmark harness yet;
contributions welcome (see `docs/ROADMAP.md`).

## Environmental notes

Training cost dominates this model's footprint. Prefer training once
well (documented hyperparameters) over many silent retrains, reuse
checkpoints, and consider the carbon cost of long runs. Inference is
deliberately cheap: ~5 MB downloaded once, then local generation.

## Citation

See `CITATION.cff`.

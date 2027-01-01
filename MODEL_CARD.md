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

**Released: `369AI-10M-basics`** — the bundle in `web/demo-model/`
(manifest `trained: true`) is actually trained. This export uses
`configs/369ai-10m-basics.json`: the canonical architecture with a
6,735-token vocabulary (the largest BPE that the basics corpus
supports with pair-count ≥ 2), i.e. **9,398,272 parameters** and a
**4,852,924-byte int4 bundle**. The canonical 8,192-vocab config
remains the target for a future large-corpus run.

Training run (2027-01-01, reproducible from this repo):

| Stage | Detail |
|---|---|
| Corpus | `scripts/generate_basics_corpus.py` (seeds 369 + 370), original synthetic text: English basics, science/geography facts, arithmetic, conversions, vocab/grammar, English↔Nepali basics, beginner Python, reading comprehension, chat/tool dialogues |
| Tokens | 10,113,295 total (9,911,030 train / 202,265 val) |
| Tokenizer | Byte BPE trained on the full corpus → vocab 6,735 |
| Pretraining | 2,420 steps × 16 × 256 tokens = 9,912,320 tokens seen (1 epoch), AdamW lr 3e-3 cosine → 3e-4, warmup 100, fp32 CPU, ~84 min on 2 cores |
| Pretrain val loss | **0.367 nats** (perplexity 1.44; random baseline ln(6735) ≈ 8.82) |
| SFT | 9,143 conversations (basics chat/tool set + handwritten basics extras + repo agentic examples), 2 epochs, lr 3e-4, loss on assistant tokens only (0.22 → 0.058). Pure arithmetic questions were normalised to calculator tool calls. |
| Post-SFT raw-text val loss | 0.548 nats (narrow SFT trades raw-text loss for chat/tool behaviour) |
| Export | int4 symmetric per-row quantization, `trained: true` |

Example greedy generations from the exported JS bundle (verified in
Node against `web/369ai.js`):

- “What is the capital of Nepal?” → “The capital of Nepal is Kathmandu.”
- “Explain photosynthesis simply.” → correct one-sentence definition
- “How do you say ‘thank you’ in Nepali?” → “धन्यवाद (dhanyavad)” ✓
- “What is 137 * 29?” → emits a correct `calculator` tool call;
  the host executes it and the model answers “The result is 3973.”
- “Convert 5 kilometres to metres.” → “5000 metres.” ✓
- Creative prompts (haiku) are weaker and can degenerate — see Limitations.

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
| Pretraining corpus + license | Synthetic basics corpus generated by `scripts/generate_basics_corpus.py` (original text, Apache-2.0) |
| Tokens trained | 10,113,295 corpus tokens; 9,912,320 seen in pretraining |
| SFT data | 9,143 synthetic chat/tool conversations (same generator + handwritten extras + `data/agentic_examples.jsonl`) |
| Peak LR / schedule | Pretrain 3e-3, warmup 100, cosine → 3e-4; SFT 3e-4 cosine → 3e-5 |
| Final val loss / perplexity | Pretrain 0.367 nats / ppl 1.44 (held-out basics tail) |
| Hardware + wall time | 2-core CPU, 4 GB RAM: pretrain ~84 min, SFT ~10 min |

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

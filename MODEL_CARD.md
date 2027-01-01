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

**The demo bundle in `web/demo-model/` is randomly initialised**
(seed 369) and is shipped only so the web pipeline can be smoke-tested.
It will produce gibberish. A capable 369AI requires:

1. a tokenizer trained on your corpus (target vocab 8,192),
2. pretraining (see `docs/TRAINING.md` for token-count guidance),
3. SFT on chat/tool examples (`scripts/train_sft.py`),
4. export with `--trained` so the manifest says so.

When you publish trained weights, fill in the evaluation table below
and set `trained: true` in the export manifest.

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
| Pretraining corpus + license | _to fill in_ |
| Tokens trained | _to fill in_ |
| SFT data | _to fill in_ |
| Peak LR / schedule | _to fill in_ |
| Final val loss / perplexity | _to fill in_ |
| Hardware + wall time | _to fill in_ |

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

# Data guide

## What the pipeline accepts

`scripts/train_tokenizer.py` and `scripts/prepare_data.py` accept:

- individual files or directories (searched recursively) containing
  `.txt`, `.md`, `.py`, `.js`, `.json`, `.jsonl`, `.csv`, `.rst`,
- `.jsonl` lines either as plain text or as `{"text": "..."}` objects
  (one document per line).

Every input byte is UTF-8 text (invalid bytes are replaced). There is
no downloader and no scraping built in — deliberately. You choose
sources you have the rights to use, obtained however you prefer.

## Choosing a pretraining corpus

For a ~10M model, quality and cleanliness beat raw messiness:

- **Deduplicate** near-identical documents (repetition teaches
  memorisation loops, not language).
- **Balance** the mix toward what you want the model to do:
  general English prose, code (with comments), math word problems,
  and — crucially for agents — dialogue/instruction text.
- **Languages**: the tokenizer is byte-level, so any UTF-8 language
  works. Quality per language tracks its share of training data;
  if you care about e.g. Nepali, include Nepali text deliberately
  (don't expect it from an English-only corpus).
- **Licenses**: check each source's terms for (a) training and
  (b) redistributing a model trained on it. Public-domain and
  permissive sources are simplest. Record your choices in
  `MODEL_CARD.md` when you release weights.

## Sizes (see also docs/TRAINING.md)

| Purpose | Corpus tokens |
|---|---|
| Pipeline smoke test | <1M (bundled sample) |
| First real model | 100–300M |
| Serious/heavy run | 1B+ |

Tokenizer training needs far less text than pretraining — a few MB
of representative text is plenty to reach an 8k vocab (more helps
rare merges); pretraining is where the billions go.

## SFT / agent data

Chat and tool examples are JSONL conversations
(`docs/AGENT_FORMAT.md`). Aim for:

- **Format consistency**: identical tool-call spelling every time.
- **Correct tool results**: generate them by actually running your
  tools, not by asking a model to imagine them.
- **Coverage of refusal/clarification**: examples where the right
  move is *not* calling a tool, or admitting a missing tool.
- **Varied phrasing** around the same task shapes, so the model
  learns the task, not one sentence.

Synthetic generation (templated arithmetic, conversions, list
manipulation…) is very effective at this scale and fully auditable —
the bundled `data/agentic_examples.jsonl` is an example. Verify
every synthetic label programmatically before training on it.

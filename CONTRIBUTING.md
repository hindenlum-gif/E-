# Contributing to 369AI

Thanks for your interest! 369AI aims to stay what it is: a tiny,
readable, end-to-end LLM you can train on a laptop and run in a
browser. Contributions that preserve that spirit are very welcome.

## Ground rules

1. **Keep it dependency-light.** Core inference (tokenizer, NumPy
   reference, web engine) must keep working with no heavy deps.
   PyTorch is for training only.
2. **Three implementations, one spec.** The PyTorch model
   (`src/ai369/model.py`), the NumPy reference
   (`src/ai369/numpy_forward.py`) and the JS engine
   (`web/369ai.js`) implement the same math. If you change one,
   change all three and keep `node tests/js_parity.mjs` green.
3. **Parameter budget.** The canonical config should stay in the
   ~10M class. If you change the architecture, update
   `configs/369ai-10m.json`, the accounting in `src/ai369/config.py`,
   `MODEL_CARD.md`, and the README table together.
4. **No mystery data.** Don't commit large training corpora or
   checkpoints (they're gitignored). Document the source and license
   of anything you add.

## Running the tests

```bash
pip install -e ".[train]"     # or just numpy for the pure-python tests
python -m unittest discover -s tests -v

# JS parity (needs node + numpy only)
python tests/make_fixture.py --out /tmp/369ai-fixture
node tests/js_parity.mjs /tmp/369ai-fixture
```

## Style

- Python 3.10+, type hints where they help, stdlib-first.
- Docstrings should explain *why*, especially where the three
  implementations must agree.
- Commit messages: short imperative summary (`fix rope slicing in
  cache path`), with a body explaining motivation when non-trivial.

## Reporting issues

Open an issue with: what you ran (command), expected vs actual
output, and your environment (OS, Python/torch versions, CPU/GPU).
For model-quality issues, include the checkpoint's `summary.json`
and the sampling settings.

## License

By contributing you agree your work is licensed under Apache-2.0
(see `LICENSE`).

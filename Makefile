.PHONY: help test js-test tokenizer data train-smoke sft-smoke export-demo web clean

PYTHON ?= python3

help:  ## show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

test:  ## run the Python test suite
	$(PYTHON) -m unittest discover -s tests -v

js-test:  ## JS <-> python parity test (needs node)
	$(PYTHON) tests/make_fixture.py --out /tmp/369ai-fixture
	node tests/js_parity.mjs /tmp/369ai-fixture

tokenizer:  ## train the demo tokenizer on the bundled sample corpus
	$(PYTHON) scripts/train_tokenizer.py --input data/sample_corpus.txt \
		--vocab-size 1024 --out tokenizer/tokenizer.json

data:  ## tokenize the bundled sample corpus into data/bin
	$(PYTHON) scripts/prepare_data.py --input data/sample_corpus.txt \
		--tokenizer tokenizer/tokenizer.json --out data/bin

train-smoke:  ## 200-step CPU pretraining smoke run (tiny config override via env)
	$(PYTHON) scripts/train.py --config configs/369ai-10m.json --batch-size 8 \
		--seq-len 256 --max-steps 200 --device cpu --out checkpoints/smoke

export-demo:  ## export randomly-initialised demo weights (untrained) for the web UI
	$(PYTHON) scripts/export_web.py --random-demo --out web/demo-model --bits 4

web:  ## serve the repo root; open http://0.0.0.0:8000/web/
	$(PYTHON) -m http.server 8000 --bind 0.0.0.0

clean:  ## remove generated training artifacts
	rm -rf checkpoints data/bin

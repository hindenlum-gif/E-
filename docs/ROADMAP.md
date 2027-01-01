# Roadmap

369AI's promise is a *tiny, complete* LLM stack. These are the
natural next steps, roughly in order of value-for-effort:

## Near term

- [ ] **First released trained weights**: pretrain + SFT, fill in
      `MODEL_CARD.md` evaluation, ship the int4/int8 bundles with
      `trained: true` manifests.
- [ ] **Benchmark harness**: fixed generation prompts, perplexity on
      standard val sets, and tool-call accuracy (valid JSON rate,
      tool-choice accuracy, final-answer accuracy) so quality claims
      are comparable across checkpoints.
- [ ] **Data receipts**: a `data/RECIPES.md`-style log (or per-run
      JSON sidecar next to checkpoints) capturing corpus, tokenizer
      hash, hyperparameters and eval results for every release.

## Inference speed on the web

- [ ] WebAssembly kernel (or WebGPU shaders) behind the same
      `369ai-web-v1` format — pure JS stays as the universal fallback.
- [ ] Optional int4-direct matvec (skip fp32 dequant cache) for
      very-low-memory devices.
- [ ] Streaming token callbacks in the playground UI.

## Model quality at 10M

- [ ] Longer-context continued training (4k → 8k) with RoPE-scaling
      evaluation; measure degradation honestly.
- [ ] Better agent data: multi-step tasks (2–4 tool calls), error
      recovery ("tool returned an error — retry differently"),
      clarification questions.
- [ ] Preference tuning (DPO) stage after SFT, weights-only export
      unchanged.
- [ ] Distillation experiments: train 369AI to imitate a larger
      teacher's outputs on prompts you mine — often the biggest
      quality jump available at this size. *(Note: respect the
      teacher's license/terms.)*

## Ecosystem

- [ ] Hugging Face-style repo layout for released weights
      (`config.json`, tokenizer, quantized bundles) alongside the
      training code.
- [ ] Conformance test vectors for the tokenizer (golden encodings)
      so third-party ports can verify themselves.

## Explicit non-goals

- Becoming a frontier-scale model (that's what the big labs are for;
  369AI exists to be the opposite: small enough to fully own).
- Bundling third-party training corpora in this repo (licensing and
  size); recipes and pointers instead.
- Phone-home anything. No telemetry, ever.

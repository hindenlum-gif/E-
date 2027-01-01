# Running 369AI on the web

## Serving

Serve the **repository root** (not the `web/` folder) so the page can
reach `tokenizer/tokenizer.json`:

```bash
python3 -m http.server 8000 --bind 0.0.0.0
# open http://localhost:8000/web/
```

Any static host works the same way (the page, `369ai.js`, tokenizer
JSON and the demo-model bundle are all static files). The page also
accepts locally-selected export files, which is handy for private
checkpoints you don't want to host.

## The `369ai-web-v1` format

Export (`scripts/export_web.py`) writes two files:

- `weights.json` — manifest: model config, `quant_bits`, and one
  entry per tensor `{name, shape, dtype, offset, nbytes}` plus, for
  quantized matrices, `{rows, scale_offset, scale_nbytes}` pointing
  at per-row fp32 scales inside the same file.
- `weights.bin` — raw bytes: tensor payloads and scale blocks,
  little-endian, in canonical tensor order
  (`ai369.config.canonical_tensor_specs`).

Quantization (symmetric, per output row):

| bits | Scheme | Canonical model size |
|---|---|---|
| 32 | raw fp32 (parity tests) | ≈39 MB |
| 8 | round(w/scale) ∈ [-127,127], scale = max\|w\|/127 | ≈10 MB |
| 4 | round(w/scale) ∈ [-7,7], stored as nibble q+8, low-nibble-first, scale = max\|w\|/7 | ≈5 MB |

1-D norm weights are always stored fp32. The LM head is not stored —
embeddings are tied, so `token_embedding.weight` serves both roles,
which the JS engine mirrors.

## The JS engine (`web/369ai.js`)

Dependency-free, framework-free. Two classes:

- `Tokenizer369` — byte-level BPE, bit-identical encoding to Python
  (verified by `tests/js_parity.mjs`).
- `Model369AI` — forward pass with KV cache. Tensors are dequantized
  lazily to `Float32Array` and cached (a full fp32 working set is
  ~39 MB — fine on desktop/mobile browsers). Pass
  `{cacheDequant:false}` to re-dequantize on the fly and trade speed
  for memory on tiny devices.

API sketch:

```js
const tok = await Tokenizer369.load("../tokenizer/tokenizer.json");
const model = await Model369AI.load("demo-model/weights.json");
const ids = tok.encode("<|user|>\nHello<|endoftext|>\n<|assistant|>\n");
const out = model.generate(ids, 100,
  { temperature: 0.8, topP: 0.95, eosTokenId: tok.eosTokenId });
console.log(tok.decode(out));
```

Generation is single-threaded JavaScript: expect tens of tokens/sec
on a laptop for the full model (prompt prefill is token-by-token).
That is the deliberate trade for zero build steps and universal
compatibility. WebGPU/WASM kernels are the natural next step
(see `docs/ROADMAP.md`) and can reuse this exact file format.

## Verifying your export

```bash
python tests/make_fixture.py --out /tmp/369ai-fixture
node tests/js_parity.mjs /tmp/369ai-fixture
```

Checks tokenizer parity and that JS logits match the NumPy reference
(fp32 exactly, int8 within quantization tolerance).

## Privacy note

Inference happens in the tab. Prompts never leave the device, and
there is no telemetry in the shipped page.

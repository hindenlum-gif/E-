// JS <-> NumPy parity test for 369AI (see tests/make_fixture.py).
//
//   python tests/make_fixture.py --out /tmp/369ai-fixture
//   node tests/js_parity.mjs /tmp/369ai-fixture [tolerance]
//
// Checks, in Node (same code that runs in the browser):
//   * tokenizer encode/decode matches the Python tokenizer exactly
//   * fp32-export logits match the NumPy reference logits
//   * int8-export logits are within quantization tolerance
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const { Tokenizer369, Model369AI } = require("../web/369ai.js");

const dir = process.argv[2] || "/tmp/369ai-fixture";
const tolFp32 = parseFloat(process.argv[3] || "1e-3");
const tolInt8 = 0.08;

let failures = 0;
const check = (ok, label, detail = "") => {
  console.log(`${ok ? "PASS" : "FAIL"}  ${label} ${detail}`);
  if (!ok) failures++;
};

const expected = JSON.parse(readFileSync(`${dir}/expected.json`, "utf8"));
const tokData = JSON.parse(readFileSync(`${dir}/tokenizer.json`, "utf8"));
const tok = new Tokenizer369(tokData);
check(tok.vocabSize === tokData.vocab_size, "tokenizer vocab size",
      `(${tok.vocabSize} vs ${tokData.vocab_size})`);

expected.texts.forEach((text, i) => {
  const ids = tok.encode(text);
  const want = expected.encodings[String(i)];
  check(JSON.stringify(ids) === JSON.stringify(want),
        `tokenizer encode #${i}`, JSON.stringify(ids) === JSON.stringify(want) ? "" : `got ${ids} want ${want}`);
  check(tok.decode(ids) === text, `tokenizer round-trip #${i}`);
});

function loadExport(sub) {
  const manifest = JSON.parse(readFileSync(`${dir}/${sub}/weights.json`, "utf8"));
  const buffer = readFileSync(`${dir}/${sub}/weights.bin`);
  const ab = buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength);
  return Model369AI.fromFiles(manifest, ab);
}

function maxDiff(model, ids, want) {
  const got = model.logitsForSequence(ids);
  let m = 0;
  for (let t = 0; t < want.length; t++)
    for (let v = 0; v < want[t].length; v++)
      m = Math.max(m, Math.abs(got[t][v] - want[t][v]));
  return m;
}

const ids0 = expected.logits.seq0_ids;
const want0 = expected.logits.seq0;

const fp32 = loadExport("fp32");
const d32 = maxDiff(fp32, ids0, want0);
check(d32 <= tolFp32, "fp32 logits vs NumPy", `(max diff ${d32.toExponential(2)}, tol ${tolFp32})`);

const greed32 = fp32.generate(ids0, 5, { temperature: 0 });
check(greed32.length === ids0.length + 5, "fp32 greedy generate length", `(${greed32.length})`);

try {
  const int8 = loadExport("int8");
  const d8 = maxDiff(int8, ids0, want0);
  check(d8 <= tolInt8, "int8 logits vs NumPy (quant tolerance)",
        `(max diff ${d8.toFixed(4)}, tol ${tolInt8})`);
} catch (e) {
  check(false, "int8 export load", String(e));
}

if (failures) { console.error(`\n${failures} failure(s)`); process.exit(1); }
console.log("\nAll JS parity checks passed.");

/* 369AI playground app (browser). Engine lives in 369ai.js. */
"use strict";

const $ = (id) => document.getElementById(id);
const state = { tokenizer: null, model: null };

function setStatus(kind, msg) {
  const el = $("modelStatus");
  el.className = "status " + kind;
  el.textContent = msg;
}

/* ---------------- safe calculator (recursive descent, no eval) ------ */
function calcEval(expr) {
  const tokens = [];
  let i = 0;
  while (i < expr.length) {
    const ch = expr[i];
    if (ch === " " || ch === "\t") { i++; continue; }
    if (/[0-9.]/.test(ch)) {
      let j = i;
      while (j < expr.length && /[0-9.]/.test(expr[j])) j++;
      const num = Number(expr.slice(i, j));
      if (!Number.isFinite(num)) throw new Error("bad number");
      tokens.push({ t: "num", v: num }); i = j; continue;
    }
    if (/[A-Za-z_]/.test(ch)) {
      let j = i;
      while (j < expr.length && /[A-Za-z0-9_]/.test(expr[j])) j++;
      tokens.push({ t: "name", v: expr.slice(i, j) }); i = j; continue;
    }
    if (expr.startsWith("**", i)) { tokens.push({ t: "op", v: "**" }); i += 2; continue; }
    if ("+-*/%(),".includes(ch)) { tokens.push({ t: "op", v: ch }); i++; continue; }
    throw new Error("unsupported character: " + ch);
  }
  let p = 0;
  const peek = () => tokens[p];
  const eat = (v) => { if (tokens[p] && tokens[p].v === v) { p++; return true; } return false; };
  function parseExpr() {
    let v = parseTerm();
    while (peek() && (peek().v === "+" || peek().v === "-")) {
      const op = tokens[p++].v; const r = parseTerm();
      v = op === "+" ? v + r : v - r;
    }
    return v;
  }
  function parseTerm() {
    let v = parseFactor();
    while (peek() && ["*", "/", "%"].includes(peek().v)) {
      const op = tokens[p++].v; const r = parseFactor();
      v = op === "*" ? v * r : op === "/" ? v / r : v % r;
    }
    return v;
  }
  function parseFactor() {
    if (eat("-")) return -parseFactor();
    if (eat("+")) return parseFactor();
    let v = parsePrimary();
    if (peek() && peek().v === "**") { p++; v = Math.pow(v, parseFactor()); }
    return v;
  }
  function parsePrimary() {
    const tok = tokens[p];
    if (!tok) throw new Error("unexpected end of expression");
    if (tok.t === "num") { p++; return tok.v; }
    if (tok.v === "(") { p++; const v = parseExpr(); if (!eat(")")) throw new Error("missing )"); return v; }
    if (tok.t === "name") {
      const fn = tok.v; p++;
      if (!eat("(")) throw new Error("unknown name: " + fn);
      const args = [];
      if (!eat(")")) {
        args.push(parseExpr());
        while (eat(",")) args.push(parseExpr());
        if (!eat(")")) throw new Error("missing )");
      }
      const fns = { sqrt: Math.sqrt, abs: Math.abs, min: Math.min, max: Math.max, round: Math.round };
      if (!(fn in fns)) throw new Error("function not allowed: " + fn);
      return fns[fn](...args);
    }
    throw new Error("unexpected token: " + tok.v);
  }
  const value = parseExpr();
  if (p !== tokens.length) throw new Error("trailing characters in expression");
  return value;
}

function parseToolCall(text) {
  const m = /<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/.exec(text || "");
  if (!m) return null;
  try {
    const obj = JSON.parse(m[1]);
    if (obj && typeof obj.name === "string") {
      return { name: obj.name, arguments: (obj.arguments && typeof obj.arguments === "object") ? obj.arguments : {} };
    }
  } catch (_) { /* malformed JSON: not a usable call */ }
  return null;
}

/* ---------------- tokenizer ---------------------------------------- */
async function loadTokenizer(url) {
  state.tokenizer = await Tokenizer369.load(url);
  $("tokBadge").textContent = `vocab ${state.tokenizer.vocabSize.toLocaleString()}`;
  $("tokBadge").className = "badge ok";
  tokenizeDemo();
}

function tokenizeDemo() {
  const tok = state.tokenizer;
  if (!tok) return;
  const text = $("tokText").value;
  const ids = tok.encode(text);
  const bytes = new TextEncoder().encode(text).length;
  $("tokInfo").textContent = `${ids.length} tokens · ${bytes} UTF-8 bytes · ` +
    `${ids.length ? (bytes / ids.length).toFixed(2) : "—"} bytes/token`;
  $("tokIds").innerHTML = ids.slice(0, 300)
    .map((id) => `<span>${id}</span>`).join("") +
    (ids.length > 300 ? `<span>… +${ids.length - 300}</span>` : "");
}

/* ---------------- model loading ------------------------------------- */
function onModelLoaded(model, label, loadMs) {
  state.model = model;
  const cfg = model.cfg;
  const params = model.manifest.total_params || 0;
  $("statParams").textContent = params ? params.toLocaleString() : "—";
  $("statSize").textContent = model.manifest.file_size_bytes
    ? (model.manifest.file_size_bytes / 1e6).toFixed(1) + " MB" : "—";
  $("statTime").textContent = Math.round(loadMs) + " ms";
  const trained = model.manifest.trained;
  const badge = trained
    ? '<span class="badge ok">TRAINED</span>' : '<span class="badge warn">UNTRAINED DEMO</span>';
  setStatus(trained ? "ok" : "warn",
    `${label}: ${cfg.name || "369AI"} · ${model.manifest.quant_bits}-bit · ` +
    `${params.toLocaleString()} params loaded in ${Math.round(loadMs)} ms.` +
    (cfg.vocab_size !== 8192
      ? ` (demo bundle vocab ${cfg.vocab_size.toLocaleString()}; canonical training config is 8,192)`
      : ""));
  $("modelStatus").innerHTML += " " + badge;
  $("generateBtn").disabled = false;
  $("genInfo").textContent = "ready — generation runs locally in this tab";
}

async function loadDemo() {
  const t0 = performance.now();
  setStatus("warn", "Loading demo model (≈5 MB int4)…");
  try {
    if (!state.tokenizer) await loadTokenizer("../tokenizer/tokenizer.json");
    const model = await Model369AI.load("demo-model/weights.json");
    // If the demo bundle ships its own tokenizer reference, prefer vocab match:
    onModelLoaded(model, "Built-in demo", performance.now() - t0);
  } catch (e) {
    setStatus("err", `Could not load the built-in demo (${e.message}). ` +
      `Serve the repo root (python3 -m http.server 8000 --bind 0.0.0.0) and open /web/, ` +
      `or export weights first: scripts/export_web.py --random-demo`);
  }
}

async function loadFromFiles() {
  const mf = $("manifestFile").files[0], bf = $("binFile").files[0], tf = $("tokenizerFile").files[0];
  if (!mf || !bf) return;
  const t0 = performance.now();
  try {
    if (tf) {
      state.tokenizer = Tokenizer369.fromJSON(JSON.parse(await tf.text()));
      $("tokBadge").textContent = `vocab ${state.tokenizer.vocabSize.toLocaleString()}`;
      tokenizeDemo();
    }
    if (!state.tokenizer) await loadTokenizer("../tokenizer/tokenizer.json");
    const manifest = JSON.parse(await mf.text());
    const buffer = await bf.arrayBuffer();
    const model = Model369AI.fromFiles(manifest, buffer);
    if (state.tokenizer.vocabSize !== model.cfg.vocab_size) {
      setStatus("err", `Tokenizer vocab (${state.tokenizer.vocabSize}) does not match the ` +
        `model config vocab (${model.cfg.vocab_size}). Load the matching tokenizer.json.`);
      return;
    }
    onModelLoaded(model, mf.name, performance.now() - t0);
  } catch (e) {
    setStatus("err", "Failed to load files: " + e.message);
  }
}

/* ---------------- generation ---------------------------------------- */
function chatPrompt(userText) {
  return "<|system|>\nYou are 369AI, a small helpful assistant. Answer concisely. " +
    "When a tool would help, emit exactly one tool call as " +
    '<tool_call>{"name": "<tool>", "arguments": {...}}</tool_call>' +
    "<|endoftext|>\n<|user|>\n" + userText + "<|endoftext|>\n<|assistant|>\n";
}

function runGenerate() {
  const model = state.model, tok = state.tokenizer;
  if (!model || !tok) return;
  const mode = $("modeSel").value;
  const userText = $("promptTxt").value;
  const temperature = parseFloat($("tempRange").value);
  const topP = parseFloat($("topP").value);
  const maxNew = Math.max(1, Math.min(512, parseInt($("maxTokens").value || "80", 10)));
  const eos = tok.eosTokenId;
  const btn = $("generateBtn");
  btn.disabled = true;
  $("genInfo").textContent = "generating in this tab (single-threaded JS)…";
  $("output").textContent = "…";
  // let the UI paint before the blocking forward passes
  setTimeout(() => {
    const t0 = performance.now();
    let generated = 0;
    try {
      let prompt = mode === "completion" ? userText : chatPrompt(userText);
      let transcript = "";
      let finalText = "";
      const maxSteps = mode === "agent" ? 3 : 1;
      for (let step = 0; step < maxSteps; step++) {
        const ids = tok.encode(prompt);
        const out = model.generate(ids, maxNew, { temperature, topP, eosTokenId: eos });
        generated += out.length - ids.length;
        const continuation = tok.decode(out.slice(ids.length)).split("<|endoftext|>")[0];
        if (mode !== "agent") { finalText = continuation; break; }
        const call = parseToolCall(continuation);
        if (!call) { finalText = continuation; break; }
        let result;
        try {
          if (call.name !== "calculator") throw new Error("unknown tool " + call.name);
          result = calcEval(String(call.arguments.expression || ""));
        } catch (e) {
          result = { error: String(e.message || e) };
        }
        transcript += `[tool] ${call.name}(${JSON.stringify(call.arguments)}) -> ${JSON.stringify(result)}\n`;
        prompt += continuation.split("<|endoftext|>")[0] + "<|endoftext|>\n" +
          "<|tool_result|>\n" + JSON.stringify({ name: call.name, result }) +
          "<|endoftext|>\n<|assistant|>\n";
        finalText = "";
      }
      const secs = (performance.now() - t0) / 1000;
      $("output").textContent = (transcript + finalText).trim() || "(model produced no text)";
      $("statSpeed").textContent = generated && secs > 0
        ? (generated / secs).toFixed(1) + " tok/s" : "—";
      $("genInfo").textContent = `${generated} tokens in ${secs.toFixed(1)}s` +
        (mode === "agent" ? " (agent mode: tool calls execute locally)" : "");
    } catch (e) {
      $("output").textContent = "Error: " + e.message;
      $("genInfo").textContent = "generation failed — see output";
    }
    btn.disabled = false;
  }, 30);
}

/* ---------------- wiring -------------------------------------------- */
function refreshFileButton() {
  $("loadFilesBtn").disabled = !($("manifestFile").files.length && $("binFile").files.length);
}

for (const id of ["manifestFile", "binFile"]) $(id).addEventListener("change", refreshFileButton);
$("loadDemoBtn").addEventListener("click", loadDemo);
$("loadFilesBtn").addEventListener("click", loadFromFiles);
$("generateBtn").addEventListener("click", runGenerate);
$("tokBtn").addEventListener("click", tokenizeDemo);
$("tokText").addEventListener("input", tokenizeDemo);
$("tempRange").addEventListener("input", (e) => { $("tempVal").textContent = e.target.value; });

(async () => {
  try {
    await loadTokenizer("../tokenizer/tokenizer.json");
  } catch (e) {
    $("tokBadge").textContent = "tokenizer not found";
    $("tokBadge").className = "badge warn";
    $("tokInfo").textContent = "Serve the repo root, or export tokenizer/tokenizer.json — " +
      "then reload. (Tokenize button needs the tokenizer file.)";
  }
})();

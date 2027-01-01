/* 369AI simple chat UI. Engine lives in 369ai.js (pure JS, no deps).
 *
 * The model + tokenizer are fetched from the same static folder and
 * run locally in the tab. Nothing is sent to a server.
 */
"use strict";

const $ = (id) => document.getElementById(id);
const state = {
  tokenizer: null,
  model: null,
  history: [],          // [{role:"user"|"assistant", content}] visible turns
  busy: false,
};

/* ---------- safe calculator (recursive descent, no eval) ---------- */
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
  } catch (_) { /* malformed JSON */ }
  return null;
}

/* ---------- transcript UI ---------- */
function addBubble(role, text) {
  const wrap = document.createElement("div");
  wrap.className = "rowline " + role;
  const who = document.createElement("div");
  who.className = "who";
  who.textContent = role === "user" ? "You" : "369AI";
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  wrap.appendChild(who);
  wrap.appendChild(bubble);
  $("transcript").appendChild(wrap);
  scrollDown();
  return bubble;
}

function addToolChip(text) {
  const el = document.createElement("div");
  el.className = "toolchip";
  el.textContent = text;
  $("transcript").appendChild(el);
  scrollDown();
}

function scrollDown() {
  const t = $("transcript");
  t.scrollTop = t.scrollHeight;
}

const SUGGESTIONS = [
  "Hello! Who are you?",
  "What is the capital of Nepal?",
  "What is 137 * 29?",
  "Explain photosynthesis simply.",
  "How do you say \"thank you\" in Nepali?",
  "What is the largest planet?",
];

function showWelcome() {
  addBubble("assistant",
    "Namaste! I am 369AI, a small language model that runs entirely in your browser.\n" +
    "I was trained on about 10 million tokens of basics — simple English, facts, arithmetic and beginner code. " +
    "Ask me something:");
  const chips = document.createElement("div");
  chips.className = "chips";
  for (const s of SUGGESTIONS) {
    const b = document.createElement("button");
    b.className = "chip";
    b.type = "button";
    b.textContent = s;
    b.addEventListener("click", () => sendMessage(s));
    chips.appendChild(b);
  }
  $("transcript").appendChild(chips);
  scrollDown();
}

/* ---------- prompt building (matches training format) ---------- */
function buildPrompt(messages) {
  let out = "";
  for (const m of messages) {
    out += `<|${m.role}|>\n${m.content}<|endoftext|>\n`;
  }
  // End at the marker with no trailing newline: in training data the
  // newline merges with the reply's first word (BPE boundary), and a
  // standalone "\n" token here degrades generation. See agent.py.
  out += "<|assistant|>";
  return out;
}

/* If the model starts a tool call it cannot finish/parse, never show the
   raw markup — cut the reply at the "<tool_call>" marker. */
function stripToolLeak(text) {
  const i = (text || "").indexOf("<tool_call>");
  return i >= 0 ? text.slice(0, i) : text;
}

/* ---------- generation ---------- */
function generateTurn(promptMessages, maxNewTokens, temperature) {
  const tok = state.tokenizer, model = state.model;
  const useAgent = $("agentToggle").checked;
  let messages = promptMessages.slice();
  let generatedTotal = 0;
  let finalText = "";
  const maxSteps = useAgent ? 3 : 1;
  for (let step = 0; step < maxSteps; step++) {
    const prompt = buildPrompt(messages);
    const ids = tok.encode(prompt);
    const out = model.generate(ids, maxNewTokens, {
      temperature, topP: 0.95, eosTokenId: tok.eosTokenId,
    });
    generatedTotal += out.length - ids.length;
    const continuation = tok.decode(out.slice(ids.length)).split("<|endoftext|>")[0];
    if (!useAgent) { finalText = stripToolLeak(continuation); break; }
    const call = parseToolCall(continuation);
    if (!call) { finalText = stripToolLeak(continuation); break; }
    let result;
    try {
      if (call.name !== "calculator") throw new Error("unknown tool " + call.name);
      result = calcEval(String(call.arguments.expression || ""));
      if (typeof result === "number" && Number.isInteger(result)) result = result;
    } catch (e) {
      result = { error: String(e.message || e) };
    }
    addToolChip(`tool · ${call.name}(${JSON.stringify(call.arguments)}) → ${JSON.stringify(result)}`);
    messages.push({ role: "assistant", content: continuation.trim() });
    messages.push({ role: "tool_result", content: JSON.stringify({ name: call.name, result }) });
  }
  return { text: finalText.trim(), generated: generatedTotal };
}

function sendMessage(text) {
  const clean = (text || "").trim();
  if (!clean || state.busy || !state.model) return;
  state.busy = true;
  $("sendBtn").disabled = true;
  $("input").value = "";
  addBubble("user", clean);
  state.history.push({ role: "user", content: clean });
  const thinking = addBubble("assistant", "thinking…");
  thinking.className = "bubble thinking";
  const temperature = parseFloat($("tempRange").value);
  const t0 = performance.now();
  // yield so the "thinking" bubble paints before the blocking forward passes
  setTimeout(() => {
    try {
      // Send ONLY the latest user message. The current checkpoint was
      // SFT-trained almost entirely single-turn, so with history in the
      // prompt it parrots the previous assistant answer verbatim
      // (verified in Node at every temperature). Multi-turn SFT (v3)
      // removes this limitation; then restore history context here.
      const ctx = state.history.slice(-1);
      const { text, generated } = generateTurn(ctx, 160, temperature);
      const final = text || "(The model did not produce text — try rephrasing your question.)";
      thinking.textContent = final;
      thinking.className = "bubble";
      state.history.push({ role: "assistant", content: final });
      const secs = (performance.now() - t0) / 1000;
      $("genInfo").textContent = generated ? `${generated} tokens · ${secs.toFixed(1)}s (local)` : "";
    } catch (e) {
      thinking.textContent = "Error: " + e.message;
      thinking.className = "bubble";
    }
    state.busy = false;
    $("sendBtn").disabled = false;
    $("input").focus();
    scrollDown();
  }, 40);
}

/* ---------- model loading ---------- */
function setPill(kind, text) {
  const el = $("statusPill");
  el.className = "pill " + kind;
  el.textContent = text;
}

async function loadTokenizer() {
  const candidates = ["tokenizer.json", "../tokenizer/tokenizer.json"];
  let lastErr = null;
  for (const url of candidates) {
    try {
      state.tokenizer = await Tokenizer369.load(url);
      return;
    } catch (e) { lastErr = e; }
  }
  throw lastErr || new Error("tokenizer not found");
}

async function init() {
  showWelcome();
  try {
    setPill("loading", "loading tokenizer…");
    await loadTokenizer();
    setPill("loading", "loading model (~5 MB)…");
    state.model = await Model369AI.load("demo-model/weights.json");
    const m = state.model.manifest;
    if (state.tokenizer.vocabSize !== state.model.cfg.vocab_size) {
      throw new Error(`tokenizer vocab (${state.tokenizer.vocabSize}) != model vocab (${state.model.cfg.vocab_size})`);
    }
    if (m.file_size_bytes) $("modelSize").textContent = (m.file_size_bytes / 1e6).toFixed(1) + " MB";
    setPill("ready", m.trained ? "● ready — trained basics model" : "● ready — demo model");
    $("input").disabled = false;
    $("sendBtn").disabled = false;
    $("input").focus();
  } catch (e) {
    setPill("error", "model failed to load");
    addBubble("assistant",
      "The model could not be loaded (" + e.message + ").\n" +
      "This page must be served over http(s) (not opened as a file) so the browser can fetch the model files. " +
      "Try the live deployment, or run: python3 -m http.server 8000 --bind 0.0.0.0");
  }
}

/* ---------- wiring ---------- */
$("sendBtn").addEventListener("click", () => sendMessage($("input").value));
$("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendMessage($("input").value);
  }
});
$("tempRange").addEventListener("input", (e) => {
  $("tempVal").textContent = parseFloat(e.target.value).toFixed(2);
});

init();

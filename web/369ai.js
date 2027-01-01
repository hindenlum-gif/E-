/*
 * 369AI browser engine -- pure JavaScript, zero dependencies.
 *
 * Implements, in the browser:
 *   1. ByteTokenizer369 -- byte-level BPE identical to the Python
 *      tokenizer in src/ai369/tokenizer.py (same pre-tokenizer rules,
 *      same merge-by-rank algorithm, same special tokens).
 *   2. Model369AI -- the transformer forward pass with a KV cache,
 *      reading the 369ai-web-v1 quantized format (int4/int8/fp32)
 *      produced by scripts/export_web.py.
 *
 * The canonical 369AI-10M int4 bundle is ~5 MB: it loads over any
 * connection and then runs fully offline, on CPU, in this tab.
 * No server, no GPU, no API key.
 *
 * Usage:
 *   const tok = await Tokenizer369.load("tokenizer/tokenizer.json");
 *   const model = await Model369AI.load("demo-model/weights.json");
 *   const ids = tok.encode("<|user|>\nHello<|endoftext|>\n<|assistant|>\n");
 *   const out = model.generate(ids, 100, {temperature: 0.8, topP: 0.95});
 *   console.log(tok.decode(out));
 */
"use strict";

/* ------------------------------------------------------------------ */
/* Tokenizer                                                           */
/* ------------------------------------------------------------------ */

function charClass369(ch) {
  if (ch === "_") return "L";
  if (/^\s$/u.test(ch)) return "S";
  if (/^[\p{L}\p{M}]/u.test(ch)) return "L";
  if (/^\p{N}/u.test(ch)) return "N";
  return "P";
}

const MAX_RUN_369 = 128;

/** Mirror of ai369.tokenizer.pretokenize -- keep the two in sync. */
function pretokenize369(text) {
  const chars = Array.from(text);
  const classes = chars.map(charClass369);
  const out = [];
  let i = 0;
  const n = chars.length;
  while (i < n) {
    const cls = classes[i];
    if (cls === "S") {
      let j = i;
      while (j < n && classes[j] === "S") j++;
      if (j - i === 1 && j < n) { i = j; continue; }
      out.push(chars.slice(i, j).join(""));
      i = j;
      continue;
    }
    const start = (i > 0 && classes[i - 1] === "S" &&
      (i - 1 === 0 || classes[i - 2] !== "S")) ? i - 1 : i;
    if (cls === "N") {
      let j = i;
      while (j < n && classes[j] === "N" && j - i < 3) j++;
      out.push(chars.slice(start, j).join(""));
      i = j;
      continue;
    }
    let j = i;
    while (j < n && classes[j] === cls && j - i < MAX_RUN_369) j++;
    out.push(chars.slice(start, j).join(""));
    i = j;
  }
  return out;
}

class Tokenizer369 {
  constructor(data) {
    this.specials = data.specials.slice();
    this.merges = data.merges.map(([a, b]) => [a | 0, b | 0]);
    this.specialToId = new Map(this.specials.map((s, i) => [s, 256 + i]));
    this.mergeRank = new Map(this.merges.map(([a, b], r) => [a * 1000000 + b, r]));
    this.tokenBytes = [];
    const enc = new TextEncoder();
    for (let i = 0; i < 256; i++) this.tokenBytes.push(new Uint8Array([i]));
    for (const s of this.specials) this.tokenBytes.push(enc.encode(s));
    for (const [a, b] of this.merges) {
      const left = this.tokenBytes[a], right = this.tokenBytes[b];
      const joined = new Uint8Array(left.length + right.length);
      joined.set(left, 0);
      joined.set(right, left.length);
      this.tokenBytes.push(joined);
    }
    this.vocabSize = this.tokenBytes.length;
    this.eosTokenId = this.specialToId.get("<|endoftext|>");
    this.padTokenId = this.specialToId.get("<|pad|>");
  }

  static async load(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`tokenizer fetch failed: ${res.status} ${url}`);
    return new Tokenizer369(await res.json());
  }

  static fromJSON(data) { return new Tokenizer369(data); }

  _bpeBytes(bytes) {
    let tokens = Array.from(bytes);
    if (tokens.length < 2) return tokens;
    const base = 256 + this.specials.length;
    while (tokens.length >= 2) {
      let bestPair = null, bestRank = Infinity;
      for (let i = 0; i + 1 < tokens.length; i++) {
        const rank = this.mergeRank.get(tokens[i] * 1000000 + tokens[i + 1]);
        if (rank !== undefined && rank < bestRank) { bestRank = rank; bestPair = [tokens[i], tokens[i + 1]]; }
      }
      if (bestPair === null) break;
      const newId = base + bestRank;
      const merged = [];
      for (let i = 0; i < tokens.length;) {
        if (i + 1 < tokens.length && tokens[i] === bestPair[0] && tokens[i + 1] === bestPair[1]) {
          merged.push(newId); i += 2;
        } else { merged.push(tokens[i]); i += 1; }
      }
      tokens = merged;
    }
    return tokens;
  }

  encode(text, allowedSpecial = true) {
    const ids = [];
    if (!text) return ids;
    const encoder = new TextEncoder();
    let pos = 0;
    const n = text.length;
    while (pos < n) {
      let hitPos = -1, hitSp = null;
      if (allowedSpecial) {
        for (const sp of this.specials) {
          const idx = text.indexOf(sp, pos);
          if (idx !== -1 && (hitPos === -1 || idx < hitPos)) { hitPos = idx; hitSp = sp; }
        }
      }
      const segEnd = hitPos === -1 ? n : hitPos;
      if (segEnd > pos) {
        for (const pre of pretokenize369(text.slice(pos, segEnd))) {
          ids.push(...this._bpeBytes(encoder.encode(pre)));
        }
      }
      if (hitSp === null) break;
      ids.push(this.specialToId.get(hitSp));
      pos = hitPos + hitSp.length;
    }
    return ids;
  }

  decode(ids) {
    let total = 0;
    const chunks = [];
    for (const id of ids) {
      const b = this.tokenBytes[id | 0];
      if (b) { chunks.push(b); total += b.length; }
    }
    const all = new Uint8Array(total);
    let off = 0;
    for (const b of chunks) { all.set(b, off); off += b.length; }
    return new TextDecoder("utf-8").decode(all);
  }
}

/* ------------------------------------------------------------------ */
/* Model                                                               */
/* ------------------------------------------------------------------ */

function silu369(x) {
  // exp(+large) -> Infinity -> x/Infinity = 0 (correct limit);
  // exp(-large) -> 0 -> x/1 = x. No overflow branch needed.
  return x / (1 + Math.exp(-x));
}

class Model369AI {
  constructor(manifest, buffer, opts = {}) {
    this.manifest = manifest;
    this.cfg = manifest.config;
    this.buffer = buffer;
    this.bytes = new Uint8Array(buffer);
    this.f32View = new Float32Array(buffer);
    this.tensors = new Map(manifest.tensors.map(t => [t.name, t]));
    this.cacheDequant = opts.cacheDequant !== false;
    this._dequantCache = new Map();
    const cfg = this.cfg;
    this.headDim = cfg.d_model / cfg.n_head;
    this.kvDim = cfg.n_kv_head * this.headDim;
    this.groupSize = cfg.n_head / cfg.n_kv_head;
    // RoPE tables: cos/sin per position, per half-head slot
    const half = this.headDim / 2;
    this.ropeCos = new Float32Array(cfg.max_seq_len * half);
    this.ropeSin = new Float32Array(cfg.max_seq_len * half);
    for (let p = 0; p < cfg.max_seq_len; p++) {
      for (let i = 0; i < half; i++) {
        const freq = Math.pow(cfg.rope_theta, -(2 * i) / this.headDim);
        const ang = p * freq;
        this.ropeCos[p * half + i] = Math.cos(ang);
        this.ropeSin[p * half + i] = Math.sin(ang);
      }
    }
    this.reset();
  }

  static async load(manifestUrl, opts = {}) {
    const mres = await fetch(manifestUrl);
    if (!mres.ok) throw new Error(`manifest fetch failed: ${mres.status} ${manifestUrl}`);
    const manifest = await mres.json();
    const binUrl = manifestUrl.replace(/[^/]*$/, "") + "weights.bin";
    const bres = await fetch(binUrl);
    if (!bres.ok) throw new Error(`weights fetch failed: ${bres.status} ${binUrl}`);
    const buffer = await bres.arrayBuffer();
    return new Model369AI(manifest, buffer, opts);
  }

  static fromFiles(manifest, buffer, opts = {}) {
    return new Model369AI(manifest, buffer, opts);
  }

  /* Dequantize a whole tensor to Float32Array (cached by default).

     A full fp32 working set for 369AI-10M is ~39 MB; caching makes
     repeated decoding fast. Pass {cacheDequant:false} on very small
     devices to trade speed for ~5-10 MB peak memory instead. */
  _f32Slice(byteOffset, count) {
    // Float32Array views require 4-byte alignment; fall back to a copy
    // for (hypothetical) unaligned offsets in older exports.
    if (byteOffset % 4 === 0) return this.f32View.subarray(byteOffset / 4, byteOffset / 4 + count);
    return new Float32Array(this.buffer.slice(byteOffset, byteOffset + count * 4));
  }

  tensor(name) {
    if (this.cacheDequant && this._dequantCache.has(name)) return this._dequantCache.get(name);
    const t = this.tensors.get(name);
    if (!t) throw new Error("unknown tensor " + name);
    const [rows, cols] = t.shape.length === 2 ? t.shape : [1, t.shape[0]];
    const count = rows * cols;
    const out = new Float32Array(count);
    if (t.dtype === "fp32") {
      out.set(this._f32Slice(t.offset, count));
    } else if (t.dtype === "int8") {
      const scales = this._f32Slice(t.scale_offset, rows);
      const base = t.offset;
      for (let r = 0; r < rows; r++) {
        const s = scales[r], rowOff = base + r * cols;
        for (let c = 0; c < cols; c++) out[r * cols + c] = this.bytes[rowOff + c] * s;
      }
      // note: int8 stored via Uint8Array view of signed bytes --
      // values were written as two's complement, so fix sign below.
      for (let r = 0; r < rows; r++) {
        const s = scales[r], rowOff = base + r * cols;
        const signed = new Int8Array(this.buffer, rowOff, cols);
        for (let c = 0; c < cols; c++) out[r * cols + c] = signed[c] * s;
      }
    } else if (t.dtype === "int4") {
      const scales = this._f32Slice(t.scale_offset, rows);
      const base = t.offset;
      for (let i = 0; i < count; i++) {
        const byte = this.bytes[base + (i >> 1)];
        const nib = (i & 1) === 0 ? (byte & 0x0f) : ((byte >> 4) & 0x0f);
        out[i] = (nib - 8) * scales[(i / cols) | 0];
      }
    } else {
      throw new Error("unknown dtype " + t.dtype);
    }
    if (this.cacheDequant) this._dequantCache.set(name, out);
    return out;
  }

  _matvec(name, x, out, outOff, rows, cols) {
    const w = this.tensor(name);
    for (let r = 0; r < rows; r++) {
      let acc = 0;
      const base = r * cols;
      for (let c = 0; c < cols; c++) acc += w[base + c] * x[c];
      out[outOff + r] = acc;
    }
  }

  _rmsnorm(x, wName, out, dim) {
    const w = this.tensor(wName);
    let ss = 0;
    for (let i = 0; i < dim; i++) ss += x[i] * x[i];
    const inv = 1 / Math.sqrt(ss / dim + this.cfg.norm_eps);
    for (let i = 0; i < dim; i++) out[i] = x[i] * inv * w[i];
  }

  reset() {
    const cfg = this.cfg;
    this.pos = 0;
    this.kCache = [];
    this.vCache = [];
    for (let l = 0; l < cfg.n_layer; l++) {
      this.kCache.push(new Float32Array(cfg.max_seq_len * this.kvDim));
      this.vCache.push(new Float32Array(cfg.max_seq_len * this.kvDim));
    }
  }

  /** Advance one token; returns logits for the next token. */
  step(tokenId) {
    const cfg = this.cfg, d = cfg.d_model, hd = this.headDim;
    if (this.pos >= cfg.max_seq_len) throw new Error("context length exceeded");
    const pos = this.pos, half = hd / 2;
    const emb = this.tensor("token_embedding.weight");
    const x = new Float32Array(d);
    x.set(emb.subarray(tokenId * d, tokenId * d + d));
    const h = new Float32Array(d);
    const q = new Float32Array(d), k = new Float32Array(this.kvDim);
    const v = new Float32Array(this.kvDim);
    const attnOut = new Float32Array(d);
    const mlpH = new Float32Array(cfg.ffn_dim);
    const cosBase = pos * half;
    const scale = 1 / Math.sqrt(hd);

    for (let l = 0; l < cfg.n_layer; l++) {
      const p = `layers.${l}`;
      this._rmsnorm(x, `${p}.input_layernorm.weight`, h, d);
      this._matvec(`${p}.attn.q_proj.weight`, h, q, 0, d, d);
      this._matvec(`${p}.attn.k_proj.weight`, h, k, 0, cfg.n_kv_head * hd, d);
      this._matvec(`${p}.attn.v_proj.weight`, h, v, 0, cfg.n_kv_head * hd, d);
      // RoPE (rotate-half) on q and k, in place per head
      const ropeVec = (vec, heads) => {
        for (let head = 0; head < heads; head++) {
          const base = head * hd;
          for (let i = 0; i < half; i++) {
            const a = vec[base + i], b = vec[base + i + half];
            const c = this.ropeCos[cosBase + i], s = this.ropeSin[cosBase + i];
            vec[base + i] = a * c - b * s;
            vec[base + i + half] = b * c + a * s;
          }
        }
      };
      ropeVec(q, cfg.n_head);
      ropeVec(k, cfg.n_kv_head);
      // store into KV cache
      const kc = this.kCache[l], vc = this.vCache[l], kvDim = this.kvDim;
      kc.set(k, pos * kvDim);
      vc.set(v, pos * kvDim);
      // attention
      attnOut.fill(0);
      const scores = new Float32Array(pos + 1);
      for (let head = 0; head < cfg.n_head; head++) {
        const kvHead = (head / this.groupSize) | 0;
        let max = -Infinity;
        for (let t = 0; t <= pos; t++) {
          let acc = 0;
          const kbase = t * kvDim + kvHead * hd, qbase = head * hd;
          for (let i = 0; i < hd; i++) acc += q[qbase + i] * kc[kbase + i];
          scores[t] = acc * scale;
          if (scores[t] > max) max = scores[t];
        }
        let sum = 0;
        for (let t = 0; t <= pos; t++) { scores[t] = Math.exp(scores[t] - max); sum += scores[t]; }
        const obase = head * hd;
        for (let t = 0; t <= pos; t++) {
          const wgt = scores[t] / sum;
          const vbase = t * kvDim + kvHead * hd;
          for (let i = 0; i < hd; i++) attnOut[obase + i] += wgt * vc[vbase + i];
        }
      }
      const proj = new Float32Array(d);
      this._matvec(`${p}.attn.o_proj.weight`, attnOut, proj, 0, d, d);
      for (let i = 0; i < d; i++) x[i] += proj[i];
      // MLP (SwiGLU)
      this._rmsnorm(x, `${p}.post_attn_layernorm.weight`, h, d);
      const gate = new Float32Array(cfg.ffn_dim), up = new Float32Array(cfg.ffn_dim);
      this._matvec(`${p}.mlp.gate_proj.weight`, h, gate, 0, cfg.ffn_dim, d);
      this._matvec(`${p}.mlp.up_proj.weight`, h, up, 0, cfg.ffn_dim, d);
      for (let i = 0; i < cfg.ffn_dim; i++) mlpH[i] = silu369(gate[i]) * up[i];
      const down = new Float32Array(d);
      this._matvec(`${p}.mlp.down_proj.weight`, mlpH, down, 0, d, cfg.ffn_dim);
      for (let i = 0; i < d; i++) x[i] += down[i];
    }
    this.pos += 1;
    this._rmsnorm(x, "final_layernorm.weight", h, d);
    const logits = new Float32Array(cfg.vocab_size);
    this._matvec("token_embedding.weight", h, logits, 0, cfg.vocab_size, d);
    return logits;
  }

  /** Logits for every position of a full sequence (resets first). */
  logitsForSequence(ids) {
    this.reset();
    const all = [];
    for (const id of ids) all.push(this.step(id));
    return all;
  }

  prefill(ids) {
    this.reset();
    let logits = null;
    for (const id of ids) logits = this.step(id);
    return logits;
  }

  generate(ids, maxNewTokens, opts = {}) {
    const temperature = opts.temperature !== undefined ? opts.temperature : 0.8;
    const topP = opts.topP !== undefined ? opts.topP : 0.95;
    const topK = opts.topK || 0;
    const eos = opts.eosTokenId !== undefined ? opts.eosTokenId : null;
    const rng = opts.rng || Math.random;
    const out = ids.slice();
    let logits = this.prefill(ids);
    for (let step = 0; step < maxNewTokens; step++) {
      const nxt = sample369(logits, temperature, topK, topP, rng);
      out.push(nxt);
      if (eos !== null && nxt === eos) break;
      if (this.pos >= this.cfg.max_seq_len) break;
      logits = this.step(nxt);
    }
    return out;
  }
}

/** Stochastic sampler mirroring the Python one (temperature/top-k/top-p). */
function sample369(logits, temperature, topK, topP, rng) {
  const V = logits.length;
  if (temperature === 0) {
    let best = 0;
    for (let i = 1; i < V; i++) if (logits[i] > logits[best]) best = i;
    return best;
  }
  const work = Array.from(logits, v => v / Math.max(temperature, 1e-5));
  const order = Array.from({ length: V }, (_, i) => i).sort((a, b) => work[b] - work[a]);
  const keep = new Set(order);
  if (topK && topK > 0) {
    const allowed = new Set(order.slice(0, Math.min(topK, V)));
    for (const i of keep) if (!allowed.has(i)) keep.delete(i);
  }
  if (topP && topP < 1.0) {
    // stable softmax over the currently-kept logits, sorted descending
    let max = -Infinity;
    for (const i of keep) if (work[i] > max) max = work[i];
    let total = 0;
    for (const i of keep) total += Math.exp(work[i] - max);
    keep.clear();
    let cum = 0;
    for (const i of order) {
      keep.add(i);
      cum += Math.exp(work[i] - max) / total;
      if (cum >= topP) break;
    }
  }
  let max = -Infinity;
  for (const i of keep) if (work[i] > max) max = work[i];
  let sum = 0;
  const probs = new Float64Array(V);
  for (const i of keep) { probs[i] = Math.exp(work[i] - max); sum += probs[i]; }
  let r = rng() * sum;
  for (let i = 0; i < V; i++) { r -= probs[i]; if (r <= 0) return i; }
  return V - 1;
}

/* Optional Node.js export for the parity test-suite (no-op in browsers). */
if (typeof module !== "undefined" && module.exports) {
  module.exports = { Tokenizer369, Model369AI, pretokenize369, sample369 };
}

"""NumPy reference forward pass (no PyTorch needed).

This is the third implementation of the same architecture (after the
PyTorch model used for training and the JavaScript engine used in the
browser).  It exists so that:

* anyone can run inference/inspect logits with only NumPy installed,
* the test-suite can verify PyTorch <-> NumPy <-> JavaScript parity,
* the quantized web format can be dequantized and checked in Python.

Semantics are identical to ``model.py``: RMSNorm, rotate-half RoPE,
grouped-query attention with ``repeat_interleave`` head mapping,
SwiGLU, tied embedding/LM head, no biases.
"""
from __future__ import annotations

import numpy as np

from .config import ModelConfig


def _rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps) * w).astype(np.float32)


def _rope_tables(seq_len: int, head_dim: int, theta: float):
    half = head_dim // 2
    freqs = 1.0 / (theta ** (np.arange(half, dtype=np.float64) / half))
    angles = np.outer(np.arange(seq_len, dtype=np.float64), freqs)
    cos = np.concatenate([np.cos(angles), np.cos(angles)], axis=-1)
    sin = np.concatenate([np.sin(angles), np.sin(angles)], axis=-1)
    return cos.astype(np.float32), sin.astype(np.float32)


def _apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """x: (T, heads, hd); cos/sin: (T, hd)."""
    half = x.shape[-1] // 2
    rotated = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return (x * cos[:, None, :] + rotated * sin[:, None, :]).astype(np.float32)


def _silu(x: np.ndarray) -> np.ndarray:
    return (x / (1.0 + np.exp(-x))).astype(np.float32)


class NumpyModel:
    def __init__(self, weights: dict, config: ModelConfig):
        self.w = {k: np.asarray(v, dtype=np.float32) for k, v in weights.items()}
        self.cfg = config

    @classmethod
    def from_npz(cls, path, config: ModelConfig) -> "NumpyModel":
        with np.load(path) as data:
            return cls({k: data[k] for k in data.files}, config)

    # -- full-sequence forward (training-style, no cache) -------------------
    def logits(self, ids) -> np.ndarray:
        cfg, w = self.cfg, self.w
        ids = list(ids)
        T = len(ids)
        x = w["token_embedding.weight"][list(ids)].copy()
        cos, sin = _rope_tables(T, cfg.head_dim, cfg.rope_theta)
        for li in range(cfg.n_layer):
            p = f"layers.{li}"
            h = _rmsnorm(x, w[f"{p}.input_layernorm.weight"], cfg.norm_eps)
            q = (h @ w[f"{p}.attn.q_proj.weight"].T).reshape(T, cfg.n_head, cfg.head_dim)
            k = (h @ w[f"{p}.attn.k_proj.weight"].T).reshape(T, cfg.n_kv_head, cfg.head_dim)
            v = (h @ w[f"{p}.attn.v_proj.weight"].T).reshape(T, cfg.n_kv_head, cfg.head_dim)
            q = _apply_rope(q, cos, sin)
            k = _apply_rope(k, cos, sin)
            if cfg.n_kv_head != cfg.n_head:
                g = cfg.group_size
                k = np.repeat(k, g, axis=1)
                v = np.repeat(v, g, axis=1)
            # attention: (H, T, hd) x (H, hd, T)
            qh = q.transpose(1, 0, 2)
            kh = k.transpose(1, 0, 2)
            vh = v.transpose(1, 0, 2)
            scores = qh @ kh.transpose(0, 2, 1) / np.sqrt(cfg.head_dim)
            mask = np.triu(np.ones((T, T), dtype=bool), k=1)
            scores = np.where(mask[None, :, :], -np.inf, scores)
            scores = scores - scores.max(axis=-1, keepdims=True)
            weights = np.exp(scores)
            weights /= weights.sum(axis=-1, keepdims=True)
            y = weights @ vh  # (H, T, hd)
            y = y.transpose(1, 0, 2).reshape(T, cfg.d_model)
            x = x + y @ w[f"{p}.attn.o_proj.weight"].T
            h = _rmsnorm(x, w[f"{p}.post_attn_layernorm.weight"], cfg.norm_eps)
            gate = h @ w[f"{p}.mlp.gate_proj.weight"].T
            up = h @ w[f"{p}.mlp.up_proj.weight"].T
            x = x + (_silu(gate) * up) @ w[f"{p}.mlp.down_proj.weight"].T
        x = _rmsnorm(x, w["final_layernorm.weight"], cfg.norm_eps)
        return x @ w["token_embedding.weight"].T

    # -- incremental forward with KV cache (mirrors the JS engine) ----------
    def new_cache(self):
        return {
            "pos": 0,
            "k": [[] for _ in range(self.cfg.n_layer)],
            "v": [[] for _ in range(self.cfg.n_layer)],
        }

    def step(self, token_id: int, cache: dict) -> np.ndarray:
        cfg, w = self.cfg, self.w
        pos = cache["pos"]
        x = w["token_embedding.weight"][int(token_id)].astype(np.float32).copy()
        cos, sin = _rope_tables(pos + 1, cfg.head_dim, cfg.rope_theta)
        c, s = cos[pos], sin[pos]
        for li in range(cfg.n_layer):
            p = f"layers.{li}"
            h = _rmsnorm(x[None, :], w[f"{p}.input_layernorm.weight"], cfg.norm_eps)[0]
            q = (w[f"{p}.attn.q_proj.weight"] @ h).reshape(cfg.n_head, cfg.head_dim)
            k = (w[f"{p}.attn.k_proj.weight"] @ h).reshape(cfg.n_kv_head, cfg.head_dim)
            v = (w[f"{p}.attn.v_proj.weight"] @ h).reshape(cfg.n_kv_head, cfg.head_dim)
            half = cfg.head_dim // 2
            q = np.concatenate([q[:, :half] * c[:half] - q[:, half:] * s[half:],
                                q[:, half:] * c[half:] + q[:, :half] * s[:half]], axis=-1)
            k = np.concatenate([k[:, :half] * c[:half] - k[:, half:] * s[half:],
                                k[:, half:] * c[half:] + k[:, :half] * s[:half]], axis=-1)
            cache["k"][li].append(k)
            cache["v"][li].append(v)
            K = np.stack(cache["k"][li])  # (T, kv, hd)
            V = np.stack(cache["v"][li])
            out = np.zeros(cfg.d_model, dtype=np.float32)
            for head in range(cfg.n_head):
                kvh = head // cfg.group_size
                scores = K[:, kvh, :] @ q[head] / np.sqrt(cfg.head_dim)
                scores = scores - scores.max()
                e = np.exp(scores)
                attn = e / e.sum()
                out[head * cfg.head_dim:(head + 1) * cfg.head_dim] = \
                    (attn[:, None] * V[:, kvh, :]).sum(axis=0)
            x = x + w[f"{p}.attn.o_proj.weight"] @ out
            h = _rmsnorm(x[None, :], w[f"{p}.post_attn_layernorm.weight"], cfg.norm_eps)[0]
            gate = w[f"{p}.mlp.gate_proj.weight"] @ h
            up = w[f"{p}.mlp.up_proj.weight"] @ h
            x = x + w[f"{p}.mlp.down_proj.weight"] @ (_silu(gate) * up)
        cache["pos"] += 1
        x = _rmsnorm(x[None, :], w["final_layernorm.weight"], cfg.norm_eps)[0]
        return w["token_embedding.weight"] @ x

    def generate_greedy(self, ids, max_new_tokens: int, eos_token_id: int | None = None):
        cache = self.new_cache()
        logits = None
        for t in ids:
            logits = self.step(int(t), cache)
        out = list(ids)
        for _ in range(max_new_tokens):
            nxt = int(np.argmax(logits))
            out.append(nxt)
            if eos_token_id is not None and nxt == eos_token_id:
                break
            logits = self.step(nxt, cache)
        return out

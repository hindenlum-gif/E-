"""369AI transformer (PyTorch).

Architecture (see ``config.py`` for the exact parameter accounting):

    token embedding (tied to the LM head)
      x 12 blocks:
        RMSNorm -> grouped-query attention (RoPE) -> + residual
        RMSNorm -> SwiGLU MLP                     -> + residual
    final RMSNorm -> LM head

Conventions shared with the NumPy reference (``numpy_forward.py``) and
the JavaScript web engine (``web/369ai.js``) -- changing any of these
breaks checkpoint interchange:

* no biases anywhere; Linear weights are [out, in]
* RMSNorm multiplies by a learned weight, no mean subtraction
* RoPE uses the rotate-half (GPT-NeoX) convention with theta from config
* attention scale is 1/sqrt(head_dim); KV heads are repeated
  (``repeat_interleave``) so query head ``h`` uses KV head ``h // group``
* ``forward(idx, targets)``: *targets are already shifted by one*
  (``targets[:, t]`` is the token that follows ``idx[:, t]``), which is
  the convention the data loaders in ``train.py`` produce.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x32 * self.weight).to(dtype)


def _rope_tables(seq_len: int, head_dim: int, theta: float,
                 device, dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin tables of shape (seq_len, head_dim), rotate-half layout."""
    half = head_dim // 2
    freqs = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    t = torch.arange(seq_len, dtype=torch.float32, device=device)
    angles = torch.outer(t, freqs)  # (T, half)
    cos = torch.cat([angles.cos(), angles.cos()], dim=-1).to(dtype)
    sin = torch.cat([angles.sin(), angles.sin()], dim=-1).to(dtype)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, T, heads, head_dim); cos/sin: (T, head_dim) -> (1, T, 1, head_dim)."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    cos = cos.unsqueeze(0).unsqueeze(2)
    sin = sin.unsqueeze(0).unsqueeze(2)
    return x * cos + rotated * sin


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.n_head, self.n_kv, self.hd = cfg.n_head, cfg.n_kv_head, cfg.head_dim
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.kv_dim, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x, kv_cache=None, use_cache=False, past_len=0):
        cfg = self.cfg
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.hd)
        k = self.k_proj(x).view(B, T, self.n_kv, self.hd)
        v = self.v_proj(x).view(B, T, self.n_kv, self.hd)
        total_len = past_len + T
        cos, sin = _rope_tables(total_len, self.hd, cfg.rope_theta, x.device, x.dtype)
        q = _apply_rope(q, cos[past_len:total_len], sin[past_len:total_len])
        k = _apply_rope(k, cos[past_len:total_len], sin[past_len:total_len])
        if kv_cache is not None:
            pk, pv = kv_cache
            k = torch.cat([pk, k], dim=1)
            v = torch.cat([pv, v], dim=1)
        new_cache = (k, v) if use_cache else None
        # expand KV heads to match Q heads (grouped-query attention)
        if self.n_kv != self.n_head:
            g = self.n_head // self.n_kv
            k = k.repeat_interleave(g, dim=2)
            v = v.repeat_interleave(g, dim=2)
        qh = q.transpose(1, 2)  # (B, H, T, hd)
        kh, vh = k.transpose(1, 2), v.transpose(1, 2)
        if past_len == 0 and T == total_len:
            y = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True)
        else:
            # query position p (past_len..total_len-1) may attend to <= p
            pos = torch.arange(past_len, total_len, device=x.device).unsqueeze(1)
            allowed = torch.arange(total_len, device=x.device).unsqueeze(0) <= pos
            y = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=allowed)
        y = y.transpose(1, 2).contiguous().view(B, T, cfg.d_model)
        return self.o_proj(y), new_cache


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.ffn_dim, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_dim, cfg.d_model, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.post_attn_layernorm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, kv_cache=None, use_cache=False, past_len=0):
        a, new_kv = self.attn(self.input_layernorm(x), kv_cache, use_cache, past_len)
        x = x + a
        x = x + self.mlp(self.post_attn_layernorm(x))
        return x, new_kv


class Model369AI(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.config = cfg
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()
        self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.final_layernorm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)
        self._residual_init()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _residual_init(self) -> None:
        """Scale down residual-branch output projections (GPT-2 style)."""
        std = 0.02 / math.sqrt(2 * self.config.n_layer)
        for block in self.layers:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=std)
            nn.init.normal_(block.mlp.down_proj.weight, mean=0.0, std=std)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx, targets=None, kv_cache=None, use_cache=False):
        """idx: (B, T) long. Returns (logits, loss_or_None, new_cache).

        If ``targets`` is given it must already be shifted by one
        position relative to ``idx`` (and may contain -100 to ignore).
        ``kv_cache`` is a list of per-layer (k, v) tuples or None.
        """
        B, T = idx.shape
        past_len = 0
        if kv_cache is not None and len(kv_cache) > 0 and kv_cache[0] is not None:
            past_len = kv_cache[0][0].shape[1]
        if past_len + T > self.config.max_seq_len:
            raise ValueError(f"sequence length {past_len + T} exceeds "
                             f"max_seq_len={self.config.max_seq_len}")
        x = self.drop(self.token_embedding(idx))
        new_cache = [] if use_cache else None
        for li, block in enumerate(self.layers):
            layer_cache = kv_cache[li] if kv_cache is not None else None
            x, new_kv = block(x, layer_cache, use_cache, past_len)
            if use_cache:
                new_cache.append(new_kv)
        logits = self.lm_head(self.final_layernorm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1),
                ignore_index=-100)
        return logits, loss, (new_cache if use_cache else None)

    # -- generation ---------------------------------------------------------
    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 0.8,
                 top_k: int | None = None, top_p: float | None = None,
                 eos_token_id: int | None = None, seed: int | None = None):
        """Greedy/sampling generation with a KV cache.

        ``idx`` is (1, T) (generation is single-sequence; batching is a
        training concern). Returns the full (1, T+generated) tensor.
        """
        was_training = self.training
        self.eval()
        try:
            gen = torch.Generator(device=idx.device)
            if seed is not None:
                gen.manual_seed(seed)
            logits, _, cache = self.forward(idx, use_cache=True)
            cur = idx
            for _ in range(max_new_tokens):
                next_logits = logits[:, -1, :]
                nxt = _sample(next_logits, temperature, top_k, top_p, gen)
                cur = torch.cat([cur, nxt], dim=1)
                if eos_token_id is not None and int(nxt.item()) == eos_token_id:
                    break
                if cur.shape[1] >= self.config.max_seq_len:
                    break
                logits, _, cache = self.forward(nxt, kv_cache=cache, use_cache=True)
            return cur
        finally:
            self.train(was_training)


def _sample(logits: torch.Tensor, temperature: float, top_k, top_p,
            gen: torch.Generator) -> torch.Tensor:
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / max(temperature, 1e-5)
    if top_k is not None and top_k > 0:
        k = min(top_k, logits.size(-1))
        vals, _ = torch.topk(logits, k)
        logits = torch.where(logits < vals[:, -1:], torch.full_like(logits, float("-inf")), logits)
    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        # drop tokens after the cumulative mass crosses top_p (keep the first)
        remove = (cumsum - sorted_probs) > top_p
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        masked = torch.full_like(logits, float("-inf"))
        masked.scatter_(-1, sorted_idx, sorted_logits)
        logits = masked
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=gen)

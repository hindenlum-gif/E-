"""Model configuration for 369AI.

The canonical 369AI-10M configuration is deliberately small:

* 256-wide residual stream, 12 layers (depth helps multi-step reasoning,
  which matters for future agentic behaviour)
* grouped-query attention (4 query heads, 2 KV heads, 64-dim heads) --
  halves KV-cache traffic/cost versus full multi-head attention
* SwiGLU feed-forward networks (576-dim)
* RMSNorm (no mean centering, no bias anywhere), RoPE, tied embeddings
* 8,192-token byte-level BPE vocabulary

Exact unique-parameter count (embeddings counted once, tied):

    embedding   8192 * 256                      = 2,097,152
    per layer   attn  256*256 + 2*(256*128)
                      + 256*256                 =   196,608
                mlp   3 * 256 * 576             =   491,520
                norms 2 * 256                   =       512
    12 layers                                   = 8,263,680
    final norm                                  =       256
    TOTAL                                       = 9,771,264
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class ModelConfig:
    name: str = "369AI-10M"
    vocab_size: int = 8192
    d_model: int = 256
    n_layer: int = 12
    n_head: int = 4
    n_kv_head: int = 2
    ffn_dim: int = 576
    max_seq_len: int = 2048
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        self.validate()

    # -- derived sizes -----------------------------------------------------
    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    @property
    def kv_dim(self) -> int:
        return self.n_kv_head * self.head_dim

    @property
    def group_size(self) -> int:
        return self.n_head // self.n_kv_head

    # -- accounting --------------------------------------------------------
    def estimate_params(self) -> int:
        """Exact unique parameter count (tied embedding counted once)."""
        d, layers = self.d_model, self.n_layer
        embedding = self.vocab_size * d if self.tie_embeddings else 2 * self.vocab_size * d
        attn = d * d + 2 * d * self.kv_dim + d * d  # q, k, v, o (no biases)
        mlp = 3 * d * self.ffn_dim  # gate, up, down (no biases)
        norms = (2 * layers + 1) * d
        return embedding + layers * (attn + mlp) + norms

    def param_breakdown(self) -> dict:
        d, layers = self.d_model, self.n_layer
        attn = d * d + 2 * d * self.kv_dim + d * d
        mlp = 3 * d * self.ffn_dim
        return {
            "embedding_tied": self.vocab_size * d,
            "attention_per_layer": attn,
            "mlp_per_layer": mlp,
            "norms_per_layer": 2 * d,
            "layers_total": layers * (attn + mlp + 2 * d),
            "final_norm": d,
            "total": self.estimate_params(),
        }

    def estimated_bytes(self, bits: int) -> int:
        """Approximate weight-file size at a given quantization width."""
        n = self.estimate_params()
        if bits == 32:
            return n * 4
        if bits == 8:
            return n + self._scale_bytes()
        if bits == 4:
            return (n + 1) // 2 + self._scale_bytes()
        raise ValueError("bits must be 4, 8 or 32")

    def _scale_bytes(self) -> int:
        # one fp32 scale per output row of every matrix + fp32 norm weights
        rows = self.vocab_size
        rows += self.n_layer * (2 * self.d_model + 2 * self.kv_dim + 2 * self.ffn_dim + self.d_model)
        return rows * 4 + (2 * self.n_layer + 1) * self.d_model * 4

    # -- io / validation ---------------------------------------------------
    def validate(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        if self.n_head % self.n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head")
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        for name in ("vocab_size", "d_model", "n_layer", "n_head", "n_kv_head", "ffn_dim", "max_seq_len"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})

    @classmethod
    def from_json(cls, path: str | Path) -> "ModelConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")


def canonical_tensor_specs(config: ModelConfig) -> list[tuple[str, tuple[int, ...]]]:
    """(name, shape) for every weight tensor, in file/export order.

    This order is the on-disk contract shared by the PyTorch model, the
    NumPy reference implementation and the JavaScript web engine.
    Linear weights use PyTorch layout [out_features, in_features].
    """
    d, kv, ffn, v = config.d_model, config.kv_dim, config.ffn_dim, config.vocab_size
    specs: list[tuple[str, tuple[int, ...]]] = [("token_embedding.weight", (v, d))]
    for i in range(config.n_layer):
        p = f"layers.{i}"
        specs += [
            (f"{p}.input_layernorm.weight", (d,)),
            (f"{p}.attn.q_proj.weight", (d, d)),
            (f"{p}.attn.k_proj.weight", (kv, d)),
            (f"{p}.attn.v_proj.weight", (kv, d)),
            (f"{p}.attn.o_proj.weight", (d, d)),
            (f"{p}.post_attn_layernorm.weight", (d,)),
            (f"{p}.mlp.gate_proj.weight", (ffn, d)),
            (f"{p}.mlp.up_proj.weight", (ffn, d)),
            (f"{p}.mlp.down_proj.weight", (d, ffn)),
        ]
    specs.append(("final_layernorm.weight", (d,)))
    return specs

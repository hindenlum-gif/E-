"""Weight quantization + the ``369ai-web-v1`` export format (NumPy only).

Format summary (see docs/WEB.md for the full spec):

* ``weights.json`` -- manifest: model config, quantization width and,
  for every tensor in canonical order, its shape, dtype, byte offset
  in ``weights.bin``, and (for quantized matrices) the offset of its
  per-output-row fp32 scales.
* ``weights.bin``  -- raw bytes. 2-D matrices are stored row-quantized
  (one scale per output row, symmetric), 1-D norm weights are stored
  as raw fp32. ``lm_head`` is not stored: embeddings are tied.

Quantization schemes (symmetric, per row):

* 8-bit: ``q = round(w / scale)`` clipped to [-127, 127],
  ``scale = max|w| / 127`` per row; stored as int8.
* 4-bit: ``q = round(w / scale)`` clipped to [-7, 7],
  ``scale = max|w| / 7`` per row; stored offset by +8 in a nibble,
  two values per byte, low nibble first.
* 32-bit: raw little-endian fp32 (used for parity tests).

Resulting download sizes for the canonical 9.77M-parameter model are
roughly 39 MB (fp32) / 10 MB (int8) / 5 MB (int4) -- small enough to
ship inside a web page bundle or load lazily on any connection.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from .config import ModelConfig, canonical_tensor_specs

FORMAT = "369ai-web-v1"


def quantize_array(arr: np.ndarray, bits: int):
    """Return (payload_bytes, scales_or_None) for one 2-D/1-D tensor."""
    arr = np.asarray(arr, dtype=np.float32)
    if bits == 32 or arr.ndim == 1:
        return arr.astype("<f4").tobytes(), None
    if arr.ndim != 2:
        raise ValueError("only 1-D and 2-D tensors are supported")
    rows = arr.shape[0]
    maxabs = np.max(np.abs(arr), axis=1)
    if bits == 8:
        scale = np.where(maxabs > 0, maxabs / 127.0, 1.0).astype(np.float32)
        q = np.clip(np.rint(arr / scale[:, None]), -127, 127).astype(np.int8)
        return q.tobytes(), scale
    if bits == 4:
        scale = np.where(maxabs > 0, maxabs / 7.0, 1.0).astype(np.float32)
        q = np.clip(np.rint(arr / scale[:, None]), -7, 7).astype(np.int64)
        nibbles = (q.ravel() + 8).astype(np.uint8)
        if nibbles.size % 2 == 1:
            nibbles = np.append(nibbles, 0)
        packed = (nibbles[0::2] | (nibbles[1::2] << 4)).astype(np.uint8)
        return packed.tobytes(), scale
    raise ValueError("bits must be 4, 8 or 32")


def export_weights(weights: dict, config: ModelConfig, out_dir,
                   bits: int = 4, tokenizer_name: str = "../tokenizer/tokenizer.json",
                   metadata: dict | None = None) -> dict:
    """Write ``weights.bin`` + ``weights.json``; return the manifest."""
    if bits not in (4, 8, 32):
        raise ValueError("bits must be 4, 8 or 32")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    blob = bytearray()
    tensors = []
    total = 0
    for name, shape in canonical_tensor_specs(config):
        if name not in weights:
            raise KeyError(f"missing tensor {name}")
        arr = np.asarray(weights[name], dtype=np.float32)
        if tuple(arr.shape) != tuple(shape):
            raise ValueError(f"{name}: expected shape {shape}, got {tuple(arr.shape)}")
        payload, scales = quantize_array(arr, bits)
        is_matrix = arr.ndim == 2
        dtype = {32: "fp32", 8: "int8", 4: "int4"}[bits] if is_matrix else "fp32"
        entry = {
            "name": name,
            "shape": list(shape),
            "dtype": dtype,
            "offset": len(blob),
            "nbytes": len(payload),
        }
        blob.extend(payload)
        if scales is not None:
            # pad to a 4-byte boundary so JS Float32Array views of the
            # scale block are always aligned
            while len(blob) % 4:
                blob.append(0)
            entry["rows"] = int(shape[0])
            entry["scale_offset"] = len(blob)
            entry["scale_nbytes"] = len(scales) * 4
            blob.extend(scales.astype("<f4").tobytes())
        while len(blob) % 4:
            blob.append(0)
        tensors.append(entry)
        total += arr.size
    (out / "weights.bin").write_bytes(bytes(blob))
    manifest = {
        "format": FORMAT,
        "quant_bits": bits,
        "config": config.to_dict(),
        "tokenizer": tokenizer_name,
        "total_params": int(total),
        "canonical_params": config.estimate_params(),
        "file_size_bytes": len(blob),
        "trained": False,
        "notes": "Set trained=true and fill in training details after "
                 "pretraining; see MODEL_CARD.md.",
        "tensors": tensors,
    }
    if metadata:
        manifest.update(metadata)
    (out / "weights.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


class QuantizedWeights:
    """NumPy reader for the export format (mirror of the JS engine)."""

    def __init__(self, manifest: dict, blob: bytes):
        self.manifest = manifest
        self.blob = blob
        self.config = ModelConfig.from_dict(manifest["config"])
        self._index = {t["name"]: t for t in manifest["tensors"]}
        self._cache: dict[str, np.ndarray] = {}

    @classmethod
    def load(cls, weights_json: str | Path, weights_bin: str | Path | None = None):
        manifest = json.loads(Path(weights_json).read_text(encoding="utf-8"))
        if weights_bin is None:
            weights_bin = Path(weights_json).with_name("weights.bin")
        return cls(manifest, Path(weights_bin).read_bytes())

    def get(self, name: str) -> np.ndarray:
        if name in self._cache:
            return self._cache[name]
        t = self._index[name]
        raw = self.blob[t["offset"]:t["offset"] + t["nbytes"]]
        shape = tuple(t["shape"])
        if t["dtype"] == "fp32":
            arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        elif t["dtype"] == "int8":
            scales = np.frombuffer(
                self.blob[t["scale_offset"]:t["scale_offset"] + t["scale_nbytes"]],
                dtype="<f4")
            q = np.frombuffer(raw, dtype=np.int8).reshape(shape).astype(np.float32)
            arr = q * scales[:, None]
        elif t["dtype"] == "int4":
            scales = np.frombuffer(
                self.blob[t["scale_offset"]:t["scale_offset"] + t["scale_nbytes"]],
                dtype="<f4")
            packed = np.frombuffer(raw, dtype=np.uint8)
            nibbles = np.empty(packed.size * 2, dtype=np.int64)
            nibbles[0::2] = packed & 0xF
            nibbles[1::2] = (packed >> 4) & 0xF
            q = (nibbles[:shape[0] * shape[1]].reshape(shape) - 8).astype(np.float32)
            arr = q * scales[:, None]
        else:  # pragma: no cover
            raise ValueError(f"unknown dtype {t['dtype']}")
        self._cache[name] = arr
        return arr

    def as_dict(self) -> dict:
        return {name: self.get(name) for name in self._index}


def unpack_int4_reference(payload: bytes, count: int) -> np.ndarray:
    """Tiny helper used by tests/docs to sanity-check nibble packing."""
    packed = np.frombuffer(payload, dtype=np.uint8)
    nibbles = np.empty(packed.size * 2, dtype=np.int64)
    nibbles[0::2] = packed & 0xF
    nibbles[1::2] = (packed >> 4) & 0xF
    return nibbles[:count] - 8


def pack_int8_header(manifest: dict) -> bytes:
    return struct.pack("<I", len(manifest.get("tensors", [])))

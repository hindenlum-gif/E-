"""Data helpers: corpus -> token ``.bin`` files, and SFT examples.

Pretraining data is stored as a flat ``uint16`` binary file of token
ids (``train.bin`` / ``val.bin``) -- the simplest, fastest format for
random-access batch sampling with ``numpy.memmap`` (this is the same
layout popularised by nanoGPT).  Documents are separated by the EOS
special token so the model learns document boundaries.

SFT data is JSONL conversations (see ``data/agentic_examples.jsonl``).
``encode_conversation`` flattens one conversation to input ids plus a
loss-mask aligned with them: only assistant tokens contribute loss.
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np

from .agent import format_messages
from .tokenizer import ByteTokenizer

TEXT_EXTENSIONS = {".txt", ".md", ".py", ".js", ".json", ".jsonl", ".csv", ".rst"}


def iter_input_files(paths) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            files.extend(sorted(
                q for q in p.rglob("*")
                if q.is_file() and q.suffix.lower() in TEXT_EXTENSIONS))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"input path not found: {p}")
    return files


def read_documents(path: Path) -> list[str]:
    """One text file -> one or more documents.

    ``.jsonl`` files are treated as one document per non-empty line
    (each line should carry a ``"text"`` field, or is used verbatim).
    Everything else is a single document per file.
    """
    import json
    text = path.read_text(encoding="utf-8", errors="replace")
    if path.suffix.lower() == ".jsonl":
        docs = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                docs.append(str(obj.get("text", line)))
            except json.JSONDecodeError:
                docs.append(line)
        return docs
    return [text]


def _encode_text_chunked(tokenizer: ByteTokenizer, text: str,
                         max_chars: int = 200_000) -> list[int]:
    """Encode possibly-huge text without holding one giant pretoken list.

    Splits first on <|endoftext|> (a hard boundary in the tokenizer
    anyway, so encoding is unchanged), then into <=max_chars pieces at
    whitespace boundaries for any over-long stretches.
    """
    eos_id = tokenizer.eos_token_id
    parts = text.split("<|endoftext|>")
    ids: list[int] = []
    for pi, part in enumerate(parts):
        while len(part) > max_chars:
            cut = part.rfind(" ", 0, max_chars)
            if cut <= 0:
                cut = max_chars
            ids.extend(tokenizer.encode(part[:cut]))
            part = part[cut:]
        if part:
            ids.extend(tokenizer.encode(part))
        if pi < len(parts) - 1:
            ids.append(eos_id)
    return ids


def write_bin(documents, tokenizer: ByteTokenizer, out_path,
              batch_tokens: int = 1_000_000) -> int:
    """Tokenize *documents* into a uint16 ``.bin``; return token count."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eos = tokenizer.eos_token_id
    total = 0
    buf: list[int] = []
    with open(out_path, "wb") as fh:
        def flush():
            nonlocal total
            if buf:
                arr = np.asarray(buf, dtype=np.uint16)
                fh.write(arr.tobytes())
                total += int(arr.size)
                buf.clear()

        for doc in documents:
            buf.extend(_encode_text_chunked(tokenizer, doc))
            buf.append(eos)
            if len(buf) >= batch_tokens:
                flush()
        flush()
    return total


def _write_token_file(ids, out_path) -> int:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(list(ids), dtype=np.uint16)
    arr.tofile(out_path)
    return int(arr.size)


def prepare_dataset(input_paths, tokenizer: ByteTokenizer, out_dir,
                    val_frac: float = 0.02, seed: int = 42):
    """Shuffle files/docs deterministically, split, tokenize to bins.

    With a single document there is nothing to split by document, so
    the token stream itself is split (last ``val_frac`` held out) --
    this keeps the bundled one-file smoke corpus usable end-to-end.
    """
    rng = random.Random(seed)
    files = iter_input_files(input_paths)
    rng.shuffle(files)
    all_docs: list[str] = []
    for f in files:
        all_docs.extend(read_documents(f))
    rng.shuffle(all_docs)
    out = Path(out_dir)
    if len(all_docs) == 1:
        ids = _encode_text_chunked(tokenizer, all_docs[0]) + [tokenizer.eos_token_id]
        n_val_tok = max(1, int(len(ids) * val_frac)) if len(ids) > 10 else 0
        n_train = _write_token_file(ids[:len(ids) - n_val_tok] if n_val_tok else ids,
                                    out / "train.bin")
        n_val_written = _write_token_file(ids[len(ids) - n_val_tok:] if n_val_tok else [],
                                          out / "val.bin")
        return {"train_tokens": n_train, "val_tokens": n_val_written,
                "train_docs": 1, "val_docs": 0, "files": len(files)}
    n_val = max(1, int(len(all_docs) * val_frac))
    val_docs, train_docs = all_docs[:n_val], all_docs[n_val:]
    n_train = write_bin(train_docs, tokenizer, out / "train.bin")
    n_val_tok = write_bin(val_docs, tokenizer, out / "val.bin")
    return {"train_tokens": n_train, "val_tokens": n_val_tok,
            "train_docs": len(train_docs), "val_docs": len(val_docs),
            "files": len(files)}


def encode_conversation(example: dict, tokenizer: ByteTokenizer,
                        tools: dict | None = None, max_len: int | None = None):
    """Flatten one SFT example to (input_ids, labels, mask).

    ``example`` is either ``{"messages": [...]}`` or
    ``{"messages": [...], "tools": {...specs...}}``.  Labels are the
    input ids for assistant tokens (including their terminating EOS)
    and -100 everywhere else, ready to be shifted by the collator.
    """
    messages = example["messages"]
    input_ids: list[int] = []
    labels: list[int] = []
    prefix = []
    for msg in messages:
        rendered = format_messages([msg], tools=tools)
        ids = tokenizer.encode(rendered)
        start = len(input_ids)
        input_ids.extend(ids)
        if msg["role"] == "assistant":
            labels.extend(ids)
        else:
            labels.extend([-100] * len(ids))
        prefix.append((msg["role"], start, len(input_ids)))
    if max_len is not None and len(input_ids) > max_len:
        input_ids, labels = input_ids[:max_len], labels[:max_len]
    return input_ids, labels


class BinDataset:
    """Random-access token batches from a ``train.bin`` (memmap)."""

    def __init__(self, path):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        if self.data.size < 2:
            raise ValueError(f"{path} has fewer than 2 tokens")

    def get_batch(self, batch_size: int, seq_len: int, rng: np.random.Generator):
        if self.data.size <= seq_len + 1:
            raise ValueError(f"dataset has {self.data.size} tokens, need more than seq_len+1={seq_len + 1}")
        ix = rng.integers(0, self.data.size - seq_len - 1, size=batch_size)
        x = np.stack([self.data[i:i + seq_len] for i in ix]).astype(np.int64)
        y = np.stack([self.data[i + 1:i + seq_len + 1] for i in ix]).astype(np.int64)
        return x, y

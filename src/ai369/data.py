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

import json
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


def _iter_streaming_documents(files):
    """Yield documents lazily from *files*, holding ~one document in RAM.

    Non-JSONL files are split on ``<|endoftext|>`` in 4M-char blocks, so
    a 600 MB corpus never becomes one giant string (or, worse, one giant
    Python list of ints — the Phase-2 tokenize step OOM-killed at exit
    code -9 exactly that way).  JSONL files stream line by line with the
    same ``text``-field semantics as :func:`read_documents`.
    """
    for path in files:
        if path.suffix.lower() == ".jsonl":
            with open(path, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        yield str(obj.get("text", line))
                    except json.JSONDecodeError:
                        yield line
            continue
        buf = ""
        with open(path, encoding="utf-8", errors="replace") as fh:
            while True:
                chunk = fh.read(4_000_000)
                if not chunk:
                    break
                buf += chunk
                parts = buf.split("<|endoftext|>")
                buf = parts.pop()  # incomplete tail (or final fragment)
                yield from parts
            if buf:
                yield buf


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


def _split_token_file(src_path, dst_path, start: int, count: int) -> int:
    """Copy ``count`` uint16 tokens starting at ``start`` to a new file.

    Sequential read/write on purpose: the notebooks run this on a
    Google Drive FUSE mount, where ``np.memmap`` page-ins over the
    temp file can crawl or hang (observed: tokenize finished, then
    silence with no train.bin ever appearing).  Plain buffered I/O
    is merely slow on FUSE, not stuck.
    """
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if count <= 0:
        dst_path.write_bytes(b"")
        return 0
    written = 0
    with open(src_path, "rb") as src, open(dst_path, "wb") as fh:
        src.seek(int(start) * 2)
        remaining = int(count) * 2
        while remaining > 0:
            chunk = src.read(min(1 << 20, remaining))
            if not chunk:
                break
            fh.write(chunk)
            written += len(chunk) // 2
            remaining -= len(chunk)
    return int(written)


def prepare_dataset(input_paths, tokenizer: ByteTokenizer, out_dir,
                    val_frac: float = 0.02, seed: int = 42):
    """Stream-tokenize inputs to ``train.bin``/``val.bin`` (low memory).

    Documents are streamed from disk and tokens flushed to a temp file
    in 1M-token batches, so corpora of hundreds of MB tokenize in
    ~one-document of RAM (the previous all-in-memory path OOM-killed
    Colab at 150M tokens).  The token stream is then split: the last
    ``val_frac`` becomes ``val.bin``.

    Writes ``prepare_complete.json`` (the stats dict) only after both
    bins are complete — notebooks should key their skip-if-done check
    on that marker, never on ``train.bin`` existence alone, so partial
    outputs from an interrupted run are rebuilt.
    """
    rng = random.Random(seed)
    files = iter_input_files(input_paths)
    rng.shuffle(files)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tmp_path = out / "_all_tokens.tmp.bin"
    sidecar_path = out / "_all_tokens.complete.json"
    n_docs = 0

    def docs():
        nonlocal n_docs
        for doc in _iter_streaming_documents(files):
            n_docs += 1
            yield doc

    # Reuse a finished temp left by a run that died during the split
    # phase (sidecar written right after tokenizing, before splitting).
    # Older temps have no sidecar: fall back to a size heuristic — a
    # complete temp holds ~2 bytes/token at ~3.6-4.4 bytes/token of
    # corpus, so its size must land in that window for the corpus.
    total = None
    reused_temp = False
    if tmp_path.exists():
        tmp_size = tmp_path.stat().st_size
        announced = None
        if sidecar_path.exists():
            try:
                announced = int(json.loads(
                    sidecar_path.read_text(encoding="utf-8")).get("total_tokens", 0) or 0)
            except Exception:
                announced = None
        if announced and tmp_size == announced * 2:
            total = announced
            reused_temp = True
            print(f"reusing completed token temp ({total:,} tokens) "
                  "from an interrupted split")
        elif tmp_size > 0 and tmp_size % 2 == 0:
            corpus_bytes = sum(Path(p).stat().st_size for p in files)
            if corpus_bytes * 2 / 4.4 <= tmp_size <= corpus_bytes * 2 / 3.6:
                total = tmp_size // 2
                reused_temp = True
                print(f"reusing existing token temp ({total:,} tokens; "
                      "size matches corpus, no sidecar)")
    if total is None:
        total = write_bin(docs(), tokenizer, tmp_path)
        sidecar_path.write_text(json.dumps({"total_tokens": total}),
                                encoding="utf-8")
    n_val = max(1, int(total * val_frac)) if total > 10 else 0
    n_train = _split_token_file(tmp_path, out / "train.bin", 0, total - n_val)
    n_val_written = _split_token_file(tmp_path, out / "val.bin", total - n_val, n_val)
    tmp_path.unlink(missing_ok=True)
    sidecar_path.unlink(missing_ok=True)
    stats = {"train_tokens": n_train, "val_tokens": n_val_written,
             "total_tokens": total, "docs": n_docs,
             "train_docs": n_docs, "val_docs": 0, "files": len(files),
             "token_stream_split": True, "reused_temp": reused_temp}
    (out / "prepare_complete.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8")
    return stats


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

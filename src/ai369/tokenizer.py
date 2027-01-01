"""Byte-level BPE tokenizer for 369AI (pure stdlib Python).

Design goals, in order:

1.  **Lossless for any text.**  The base alphabet is the 256 raw bytes of
    the UTF-8 encoding, so English, code, Nepali/Devanagari, emoji or
    arbitrary binary-ish text all round-trip exactly.
2.  **Identical in Python and JavaScript.**  Encoding is: split out the
    special tokens, split the rest into short pre-tokens (letter runs,
    digit runs of <=3, punctuation runs, whitespace runs with a single
    leading space attached to the following run -- GPT-style), then
    apply BPE merges by rank inside each pre-token.  The JavaScript
    port in ``web/369ai.js`` implements the exact same rules; the
    parity test suite checks them against each other.
3.  **Fast enough to train.**  BPE training counts pre-token byte
    sequences weighted by frequency and maintains an incremental
    pair -> word index with a lazy heap, so reaching an 8k vocabulary
    on a multi-megabyte corpus takes seconds-to-minutes, not hours.

Token-id layout
---------------
* ``0..255``        raw bytes (id == byte value)
* ``256..256+N-1``  special tokens (see ``SPECIAL_TOKENS``)
* following ids     BPE merges, in merge order

On-disk format (``tokenizer.json``) is intentionally tiny: it stores
only the ordered special spellings and the ordered merge pairs.
Token byte-strings are reconstructed from the merges on load, so the
file for an 8k vocabulary is a few hundred KB of JSON.
"""
from __future__ import annotations

import heapq
import json
import random
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|tool_result|>",
    "<|tool_call|>",
    "<|think|>",
    "<|/think|>",
    "<|pad|>",
]
PAD_TOKEN = "<|pad|>"
EOS_TOKEN = "<|endoftext|>"

_MAX_RUN = 128  # cap over-long runs (e.g. spaceless scripts) deterministically


def _char_class(ch: str) -> str:
    if ch == "_":
        return "L"
    if ch.isspace():
        return "S"
    cat = unicodedata.category(ch)
    if cat[0] in ("L", "M"):
        return "L"
    if cat[0] == "N":
        return "N"
    return "P"


def pretokenize(text: str) -> list[str]:
    """Split *text* into GPT-style pre-tokens (see module docstring).

    A single space directly before a letter/digit/punctuation run is
    attached to that run (``" hello"``, ``" ==>"``).  Longer whitespace
    runs and trailing whitespace stay their own pre-token.  Digit runs
    are chopped into groups of at most three, which helps arithmetic.
    """
    chars = list(text)
    classes = [_char_class(c) for c in chars]
    out: list[str] = []
    i, n = 0, len(chars)
    while i < n:
        cls = classes[i]
        if cls == "S":
            j = i
            while j < n and classes[j] == "S":
                j += 1
            if j - i == 1 and j < n:
                # attach the single separating space to the next run
                i = j
                continue
            out.append("".join(chars[i:j]))
            i = j
            continue
        # a one-space prefix that was skipped above is re-attached here
        start = i - 1 if (i > 0 and classes[i - 1] == "S" and (i - 1 == 0 or classes[i - 2] != "S")) else i
        if cls == "N":
            j = i
            while j < n and classes[j] == "N" and j - i < 3:
                j += 1
            out.append("".join(chars[start:j]))
            i = j
            continue
        j = i
        while j < n and classes[j] == cls and j - i < _MAX_RUN:
            j += 1
        out.append("".join(chars[start:j]))
        i = j
    return out


class ByteTokenizer:
    def __init__(self, merges: list[tuple[int, int]] | None = None,
                 specials: list[str] | None = None):
        self.specials = list(specials) if specials is not None else list(SPECIAL_TOKENS)
        self.merges = list(merges) if merges is not None else []
        self.special_to_id = {s: 256 + i for i, s in enumerate(self.specials)}
        self.id_to_special = {v: k for k, v in self.special_to_id.items()}
        self.merge_rank = {pair: rank for rank, pair in enumerate(self.merges)}
        self._build_token_bytes()

    # -- derived tables ----------------------------------------------------
    def _build_token_bytes(self) -> None:
        table: list[bytes] = [bytes([i]) for i in range(256)]
        for s in self.specials:
            table.append(s.encode("utf-8"))
        for left, right in self.merges:
            table.append(table[left] + table[right])
        self.token_bytes = table

    @property
    def vocab_size(self) -> int:
        return len(self.token_bytes)

    @property
    def eos_token_id(self) -> int:
        return self.special_to_id[EOS_TOKEN]

    @property
    def pad_token_id(self) -> int:
        return self.special_to_id[PAD_TOKEN]

    # -- encoding ----------------------------------------------------------
    def _bpe_bytes(self, data: bytes) -> list[int]:
        tokens = list(data)
        if len(tokens) < 2:
            return tokens
        while len(tokens) >= 2:
            best_pair, best_rank = None, None
            for a, b in zip(tokens, tokens[1:]):
                rank = self.merge_rank.get((a, b))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank, best_pair = rank, (a, b)
            if best_pair is None:
                break
            new_id = 256 + len(self.specials) + best_rank
            merged: list[int] = []
            i = 0
            while i < len(tokens):
                if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) == best_pair:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(tokens[i])
                    i += 1
            tokens = merged
        return tokens

    def encode(self, text: str, allowed_special: bool = True) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        pos = 0
        n = len(text)
        while pos < n:
            # find the earliest special token at or after pos
            hit_pos, hit_sp = -1, None
            if allowed_special:
                for sp in self.specials:
                    idx = text.find(sp, pos)
                    if idx != -1 and (hit_pos == -1 or idx < hit_pos):
                        hit_pos, hit_sp = idx, sp
            seg_end = hit_pos if hit_pos != -1 else n
            if seg_end > pos:
                for pre in pretokenize(text[pos:seg_end]):
                    ids.extend(self._bpe_bytes(pre.encode("utf-8")))
            if hit_sp is None:
                break
            ids.append(self.special_to_id[hit_sp])
            pos = hit_pos + len(hit_sp)
        return ids

    def decode(self, ids) -> str:
        buf = bytearray()
        for i in ids:
            i = int(i)
            if 0 <= i < len(self.token_bytes):
                buf.extend(self.token_bytes[i])
        return bytes(buf).decode("utf-8", errors="replace")

    # -- io ----------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "369ai-tokenizer-v1",
            "vocab_size": self.vocab_size,
            "specials": self.specials,
            "merges": [[int(a), int(b)] for a, b in self.merges],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n",
                        encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = [(int(a), int(b)) for a, b in data["merges"]]
        tok = cls(merges=merges, specials=list(data["specials"]))
        expected = data.get("vocab_size")
        if expected is not None and expected != tok.vocab_size:
            raise ValueError(f"tokenizer vocab_size mismatch: file says {expected}, "
                             f"rebuilt {tok.vocab_size}")
        return tok

    @classmethod
    def fresh(cls) -> "ByteTokenizer":
        """A tokenizer with only bytes + specials (encode falls back
        to per-byte tokens). Useful for unit tests / tiny smoke runs."""
        return cls()


def train_bpe(texts, vocab_size: int, min_pair_count: int = 2, seed: int = 0,
              logevery: int = 1000) -> ByteTokenizer:
    """Train byte-level BPE merges from an iterable of text strings.

    Returns a tokenizer whose ``vocab_size`` may be *smaller* than the
    target if the corpus runs out of repeated pairs -- check it and
    size the model's embedding layer from the tokenizer, not the wish.
    """
    random.Random(seed)  # deterministic tie-breaking is used instead of RNG
    word_freq: Counter[bytes] = Counter()
    for text in texts:
        if not text:
            continue
        for pre in pretokenize(text):
            word_freq[pre.encode("utf-8")] += 1
    if not word_freq:
        raise ValueError("no text to train a tokenizer on")

    words: list[list[int]] = [list(w) for w in word_freq.keys()]
    freqs: list[int] = list(word_freq.values())
    pair_counts: Counter[tuple[int, int]] = Counter()
    pair_words: dict[tuple[int, int], set[int]] = defaultdict(set)
    for wi, word in enumerate(words):
        f = freqs[wi]
        for pair in zip(word, word[1:]):
            pair_counts[pair] += f
            pair_words[pair].add(wi)

    def push(pair):
        c = pair_counts.get(pair, 0)
        if c > 0:
            heapq.heappush(heap, (-c, pair))

    heap: list[tuple[int, tuple[int, int]]] = []
    for pair in list(pair_counts):
        push(pair)

    merges: list[tuple[int, int]] = []
    base = 256 + len(SPECIAL_TOKENS)
    while base + len(merges) < vocab_size:
        best = None
        while heap:
            negc, pair = heapq.heappop(heap)
            if -negc == pair_counts.get(pair, 0) and -negc >= min_pair_count:
                best = pair
                break
        if best is None:
            break
        new_id = base + len(merges)
        merges.append(best)
        for wi in list(pair_words.get(best, ())):
            word = words[wi]
            if len(word) < 2:
                continue
            f = freqs[wi]
            # remove old pair contributions
            affected = set()
            for pair in zip(word, word[1:]):
                pair_counts[pair] -= f
                pair_words[pair].discard(wi)
                affected.add(pair)
            # merge (left-to-right, non-overlapping)
            merged: list[int] = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and (word[i], word[i + 1]) == best:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            words[wi] = merged
            for pair in zip(merged, merged[1:]):
                pair_counts[pair] += f
                pair_words[pair].add(wi)
                affected.add(pair)
            for pair in affected:
                push(pair)
        pair_counts.pop(best, None)
        pair_words.pop(best, None)
        if logevery and len(merges) % logevery == 0:
            print(f"  ...{len(merges)} merges (vocab {base + len(merges)})")
    return ByteTokenizer(merges=merges)

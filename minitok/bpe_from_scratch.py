"""Character-level byte-pair encoding (BPE) using only the standard library."""

from __future__ import annotations

import re
from collections import Counter

# A word keeps one leading space (" the"); merges never cross chunk boundaries.
_CHUNK = re.compile(r" ?\S+|\s+(?!\S)|\s+")


def _chunks(text: str) -> list[str]:
    return _CHUNK.findall(text)


def _merge_pair(symbols: list[str], a: str, b: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(symbols):
        if i + 1 < len(symbols) and symbols[i] == a and symbols[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(symbols[i])
            i += 1
    return out


def train_bpe(corpus: str, num_merges: int) -> list[tuple[str, str]]:
    words = Counter(_chunks(corpus))
    seqs = {w: list(w) for w in words}
    merges: list[tuple[str, str]] = []
    for _ in range(max(0, num_merges)):
        pairs: Counter[tuple[str, str]] = Counter()
        for w, freq in words.items():
            s = seqs[w]
            for x, y in zip(s, s[1:]):
                pairs[(x, y)] += freq
        if not pairs:
            break
        # Most frequent pair; ties go to the smallest pair so training is deterministic.
        best = min(pairs, key=lambda p: (-pairs[p], p))
        merges.append(best)
        for w in seqs:
            seqs[w] = _merge_pair(seqs[w], *best)
    return merges


def encode(text: str, merges: list[tuple[str, str]]) -> list[str]:
    tokens: list[str] = []
    for chunk in _chunks(text):
        symbols = list(chunk)
        # Replay the merges in the order they were learned.
        for a, b in merges:
            if len(symbols) < 2:
                break
            symbols = _merge_pair(symbols, a, b)
        tokens.extend(symbols)
    return tokens


def decode(tokens: list[str]) -> str:
    return "".join(tokens)

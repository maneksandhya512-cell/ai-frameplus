"""Small text utilities: tokenizing, set similarity, and BM25 keyword scoring.

Why BM25 next to CLIP? CLIP is good at "what does this picture show" but weak at
reading exact words (a SQL query, a variable name). OCR text + BM25 handles exact
words; CLIP handles diagrams and visual concepts. Search fuses both.
"""
from __future__ import annotations

import math
import re

# Words that carry no search value, including query filler like "find the slide".
STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "at", "to", "is", "are", "was", "were",
    "and", "or", "for", "with", "that", "this", "it", "as", "by", "be", "from",
    "me", "my", "i", "you", "we", "do", "does", "how", "what", "where", "when",
    "which", "who", "find", "show", "shows", "shown", "slide", "slides",
    "timestamp", "explaining", "explains", "explain", "writes", "write",
    "professor", "frame", "video", "at", "about",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS]


def jaccard(a: set[str], b: set[str]) -> float:
    """Overlap of two token sets in [0, 1]. Two empty sets count as identical."""
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


class BM25:
    """Minimal BM25 (Okapi) over a small in-memory corpus."""

    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(docs_tokens)
        self.doc_len = [len(d) for d in docs_tokens]
        self.avg_len = (sum(self.doc_len) / self.n) if self.n else 0.0
        self.tf = []
        df: dict[str, int] = {}
        for doc in docs_tokens:
            counts: dict[str, int] = {}
            for t in doc:
                counts[t] = counts.get(t, 0) + 1
            self.tf.append(counts)
            for t in counts:
                df[t] = df.get(t, 0) + 1
        self.idf = {
            t: math.log(1 + (self.n - d + 0.5) / (d + 0.5)) for t, d in df.items()
        }

    def score(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * self.n
        for i in range(self.n):
            if not self.doc_len[i]:
                continue
            norm = 1 - self.b + self.b * self.doc_len[i] / (self.avg_len or 1.0)
            for t in set(query_tokens):
                f = self.tf[i].get(t, 0)
                if f:
                    scores[i] += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * norm)
        return scores

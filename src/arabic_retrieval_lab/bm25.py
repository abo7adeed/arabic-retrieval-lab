"""Okapi BM25 over Arabic tokens."""

from __future__ import annotations

import math
from collections import Counter
from typing import Sequence


class BM25:
    def __init__(self, documents: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75):
        if not documents:
            raise ValueError("BM25 needs at least one document")
        self.k1, self.b = k1, b
        self.lengths = [len(document) for document in documents]
        self.average = sum(self.lengths) / len(self.lengths) or 1.0
        self.term_freqs = [Counter(document) for document in documents]
        self.postings: dict[str, dict[int, int]] = {}
        for index, freqs in enumerate(self.term_freqs):
            for term, freq in freqs.items():
                self.postings.setdefault(term, {})[index] = freq
        total = len(documents)
        self.idf = {
            term: math.log(1 + (total - len(posting) + 0.5) / (len(posting) + 0.5))
            for term, posting in self.postings.items()
        }
        self.norms = [self.k1 * (1 - self.b + self.b * length / self.average) for length in self.lengths]

    def search(self, query: Sequence[str], k: int = 10) -> list[tuple[int, float]]:
        scores: dict[int, float] = {}
        for term in set(query):
            posting = self.postings.get(term)
            if not posting:
                continue
            idf = self.idf[term]
            for index, freq in posting.items():
                scores[index] = scores.get(index, 0.0) + idf * (freq * (self.k1 + 1)) / (
                    freq + self.norms[index]
                )
        return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:k]

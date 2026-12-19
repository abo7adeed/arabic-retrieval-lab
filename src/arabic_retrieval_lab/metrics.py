"""Ranking metrics and paired bootstrap tests."""

from __future__ import annotations

import re
from typing import Sequence

import numpy as np

_ANSWER_NOISE = re.compile(r"[\u064B-\u0652\u0640]")


def mean(values: Sequence[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def normalize_answer(value: str) -> str:
    value = _ANSWER_NOISE.sub("", value)
    value = "".join("ا" if ch in "أإآ" else "ي" if ch == "ى" else ch for ch in value)
    return " ".join("".join(ch if ch.isalnum() or ch.isspace() else " " for ch in value).split())


def contains_answer(passage: str, answers: Sequence[str]) -> float:
    haystack = f" {normalize_answer(passage)} "
    return 1.0 if any(f" {normalize_answer(a)} " in haystack for a in answers if a) else 0.0


def bootstrap_ci(values: Sequence[float], iterations: int = 2000, alpha: float = 0.05, seed: int = 13) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    array = np.asarray(list(values), dtype=float)
    generator = np.random.default_rng(seed)
    sample = array[generator.integers(0, array.size, size=(iterations, array.size))]
    means = sample.mean(axis=1)
    return (float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2)))


def paired_bootstrap(a: Sequence[float], b: Sequence[float], iterations: int = 2000, seed: int = 13) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("paired samples must be the same non-empty length")
    diffs = np.asarray(list(a), dtype=float) - np.asarray(list(b), dtype=float)
    generator = np.random.default_rng(seed)
    signs = generator.choice(np.array([-1.0, 1.0]), size=(iterations, diffs.size))
    observed = abs(float(diffs.mean()))
    return float((np.abs((signs * diffs).mean(axis=1)) >= observed).mean())

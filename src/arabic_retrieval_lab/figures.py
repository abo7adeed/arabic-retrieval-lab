"""Figures for the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LABELS = {
    "raw": "Raw text",
    "basic": "Diacritics + tatweel",
    "orthographic": "+ alef, ya, digits",
    "orthographic_stop": "+ stopwords",
    "orthographic_stem": "+ light stemmer",
    "ta_marbuta": "+ ta marbuta",
    "query_only": "Queries only",
}


def recall_curve(payload: dict, path: Path) -> Path:
    cutoffs = [1, 5, 10]
    fig, ax = plt.subplots(figsize=(6.6, 4.0), dpi=160)
    for name in ("raw", "orthographic", "orthographic_stem", "query_only"):
        values = [payload["configs"][name]["metrics"][f"recall@{c}"] for c in cutoffs]
        ax.plot(cutoffs, values, marker="o", label=LABELS.get(name, name))
    ax.set_xlabel("k (passages retrieved)")
    ax.set_ylabel("Recall@k")
    ax.set_title("Arabic passage retrieval, 1,596 ArQuAD questions")
    ax.set_xticks(cutoffs)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def recall1_bars(payload: dict, path: Path) -> Path:
    names = [name for name in LABELS if name in payload["configs"]]
    values = [payload["configs"][name]["metrics"]["recall@1"] for name in names]
    lows = [payload["configs"][name]["recall@1_ci95"][0] for name in names]
    highs = [payload["configs"][name]["recall@1_ci95"][1] for name in names]
    errors = [[v - l for v, l in zip(values, lows)], [h - v for v, h in zip(values, highs)]]
    fig, ax = plt.subplots(figsize=(7.4, 3.9), dpi=160)
    bars = ax.bar(range(len(names)), values, yerr=errors, capsize=3, color="#2b6cb0")
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([LABELS[n] for n in names], rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Recall@1")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("What each normalisation rule is worth (95% CI)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path

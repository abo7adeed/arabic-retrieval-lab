"""Run every normalisation configuration over the ArQuAD passages and score it."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from .bm25 import BM25
from .config import CSV_PATH
from .data import Passage, Question, build, download, stats
from .metrics import bootstrap_ci, contains_answer, mean, paired_bootstrap
from .normalize import Normalizer

CUTOFFS = (1, 5, 10)
RAW = Normalizer(diacritics=False, tatweel=False, alef=False, ya=False, digits=False)


@dataclass(frozen=True)
class Config:
    name: str
    documents: Normalizer
    queries: Normalizer
    description: str


CONFIGS: tuple[Config, ...] = (
    Config("raw", RAW, RAW, "whitespace and punctuation only, the baseline"),
    Config(
        "basic",
        Normalizer(alef=False, ya=False, digits=False),
        Normalizer(alef=False, ya=False, digits=False),
        "diacritics and tatweel removed",
    ),
    Config("orthographic", Normalizer(), Normalizer(), "plus alef and ya unification and Arabic-Indic digits"),
    Config("orthographic_stop", Normalizer(stopwords=True), Normalizer(stopwords=True), "plus a stopword list"),
    Config("orthographic_stem", Normalizer(stem=True), Normalizer(stem=True), "plus the light stemmer"),
    Config("ta_marbuta", Normalizer(ta_marbuta=True), Normalizer(ta_marbuta=True), "plus ta marbuta mapped to ha"),
    Config("query_only", RAW, Normalizer(), "documents raw, queries normalised: the mismatch case"),
)


@dataclass
class Run:
    config: Config
    ranks: list[int | None] = field(default_factory=list)
    in_context: dict[str, list[float]] = field(default_factory=lambda: {"1": [], "5": []})

    def metrics(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for cutoff in CUTOFFS:
            out[f"recall@{cutoff}"] = mean(1.0 if r is not None and r < cutoff else 0.0 for r in self.ranks)
        out["mrr@10"] = mean(1.0 / (r + 1) if r is not None and r < 10 else 0.0 for r in self.ranks)
        out["answer_in_context@1"] = mean(self.in_context["1"])
        out["answer_in_context@5"] = mean(self.in_context["5"])
        return {key: round(value, 4) for key, value in out.items()}


def run_config(config: Config, passages: Sequence[Passage], questions: Sequence[Question]) -> Run:
    index = BM25([config.documents.tokens(passage.text) for passage in passages])
    texts = [passage.text for passage in passages]
    run = Run(config=config)
    for question in questions:
        ranked = index.search(config.queries.tokens(question.question), k=max(CUTOFFS))
        ids = [passages[i].doc_id for i, _ in ranked]
        run.ranks.append(ids.index(question.gold_doc_id) if question.gold_doc_id in ids else None)
        top = [texts[i] for i, _ in ranked[:5]]
        run.in_context["1"].append(contains_answer(top[0], question.answers) if top else 0.0)
        run.in_context["5"].append(float(any(contains_answer(t, question.answers) for t in top)))
    return run


def _hits(run: Run) -> list[float]:
    return [1.0 if r is not None and r < 1 else 0.0 for r in run.ranks]


def evaluate(configs: Sequence[Config] = CONFIGS) -> dict[str, object]:
    download(CSV_PATH)
    passages, questions = build(CSV_PATH)
    runs = {config.name: run_config(config, passages, questions) for config in configs}
    return {
        "corpus": stats(passages, questions),
        "configs": {
            name: {
                "description": run.config.description,
                "metrics": run.metrics(),
                "recall@1_ci95": [round(x, 4) for x in bootstrap_ci(_hits(run))],
            }
            for name, run in runs.items()
        },
        "comparisons": [
            {
                "a": name,
                "b": "raw",
                "delta_recall@1": round(mean(_hits(runs[name])) - mean(_hits(runs["raw"])), 4),
                "p_value": round(paired_bootstrap(_hits(runs[name]), _hits(runs["raw"])), 4),
            }
            for name in runs
            if name != "raw"
        ],
    }


def write_results(payload: dict[str, object], out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "metrics.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return path

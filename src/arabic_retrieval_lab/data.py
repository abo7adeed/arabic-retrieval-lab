"""Load ArQuAD and turn it into a passage retrieval task.

ArQuAD is distributed for research and evaluation only, with no right to
redistribute, so this repo downloads it at run time and keeps the converted
file out of version control.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ARQUAD_URL = "https://raw.githubusercontent.com/RashaMObeidat/ArQuAD/master/ArQuAD-dev.csv"
ENCODING = "cp1256"


@dataclass(frozen=True)
class Passage:
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Question:
    query_id: str
    question: str
    gold_doc_id: str
    answers: tuple[str, ...]


def download(destination: Path, url: str = ARQUAD_URL) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    with urllib.request.urlopen(url, timeout=120) as response:
        payload = response.read()
    if not payload:
        raise RuntimeError(f"empty response from {url}")
    destination.write_bytes(payload)
    return destination


def _doc_id(text: str) -> str:
    return "p-" + hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    raw = Path(csv_path).read_bytes().decode(ENCODING, errors="replace")
    return list(csv.DictReader(io.StringIO(raw)))


def build(csv_path: Path) -> tuple[list[Passage], list[Question]]:
    passages: dict[str, Passage] = {}
    questions: list[Question] = []
    for row in load_rows(csv_path):
        context = " ".join(row["context"].split())
        question = " ".join(row["question"].split())
        answer = " ".join(row["text"].split())
        if not context or not question:
            continue
        doc_id = _doc_id(context)
        passages.setdefault(doc_id, Passage(doc_id=doc_id, title=row.get("title", ""), text=context))
        questions.append(
            Question(
                query_id=row.get("id") or f"q{len(questions)}",
                question=question,
                gold_doc_id=doc_id,
                answers=(answer,) if answer else (),
            )
        )
    return list(passages.values()), questions


def write_jsonl(passages: list[Passage], questions: list[Question], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for passage in passages:
            handle.write(json.dumps({"type": "passage", "doc_id": passage.doc_id, "title": passage.title, "text": passage.text}, ensure_ascii=False) + "\n")
        for question in questions:
            handle.write(json.dumps({"type": "question", "query_id": question.query_id, "question": question.question, "gold_doc_id": question.gold_doc_id, "answers": list(question.answers)}, ensure_ascii=False) + "\n")
    return path


def stats(passages: list[Passage], questions: list[Question]) -> dict[str, object]:
    words = sum(len(p.text.split()) for p in passages)
    by_id = {p.doc_id: p.text for p in passages}
    answerable = sum(
        1 for q in questions if any(a in by_id.get(q.gold_doc_id, "") for a in q.answers)
    )
    return {
        "passages": len(passages),
        "questions": len(questions),
        "passage_words": words,
        "mean_passage_words": round(words / len(passages), 1) if passages else 0,
        "answers_found_in_gold_passage": answerable,
    }

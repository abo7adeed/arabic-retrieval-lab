"""Tests for the two figures the README embeds."""

from __future__ import annotations

import json

from arabic_retrieval_lab.figures import recall1_bars, recall_curve

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
NAMES = [
    "raw",
    "basic",
    "orthographic",
    "orthographic_stop",
    "orthographic_stem",
    "ta_marbuta",
    "query_only",
]


def _payload() -> dict:
    configs = {}
    for position, name in enumerate(NAMES):
        recall1 = 0.70 + position * 0.01
        configs[name] = {
            "metrics": {
                "recall@1": recall1,
                "recall@5": min(recall1 + 0.05, 1.0),
                "recall@10": min(recall1 + 0.08, 1.0),
            },
            "recall@1_ci95": [recall1 - 0.01, recall1 + 0.01],
        }
    return {"configs": configs}


def test_recall_curve_writes_a_png_and_creates_the_folder(tmp_path):
    path = tmp_path / "figures" / "recall-at-k.png"

    returned = recall_curve(_payload(), path)

    assert returned == path
    assert path.read_bytes()[:8] == PNG_MAGIC
    assert path.stat().st_size > 1000


def test_recall1_bars_writes_a_png_and_leaves_the_payload_alone(tmp_path):
    payload = _payload()
    before = json.dumps(payload, sort_keys=True)

    path = recall1_bars(payload, tmp_path / "figures" / "recall-at-1.png")

    assert path.read_bytes()[:8] == PNG_MAGIC
    assert json.dumps(payload, sort_keys=True) == before

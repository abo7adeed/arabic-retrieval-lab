import pytest

from arabic_retrieval_lab.bm25 import BM25
from arabic_retrieval_lab.metrics import bootstrap_ci, contains_answer, paired_bootstrap

DOCS = [["كتاب", "عربي"], ["قلم", "رصاص"], ["كتاب", "قلم"]]


def test_bm25_ranks_matching_first():
    ranked = BM25(DOCS).search(["كتاب"], k=3)
    assert ranked[0][0] in {0, 2}


def test_bm25_unknown_term_returns_nothing():
    assert BM25(DOCS).search(["سيارة"], k=3) == []


def test_bm25_respects_k():
    assert len(BM25(DOCS).search(["قلم"], k=1)) == 1


def test_bm25_rejects_empty_corpus():
    with pytest.raises(ValueError):
        BM25([])


def test_contains_answer_matches_across_alef_forms():
    assert contains_answer("ذهب أحمد إلى المدرسة", ["أحمد"]) == 1.0


def test_contains_answer_ignores_diacritics():
    assert contains_answer("كِتَابٌ جديد", ["كتاب"]) == 1.0


def test_contains_answer_rejects_missing():
    assert contains_answer("ذهب أحمد", ["خالد"]) == 0.0


def test_bootstrap_ci_brackets_mean():
    low, high = bootstrap_ci([1.0, 0.0] * 100, iterations=400)
    assert low < 0.5 < high


def test_paired_bootstrap_identical():
    values = [1.0, 0.0, 1.0]
    assert paired_bootstrap(values, values, iterations=200) == 1.0


def test_paired_bootstrap_detects_difference():
    a = [1.0] * 60 + [0.0] * 40
    b = [0.0] * 100
    assert paired_bootstrap(a, b, iterations=500) < 0.01

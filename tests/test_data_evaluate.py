import csv
import io

from arabic_retrieval_lab.data import build, stats
from arabic_retrieval_lab.evaluate import CONFIGS, evaluate, run_config
from arabic_retrieval_lab.normalize import Normalizer

ROWS = [
    {
        "context": "تميز علوم الأرض بين أربعة أغلفة وهي الغلاف الصخري والغلاف المائي.",
        "question": "كم غلافا في الطبيعة ؟",
        "answer_start": "0",
        "text": "أربعة أغلفة",
        "title": "علوم الأرض",
        "id": "q1",
    },
    {
        "context": "الكتاب العربي من أهم وسائل نقل المعرفة بين الشعوب.",
        "question": "ما أهم وسائل نقل المعرفة ؟",
        "answer_start": "0",
        "text": "الكتاب العربي",
        "title": "الكتاب",
        "id": "q2",
    },
    {
        "context": "المدرسة مؤسسة تعليمية يتعلم فيها الطلاب.",
        "question": "ما المؤسسة التعليمية ؟",
        "answer_start": "0",
        "text": "المدرسة",
        "title": "تعليم",
        "id": "q3",
    },
]


def write_fixture(tmp_path):
    path = tmp_path / "arquAD.csv"
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(ROWS[0]))
    writer.writeheader()
    writer.writerows(ROWS)
    path.write_bytes(buffer.getvalue().encode("cp1256"))
    return path


def test_build_reads_cp1256(tmp_path):
    passages, questions = build(write_fixture(tmp_path))
    assert len(passages) == 3 and len(questions) == 3
    assert "علوم الأرض" in passages[0].title


def test_build_links_question_to_its_passage(tmp_path):
    passages, questions = build(write_fixture(tmp_path))
    assert questions[0].gold_doc_id in {p.doc_id for p in passages}


def test_stats_counts_answers(tmp_path):
    passages, questions = build(write_fixture(tmp_path))
    assert stats(passages, questions)["answers_found_in_gold_passage"] == 3


def test_run_config_finds_the_gold_passage_in_the_top_ten(tmp_path):
    passages, questions = build(write_fixture(tmp_path))
    run = run_config(CONFIGS[2], passages, questions)
    assert run.ranks[1] is not None


def test_normalisation_does_not_change_perfect_results(tmp_path):
    passages, questions = build(write_fixture(tmp_path))
    raw = run_config(CONFIGS[0], passages, questions)
    full = run_config(CONFIGS[2], passages, questions)
    assert raw.metrics()["recall@1"] == full.metrics()["recall@1"]


def test_query_only_config_is_a_real_config():
    names = [config.name for config in CONFIGS]
    assert "query_only" in names and "raw" in names


def test_metrics_keys():
    from arabic_retrieval_lab.evaluate import Run

    run = Run(config=CONFIGS[0], ranks=[0, None, 2])
    metrics = run.metrics()
    assert metrics["recall@1"] == 0.3333 and metrics["recall@5"] == 0.6667


def test_evaluate_payload_shape(tmp_path, monkeypatch):
    import arabic_retrieval_lab.evaluate as evaluate_module

    monkeypatch.setattr(evaluate_module, "CSV_PATH", write_fixture(tmp_path))
    payload = evaluate_module.evaluate(CONFIGS[:2])
    assert set(payload["configs"]) == {"raw", "basic"}
    assert payload["corpus"]["questions"] == 3
    assert payload["comparisons"][0]["b"] == "raw"

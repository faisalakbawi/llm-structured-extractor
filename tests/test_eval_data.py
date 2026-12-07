"""Eval dataset sanity checks."""

import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "job_postings.json"


def load():
    return json.loads(DATA.read_text())


def test_shape_and_uniqueness():
    docs = load()
    assert len(docs) == 12
    ids = [d["id"] for d in docs]
    assert len(set(ids)) == len(ids)


def test_gold_records_validate_against_schema():
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from extractor import JobPosting

    for d in load():
        JobPosting.model_validate(d["gold"])


def test_remote_values_consistent_with_text():
    for d in load():
        remote = d["gold"]["remote"]
        text = d["text"].lower()
        assert remote in {"remote", "hybrid", "onsite"}
        assert remote in text or (remote == "remote" and "remote" in text)


def test_salary_range_order():
    for d in load():
        g = d["gold"]
        if g["salary_min"] is not None and g["salary_max"] is not None:
            assert g["salary_min"] <= g["salary_max"]

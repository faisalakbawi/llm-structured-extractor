"""Schema tests: pydantic models accept good data and reject bad data."""

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from extractor import JobPosting, Receipt  # noqa: E402

GOOD_JOB = {
    "title": "Backend Engineer",
    "company": "Contoso",
    "location": "Berlin",
    "remote": "hybrid",
    "salary_min": 70000,
    "salary_max": 90000,
    "skills": ["Python", "SQL"],
}


def test_job_posting_valid():
    job = JobPosting.model_validate(GOOD_JOB)
    assert job.remote == "hybrid"
    assert job.skills == ["Python", "SQL"]


def test_job_posting_salary_optional():
    data = {k: v for k, v in GOOD_JOB.items() if not k.startswith("salary")}
    job = JobPosting.model_validate(data)
    assert job.salary_min is None and job.salary_max is None


def test_job_posting_rejects_bad_remote():
    with pytest.raises(ValidationError):
        JobPosting.model_validate({**GOOD_JOB, "remote": "sometimes"})


def test_job_posting_rejects_missing_title():
    data = {k: v for k, v in GOOD_JOB.items() if k != "title"}
    with pytest.raises(ValidationError):
        JobPosting.model_validate(data)


def test_job_posting_rejects_string_salary():
    with pytest.raises(ValidationError):
        JobPosting.model_validate({**GOOD_JOB, "salary_min": "70,000"})


def test_receipt_valid():
    r = Receipt.model_validate(
        {"vendor": "Cafe", "date": "2026-12-01", "total": 12.5, "currency": "EUR", "items": ["coffee"]}
    )
    assert r.total == 12.5


def test_receipt_rejects_bad_currency():
    with pytest.raises(ValidationError):
        Receipt.model_validate(
            {"vendor": "Cafe", "date": "2026-12-01", "total": 12.5, "currency": "euros"}
        )

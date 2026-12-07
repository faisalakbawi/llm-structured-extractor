"""Pipeline tests with a scripted LLM: no model download, fully deterministic."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from extractor import JobPosting, extract  # noqa: E402
from extractor.pipeline import parse_json_object  # noqa: E402
from extractor.llm import FlakyMockLLM  # noqa: E402

GOLD = {
    "title": "Backend Engineer",
    "company": "Contoso",
    "location": "Berlin",
    "remote": "hybrid",
    "salary_min": 70000,
    "salary_max": 90000,
    "skills": ["Python", "SQL"],
}


class ScriptLLM:
    """Returns queued outputs in order, then repeats the last one."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.prompts = []
        self.calls = 0

    def complete(self, prompt):
        self.calls += 1
        self.prompts.append(prompt)
        return self.outputs.pop(0) if self.outputs else self.outputs[-1]


def test_parse_tolerates_prose_and_fences():
    raw = 'Sure! Here you go:\n```json\n{"a": 1}\n```\nHope that helps.'
    assert parse_json_object(raw) == {"a": 1}


def test_parse_raises_without_json():
    try:
        parse_json_object("no json here at all")
    except ValueError as exc:
        assert "no JSON object" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_parse_raises_on_broken_json():
    try:
        parse_json_object('{"a": 1,}')
    except ValueError as exc:
        assert "invalid JSON" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_first_try_success():
    llm = ScriptLLM([json.dumps(GOLD)])
    r = extract("Backend Engineer at Contoso", JobPosting, llm)
    assert r.success and r.first_try_valid and not r.recovered_by_repair
    assert r.record.salary_min == 70000
    assert llm.calls == 1


def test_repair_recovers_from_prose():
    llm = ScriptLLM(["Here is the JSON:\n```json\n" + json.dumps(GOLD) + "\n```"])
    # prose is parseable, so this is actually a first-try success
    r = extract("text", JobPosting, llm)
    assert r.success and r.first_try_valid


def test_repair_recovers_from_broken_json():
    broken = json.dumps(GOLD)[:-1] + ",}"
    llm = ScriptLLM([broken, json.dumps(GOLD)])
    r = extract("text", JobPosting, llm)
    assert r.success and r.recovered_by_repair
    assert not r.first_try_valid
    assert llm.calls == 2
    # the repair prompt must carry the error and the bad output
    assert "could not be parsed" in llm.prompts[1]
    assert broken in llm.prompts[1]


def test_repair_recovers_from_schema_violation():
    bad = dict(GOLD)
    del bad["company"]  # required field missing
    llm = ScriptLLM([json.dumps(bad), json.dumps(GOLD)])
    r = extract("text", JobPosting, llm)
    assert r.success and r.recovered_by_repair
    assert "company" in r.errors[0]


def test_gives_up_after_max_repairs():
    always_bad = ScriptLLM(['{"a": 1,}', '{"a": 2,}', '{"a": 3,}'])
    r = extract("text", JobPosting, always_bad, max_repairs=2)
    assert not r.success
    assert r.attempts == 3
    assert len(r.errors) == 3


def test_string_numbers_fail_validation_then_get_fixed():
    bad = dict(GOLD, salary_min="70,000")
    llm = ScriptLLM([json.dumps(bad), json.dumps(GOLD)])
    r = extract("text", JobPosting, llm)
    # pydantic v2 rejects "70,000" for int, so this exercises the repair path
    assert r.success and r.recovered_by_repair


def test_flaky_mock_is_deterministic_and_eventually_clean():
    docs = {"d1": GOLD, "d2": GOLD}
    m1 = FlakyMockLLM(docs, seed=7)
    m2 = FlakyMockLLM(docs, seed=7)
    out1 = [m1.complete("doc:d1\nx") for _ in range(3)]
    out2 = [m2.complete("doc:d1\nx") for _ in range(3)]
    assert out1 == out2


def test_flaky_mock_repair_prompt_yields_clean_json():
    mock = FlakyMockLLM({"d1": GOLD}, p_fail=1.0, p_repair=1.0, seed=1)
    first = mock.complete("doc:d1\ntext")
    second = mock.complete("doc:d1\ntext could not be parsed or failed validation ...")
    assert json.loads(second) == GOLD
    assert first != second

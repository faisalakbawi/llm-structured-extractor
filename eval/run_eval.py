"""Eval for the extraction pipeline.

Two backends:
- default (CI): FlakyMockLLM, a scripted generator with realistic failure
  modes, seeded and reproducible. Measures pipeline behavior: how often the
  first attempt yields a valid record, how often the repair loop recovers,
  and field accuracy of the final records.
- --real-model: TransformersLLM with a small local instruct model
  (Qwen/Qwen2.5-0.5B-Instruct by default). Slow on CPU; used for the honest
  local numbers quoted in the README, not in CI.

Metrics:
- valid_at_1: share of documents valid on the first attempt (no repair)
- valid_final: share valid after up to max_repairs repairs
- recovered: share of first-attempt failures that repair fixed
- field_accuracy: per-field exact match against gold, over successful
  extractions only (strings case-normalized, skills compared as sets)

Usage: python eval/run_eval.py [--real-model] [--gate VALID_MIN RECOVERED_MIN]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from extractor import JobPosting, extract  # noqa: E402
from extractor.llm import FlakyMockLLM  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "job_postings.json"
OUT = Path(__file__).resolve().parents[1] / "results" / "eval_results.json"
OUT_REAL = Path(__file__).resolve().parents[1] / "results" / "eval_results_real.json"

FIELDS = ["title", "company", "location", "remote", "salary_min", "salary_max", "skills"]


def field_match(pred, gold, name: str) -> bool:
    pv = getattr(pred, name)
    gv = gold[name]
    if name == "skills":
        return {s.lower() for s in pv} == {s.lower() for s in gv}
    if isinstance(pv, str) and isinstance(gv, str):
        return pv.strip().lower() == gv.strip().lower()
    return pv == gv


def run(backend_name: str, llm, use_doc_id: bool = True) -> dict:
    docs = json.loads(DATA.read_text())
    per_doc = []
    for doc in docs:
        # doc_id marks the document for the scripted mock backend; it is not
        # part of the real text and must not be sent to a real model
        result = extract(doc["text"], JobPosting, llm, max_repairs=2,
                         doc_id=doc["id"] if use_doc_id else None)
        fields = (
            {f: field_match(result.record, doc["gold"], f) for f in FIELDS}
            if result.success
            else {}
        )
        per_doc.append(
            {
                "id": doc["id"],
                "success": result.success,
                "attempts": result.attempts,
                "first_try_valid": result.first_try_valid,
                "recovered_by_repair": result.recovered_by_repair,
                "fields": fields,
            }
        )

    n = len(per_doc)
    first_fails = [d for d in per_doc if not d["first_try_valid"]]
    successes = [d for d in per_doc if d["success"]]
    field_acc = {
        f: round(sum(1 for d in successes if d["fields"].get(f)) / max(len(successes), 1), 4)
        for f in FIELDS
    }
    overall_field_acc = round(
        sum(sum(d["fields"].values()) for d in successes) / max(len(successes) * len(FIELDS), 1), 4
    )
    return {
        "backend": backend_name,
        "n_docs": n,
        "valid_at_1": round(sum(d["first_try_valid"] for d in per_doc) / n, 4),
        "valid_final": round(len(successes) / n, 4),
        "recovered": round(
            sum(d["recovered_by_repair"] for d in first_fails) / max(len(first_fails), 1), 4
        ),
        "mean_attempts": round(sum(d["attempts"] for d in per_doc) / n, 2),
        "field_accuracy_overall": overall_field_acc,
        "field_accuracy": field_acc,
        "per_doc": per_doc,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-model", action="store_true")
    parser.add_argument("--gate", nargs=2, type=float, metavar=("VALID_MIN", "RECOVERED_MIN"))
    args = parser.parse_args()

    docs = json.loads(DATA.read_text())
    if args.real_model:
        from extractor.llm import TransformersLLM

        report = run("transformers:Qwen/Qwen2.5-0.5B-Instruct", TransformersLLM(), use_doc_id=False)
        OUT_REAL.write_text(json.dumps(report, indent=2))
    else:
        mock = FlakyMockLLM({d["id"]: d["gold"] for d in docs}, p_fail=0.7, p_repair=0.8, seed=7)
        report = run("flaky-mock (scripted, seeded)", mock)
        OUT.write_text(json.dumps(report, indent=2))

    print(f"backend: {report['backend']}")
    print(f"documents: {report['n_docs']}")
    print(f"valid at first attempt: {report['valid_at_1']:.3f}")
    print(f"valid after repair loop: {report['valid_final']:.3f}")
    print(f"first-attempt failures recovered: {report['recovered']:.3f}")
    print(f"mean attempts: {report['mean_attempts']}")
    print(f"field accuracy (successful extractions): {report['field_accuracy_overall']:.3f}")
    for f, a in report["field_accuracy"].items():
        print(f"  {f}: {a:.3f}")

    if args.gate:
        valid_min, recovered_min = args.gate
        ok = report["valid_final"] >= valid_min and report["recovered"] >= recovered_min
        print(f"gate: valid_final>={valid_min} recovered>={recovered_min} -> {'PASS' if ok else 'FAIL'}")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

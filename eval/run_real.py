"""Chunked real-model eval runner: processes a slice of the dataset and
appends per-doc results to results/real_per_doc.jsonl. Exists because the
build machine is slow enough that a full 12-doc local-model run must be split.
Merge with eval/merge_real.py."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from extractor import JobPosting, extract  # noqa: E402
from extractor.llm import TransformersLLM  # noqa: E402
from run_eval import FIELDS, field_match  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "data" / "job_postings.json"
JSONL = Path(__file__).resolve().parents[1] / "results" / "real_per_doc.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    args = parser.parse_args()

    docs = json.loads(DATA.read_text())
    model = TransformersLLM()
    for doc in docs[args.start: args.start + args.count]:
        result = extract(doc["text"], JobPosting, model, max_repairs=2)
        fields = (
            {f: field_match(result.record, doc["gold"], f) for f in FIELDS}
            if result.success
            else {}
        )
        row = {
            "id": doc["id"],
            "success": result.success,
            "attempts": result.attempts,
            "first_try_valid": result.first_try_valid,
            "recovered_by_repair": result.recovered_by_repair,
            "errors": result.errors,
            "fields": fields,
        }
        with JSONL.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"{doc['id']}: success={result.success} attempts={result.attempts}", flush=True)


if __name__ == "__main__":
    main()

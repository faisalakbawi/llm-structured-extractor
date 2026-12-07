"""Merge chunked real-model per-doc results into results/eval_results_real.json."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_eval import FIELDS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
JSONL = ROOT / "results" / "real_per_doc.jsonl"
OUT = ROOT / "results" / "eval_results_real.json"


def main() -> None:
    rows = [json.loads(line) for line in JSONL.read_text().splitlines() if line.strip()]
    # keep the last record per doc id in case a chunk was re-run
    by_id = {r["id"]: r for r in rows}
    per_doc = [by_id[k] for k in sorted(by_id)]
    n = len(per_doc)
    first_fails = [d for d in per_doc if not d["first_try_valid"]]
    successes = [d for d in per_doc if d["success"]]
    field_acc = {
        f: round(sum(1 for d in successes if d["fields"].get(f)) / max(len(successes), 1), 4)
        for f in FIELDS
    }
    report = {
        "backend": "transformers:Qwen/Qwen2.5-0.5B-Instruct (local CPU run, chunked)",
        "n_docs": n,
        "valid_at_1": round(sum(d["first_try_valid"] for d in per_doc) / n, 4),
        "valid_final": round(len(successes) / n, 4),
        "recovered": round(
            sum(d["recovered_by_repair"] for d in first_fails) / max(len(first_fails), 1), 4
        ),
        "mean_attempts": round(sum(d["attempts"] for d in per_doc) / n, 2),
        "field_accuracy_overall": round(
            sum(sum(d["fields"].values()) for d in successes) / max(len(successes) * len(FIELDS), 1), 4
        ),
        "field_accuracy": field_acc,
        "per_doc": per_doc,
    }
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "per_doc"}, indent=2))


if __name__ == "__main__":
    main()

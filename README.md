# llm-structured-extractor

Extract structured, schema-validated records from unstructured text with an LLM: ask for JSON, parse it out of whatever the model returns, validate it with pydantic, and when validation fails, send the exact error back to the model in a repair prompt (up to 2 repairs). The pipeline is model-agnostic: the eval below runs once against a scripted generator (CI, deterministic) and once against a real small local model, Qwen2.5-0.5B-Instruct, so the difference between "the pipeline works" and "the model can follow schema feedback" is visible in numbers.

## How it works

1. `initial_prompt`: the text plus the target schema's fields and types, asking for one JSON object.
2. `parse_json_object`: finds the first `{...}` block in the raw output (tolerates prose and code fences) and parses it.
3. `pydantic` validation against `JobPosting` or `Receipt`.
4. On parse or validation failure: `repair_prompt` carries the bad output and the exact error, and the loop retries.

```python
from extractor import JobPosting, extract
from extractor.llm import TransformersLLM

result = extract(posting_text, JobPosting, TransformersLLM())
result.record          # a validated JobPosting, or None after 3 attempts
result.recovered_by_repair, result.attempts, result.errors
```

## Measured results

Eval set: 12 hand-written job postings with gold fields (`data/job_postings.json`). Full per-document detail in `results/eval_results.json` (mock) and `results/eval_results_real.json` (real model).

| metric | scripted mock (CI) | Qwen2.5-0.5B (local CPU) |
|---|---:|---:|
| valid at first attempt | 0.583 | 0.500 |
| valid after repair loop | 1.000 | 0.500 |
| first-attempt failures recovered | 1.000 | 0.000 |
| mean attempts per document | 1.42 | 2.00 |
| field accuracy (successful extractions) | 1.000 | 0.619 |

Per-field accuracy with the real model (over its 6 successful extractions): company 1.0, remote 1.0, skills 1.0, title 0.833, location 0.5, salary_min/max 0.0.

What this actually shows:

- **The pipeline does its job in both worlds.** With the scripted generator (which answers correctly when it behaves and fails in four realistic ways: prose around the JSON, string-typed numbers, missing required fields, broken syntax), the repair loop recovered 100% of first-attempt failures. These numbers measure the pipeline's mechanics, not a model's quality, and the README says so because the mock knows the gold answers.
- **A 0.5B model cannot always use the feedback.** All 6 real-model failures are the same mode: the `remote` field must be one of `remote | hybrid | onsite`, and the model writes a descriptive string ("hybrid, 2 days per week in our Berlin office") instead. The repair prompt quoted the exact pydantic error each time; the model repeated the same class of mistake on every retry. Recovery stayed 0.0. A repair loop only helps when the model can follow the feedback, and this one often cannot.
- **Validation caught everything.** No schema-invalid record was ever returned as a result: the 6 real-model successes are all schema-valid, and their errors are content errors (salary left null or wrong, location sometimes wrong), which validation cannot catch.
- Salary is the hardest field for the small model: it returned nulls or wrong values in every successful extraction.

## Honest limits

- The eval set is hand-written and self-authored, 12 documents: enough to show the mechanism and the failure mode, not to estimate production accuracy.
- The mock backend is scripted and knows the gold answers; its 1.000 numbers describe the pipeline, not any real LLM.
- The real-model numbers come from one small model (Qwen2.5-0.5B-Instruct, bf16, CPU) run once on a 2-core machine. A stronger model would score better; the point of this repo is the pipeline and the measurement, and the honest gap between the two backends.
- `recovered = 0.0` for the real model is partly a prompting limitation: a more forceful repair prompt (few-shot examples of the enum) might do better. That experiment was not run; it is stated, not claimed.

## Layout

- `src/extractor/schemas.py` - pydantic models (`JobPosting`, `Receipt`)
- `src/extractor/pipeline.py` - generate / parse / validate / repair loop
- `src/extractor/prompts.py` - initial and repair prompt templates
- `src/extractor/llm.py` - `LLMClient` protocol, `TransformersLLM` (local model), `FlakyMockLLM` (scripted)
- `eval/run_eval.py` - eval (mock by default, `--real-model` for the local model)
- `eval/run_real.py` + `eval/merge_real.py` - chunked local-model runner (the build machine is slow) and merger
- `data/job_postings.json` - 12 postings with gold records
- `tests/` - 22 tests, no model download needed

## Run it

```bash
pip install -r requirements.txt
python -m pytest tests/                    # 22 tests
python eval/run_eval.py                    # scripted mock, deterministic
python eval/run_eval.py --gate 0.9 0.8     # same, with CI gate
# optional, needs torch + transformers and ~1 GB RAM, slow on CPU:
python eval/run_eval.py --real-model
```

CI (GitHub Actions) runs the tests and the mock eval with the gate on every push.

Built with AI assistance.

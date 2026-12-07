"""The extraction pipeline: generate -> parse -> validate -> repair loop.

1. Ask the LLM for a JSON object matching the schema.
2. Parse the raw output: find the first {...} block (tolerates prose and
   code fences), then json.loads.
3. Validate with pydantic.
4. On any failure, send a repair prompt with the exact error and the bad
   output, up to max_repairs times.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Type

from pydantic import BaseModel, ValidationError

from .llm import LLMClient
from .prompts import initial_prompt, repair_prompt

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_object(raw: str) -> dict:
    """Extract and parse the first JSON object in an LLM output.

    Tolerates surrounding prose and markdown code fences. Raises ValueError
    when no parseable object exists.
    """
    match = _JSON_BLOCK.search(raw)
    if not match:
        raise ValueError("no JSON object found in output")
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc


@dataclass
class ExtractionResult:
    record: BaseModel | None
    attempts: int
    first_try_valid: bool
    recovered_by_repair: bool
    errors: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.record is not None


def extract(
    text: str,
    schema: Type[BaseModel],
    llm: LLMClient,
    max_repairs: int = 2,
    doc_id: str | None = None,
) -> ExtractionResult:
    """Extract a schema-validated record from text, repairing if needed."""
    body = text if doc_id is None else f"doc:{doc_id}\n{text}"
    errors: list[str] = []
    raw = llm.complete(initial_prompt(body, schema))
    attempts = 1

    for attempt in range(1 + max_repairs):
        try:
            data = parse_json_object(raw)
            record = schema.model_validate(data)
            return ExtractionResult(
                record=record,
                attempts=attempts,
                first_try_valid=(attempt == 0),
                recovered_by_repair=(attempt > 0),
                errors=errors,
            )
        except (ValueError, ValidationError) as exc:
            errors.append(str(exc)[:300])
            if attempt >= max_repairs:
                break
            raw = llm.complete(repair_prompt(body, schema, raw, errors[-1]))
            attempts += 1

    return ExtractionResult(
        record=None,
        attempts=attempts,
        first_try_valid=False,
        recovered_by_repair=False,
        errors=errors,
    )

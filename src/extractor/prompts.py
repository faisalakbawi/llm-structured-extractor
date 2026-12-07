"""Prompt construction for the extraction pipeline."""

from __future__ import annotations

import json
from typing import Type

from pydantic import BaseModel


def initial_prompt(text: str, schema: Type[BaseModel]) -> str:
    fields = {
        name: str(field.annotation)
        for name, field in schema.model_fields.items()
    }
    return (
        "Extract structured data from the text below. "
        "Answer with a single JSON object and nothing else.\n"
        f"Fields (JSON types, use null when absent): {json.dumps(fields)}\n\n"
        f"Text:\n{text}\n\nJSON:"
    )


def repair_prompt(text: str, schema: Type[BaseModel], bad_output: str, error: str) -> str:
    return (
        "Your previous answer could not be parsed or failed validation.\n"
        f"Validation error: {error}\n"
        f"Your previous answer:\n{bad_output}\n\n"
        "Fix it. Answer with a single valid JSON object and nothing else.\n"
        f"Original text:\n{text}\n\nJSON:"
    )

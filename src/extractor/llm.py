"""LLM client interface plus two backends.

TransformersLLM runs a small local instruct model (default Qwen2.5-0.5B-Instruct,
already tiny enough for CPU) and is used for the honest local numbers in the
README. FlakyMockLLM is a scripted generator with realistic failure modes
(prose around the JSON, string-typed numbers, missing fields, broken syntax)
that improves when the prompt carries repair feedback. It exists so the
pipeline logic can be tested and measured deterministically in CI without a
model download. The README says exactly which numbers come from which backend.
"""

from __future__ import annotations

import json
import random
from typing import Protocol


class LLMClient(Protocol):
    def complete(self, prompt: str) -> str:
        ...


class TransformersLLM:
    """Local instruct model via Hugging Face transformers, greedy decoding."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B-Instruct", max_new_tokens: int = 256) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self._pipe = None

    def _load(self) -> None:
        if self._pipe is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(self.model_name)
            # bfloat16 keeps the 0.5B model near 1 GB, which is what the
            # small build machine can hold in memory.
            model = AutoModelForCausalLM.from_pretrained(
                self.model_name, dtype=torch.bfloat16
            ).eval()
            self._pipe = (tok, model)

    def complete(self, prompt: str) -> str:
        self._load()
        tok, model = self._pipe
        messages = [{"role": "user", "content": prompt}]
        inputs = tok.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
        out = model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
        return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


class FlakyMockLLM:
    """Scripted generator. ``answers`` maps a document id to its gold record;
    the prompt must contain the marker ``doc:<id>`` (the eval adds it). On the
    first attempt for a document it emits one of the failure modes with
    probability ``p_fail``; on repair attempts (detected by the repair
    prompt's wording) it emits clean JSON with probability ``p_repair``.
    Seeded, so runs are reproducible.
    """

    def __init__(
        self,
        answers: dict[str, dict],
        p_fail: float = 0.7,
        p_repair: float = 0.8,
        seed: int = 7,
    ) -> None:
        self.answers = answers
        self.p_fail = p_fail
        self.p_repair = p_repair
        self._rng = random.Random(seed)
        self._attempts: dict[str, int] = {}
        self.calls = 0

    def _doc_id(self, prompt: str) -> str | None:
        for line in prompt.splitlines():
            line = line.strip()
            if line.startswith("doc:"):
                return line[4:].strip()
        return None

    def _broken(self, record: dict) -> str:
        mode = self._rng.choice(["prose", "string_number", "missing_field", "bad_syntax"])
        obj = dict(record)
        if mode == "prose":
            return "Here is the extracted data you asked for:\n```json\n" + json.dumps(obj) + "\n```\nI hope this helps!"
        if mode == "string_number":
            for key in ("salary_min", "salary_max", "total"):
                if obj.get(key) is not None:
                    obj[key] = f"{obj[key]:,}"
                    break
            return json.dumps(obj)
        if mode == "missing_field":
            required = [k for k in ("title", "company", "vendor") if k in obj]
            if required:
                del obj[required[0]]
                return json.dumps(obj)
            return json.dumps(obj)[:-1]  # fall through to bad syntax
        # bad syntax: trailing comma
        return json.dumps(obj)[:-1] + ",}"

    def complete(self, prompt: str) -> str:
        self.calls += 1
        doc_id = self._doc_id(prompt)
        if doc_id is None or doc_id not in self.answers:
            return "{}"
        record = self.answers[doc_id]
        is_repair = "could not be parsed or failed validation" in prompt
        attempt = self._attempts.get(doc_id, 0)
        self._attempts[doc_id] = attempt + 1

        if not is_repair and self._rng.random() < self.p_fail:
            return self._broken(record)
        if is_repair and self._rng.random() >= self.p_repair:
            return self._broken(record)
        return json.dumps(record)

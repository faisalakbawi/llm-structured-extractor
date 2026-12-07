"""Pydantic schemas for the extraction targets."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class JobPosting(BaseModel):
    title: str
    company: str
    location: str
    remote: Literal["remote", "hybrid", "onsite"]
    salary_min: int | None = Field(default=None, description="Annual minimum salary, integer, no currency symbols")
    salary_max: int | None = Field(default=None, description="Annual maximum salary, integer, no currency symbols")
    skills: list[str] = Field(default_factory=list)


class Receipt(BaseModel):
    vendor: str
    date: str = Field(description="Purchase date as YYYY-MM-DD")
    total: float = Field(description="Total amount paid")
    currency: str = Field(min_length=3, max_length=3, description="ISO 4217 currency code")
    items: list[str] = Field(default_factory=list)


SCHEMAS = {"job_posting": JobPosting, "receipt": Receipt}

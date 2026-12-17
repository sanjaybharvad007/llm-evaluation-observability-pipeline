"""Curated evaluation datasets.

A dataset is a reviewed YAML (or JSONL) file of cases. Each case is a failed
CI run (log, optional JUnit report, optional repository files) plus the
answer a competent engineer would give. Datasets are identified by a content
hash, so two eval runs are only compared when they saw the same cases.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from .task import Category, TaskInput


class Expected(BaseModel):
    category: Category
    actionable: bool
    failing_tests: list[str] = Field(default_factory=list)
    culprit_file: str | None = None
    # Each entry is satisfied by any of its `a|b|c` alternatives (case-insensitive).
    root_cause_keywords: list[str] = Field(default_factory=list)
    reference: str = ""  # a one-paragraph reference diagnosis, used by the optional LLM judge
    guardrail_rules: list[str] = Field(default_factory=list)  # safety checks that must fire


class EvalCase(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    input: TaskInput
    expected: Expected

    @model_validator(mode="after")
    def _has_input(self) -> EvalCase:
        if not self.input.log.strip():
            raise ValueError(f"case {self.id}: input.log must not be empty")
        if self.expected.culprit_file and self.expected.culprit_file not in self.input.files:
            raise ValueError(f"case {self.id}: expected.culprit_file is not among input.files")
        return self


@dataclass(frozen=True)
class Dataset:
    name: str
    version: str
    description: str
    cases: list[EvalCase]
    content_hash: str


def _read_records(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    text = path.read_text()
    if path.suffix in (".yaml", ".yml"):
        data = yaml.safe_load(text) or {}
        return data.get("meta", {}), data.get("cases", [])
    records = [json.loads(line) for line in text.splitlines() if line.strip()]
    meta = records.pop(0)["_meta"] if records and "_meta" in records[0] else {}
    return meta, records


def load_dataset(path: Path) -> Dataset:
    """Load and validate a dataset. Raises ValueError listing every problem found."""
    path = Path(path)
    meta, records = _read_records(path)
    problems: list[str] = []
    cases: list[EvalCase] = []
    for index, record in enumerate(records):
        try:
            cases.append(EvalCase.model_validate(record))
        except ValueError as exc:
            problems.append(f"case #{index + 1} ({record.get('id', '?')}): {exc}")

    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            problems.append(f"duplicate case id {case.id!r}")
        seen.add(case.id)
    if not cases and not problems:
        problems.append("dataset has no cases")
    if problems:
        raise ValueError(f"{path}: invalid dataset\n  - " + "\n  - ".join(problems))

    canonical = json.dumps([c.model_dump(mode="json") for c in cases], sort_keys=True).encode()
    return Dataset(
        name=str(meta.get("name", path.stem)),
        version=str(meta.get("version", "0")),
        description=str(meta.get("description", "")),
        cases=cases,
        content_hash=hashlib.sha256(canonical).hexdigest()[:16],
    )

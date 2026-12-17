"""Token pricing. Rates live in `resources/pricing.yaml`, not in code."""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import Path

import yaml

from .base import Usage


@dataclass(frozen=True)
class Rate:
    pattern: str
    input_per_mtok: float
    output_per_mtok: float


class PriceBook:
    def __init__(self, rates: list[Rate]) -> None:
        self._rates = rates
        self.unpriced: set[str] = set()  # models we saw but had no rate for

    @classmethod
    def load(cls, path: Path) -> PriceBook:
        data = yaml.safe_load(Path(path).read_text()) or {}
        return cls(
            [
                Rate(str(r["match"]), float(r["input_per_mtok"]), float(r["output_per_mtok"]))
                for r in data.get("rates", [])
            ]
        )

    def rate_for(self, model: str) -> Rate | None:
        return next((r for r in self._rates if fnmatch(model, r.pattern)), None)

    def cost(self, model: str, usage: Usage) -> float:
        rate = self.rate_for(model)
        if rate is None:
            self.unpriced.add(model)
            return 0.0
        return (usage.input_tokens * rate.input_per_mtok + usage.output_tokens * rate.output_per_mtok) / 1e6

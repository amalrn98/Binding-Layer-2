"""Shared schema and verdict helpers for Experiments E1 to E6 (Table 3)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Literal


@dataclass
class ExperimentResult:
    experiment_id: str
    title: str
    hypothesis: str
    verdict: Literal["SUPPORTED", "PARTIALLY_SUPPORTED", "REFUTED"]
    verdict_rationale: str
    backend_used: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    series: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

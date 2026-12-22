"""Cross-domain intuition (F + V) and fixed non-learning Instinct baseline (Section 4, Table 1, Fig. 5)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from binding_layer.schema.contracts import DomainForecast, ValuationOutput


@dataclass
class IntuitionHunch:
    """Joined cross-domain forecast + good/bad valuation delivered rapidly (Table 1)."""

    forecast_summary: Dict[str, float]
    valuation_score: float
    good_outcome: bool
    confidence: float
    source: str  # "intuition_fv" | "instinct_fixed"


class InstinctBaseline:
    """Fixed, non-learning single-cue reflex mapping (Table 1: does not learn, does not combine domains)."""

    def respond(self, forecast: DomainForecast) -> IntuitionHunch:
        # Pure fixed threshold reflex on physical risk only (blind to cross-domain synthesis!)
        alarm = forecast.physical_risk > 0.55
        score = -1.0 if alarm else 0.5
        return IntuitionHunch(
            forecast_summary={"physical_risk": forecast.physical_risk},
            valuation_score=score,
            good_outcome=not alarm,
            confidence=0.6,
            source="instinct_fixed",
        )


def combine_intuition_hunch(forecast: DomainForecast, valuation: ValuationOutput) -> IntuitionHunch:
    return IntuitionHunch(
        forecast_summary={
            "physical_risk": round(forecast.physical_risk, 4),
            "formal_risk": round(forecast.formal_risk, 4),
            "social_risk": round(forecast.social_risk, 4),
            "path_peak_hazard": round(forecast.path_peak_hazard, 4),
        },
        valuation_score=valuation.score,
        good_outcome=valuation.acceptable,
        confidence=valuation.confidence,
        source="intuition_fv",
    )

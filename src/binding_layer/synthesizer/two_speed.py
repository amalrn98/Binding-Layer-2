"""Two speeds of imagination and three-way discrepancy check (Section 3.4, Figure 3, Principle 5)."""

from __future__ import annotations

from typing import List, Optional, Tuple

from binding_layer.engines.gns_core import GNSImaginationCore
from binding_layer.engines.unified_exact import UnifiedExactSimulator
from binding_layer.schema.contracts import DiscrepancyReport, DomainForecast, ReasonerPrediction
from binding_layer.schema.scene import TypedScene


def compute_discrepancy(
    reasoner_pred: ReasonerPrediction,
    fast_forecast: DomainForecast,
    exact_forecast: Optional[DomainForecast] = None,
    rel_threshold: float = 0.25,
    abs_threshold: float = 0.22,
) -> DiscrepancyReport:
    """Compare the Reasoner prior, fast GNS core, and exact simulator (Principle 5)."""
    r_risk = reasoner_pred.predicted_hazard_score
    f_risk = max(fast_forecast.physical_risk, fast_forecast.formal_risk, fast_forecast.social_risk, fast_forecast.path_peak_hazard)
    r_vs_f = abs(r_risk - f_risk) + 0.5 * abs((1.0 - reasoner_pred.predicted_success_prob) - (1.0 - fast_forecast.success_prob))

    f_vs_e: Optional[float] = None
    r_vs_e: Optional[float] = None
    reasons: List[str] = []

    if exact_forecast is not None:
        e_risk = max(exact_forecast.physical_risk, exact_forecast.formal_risk, exact_forecast.social_risk, exact_forecast.path_peak_hazard)
        f_vs_e = abs(f_risk - e_risk) + 0.5 * abs((1.0 - fast_forecast.success_prob) - (1.0 - exact_forecast.success_prob))
        r_vs_e = abs(r_risk - e_risk) + 0.5 * abs((1.0 - reasoner_pred.predicted_success_prob) - (1.0 - exact_forecast.success_prob))

    max_d = max([d for d in (r_vs_f, f_vs_e, r_vs_e) if d is not None])
    flagged = False

    if r_vs_f > abs_threshold:
        reasons.append("reasoner_vs_fast_gap")
        flagged = True
    if f_vs_e is not None and f_vs_e > max(abs_threshold, rel_threshold * max(0.5, f_vs_e)):
        reasons.append("fast_vs_exact_gap")
        flagged = True
    if r_vs_e is not None and r_vs_e > abs_threshold:
        reasons.append("reasoner_vs_exact_gap")
        flagged = True
    if fast_forecast.uncertainty > 0.35:
        reasons.append("high_fast_core_uncertainty")
        flagged = True

    return DiscrepancyReport(
        reasoner_vs_fast=round(r_vs_f, 5),
        fast_vs_exact=round(f_vs_e, 5) if f_vs_e is not None else None,
        reasoner_vs_exact=round(r_vs_e, 5) if r_vs_e is not None else None,
        max_discrepancy=round(max_d, 5),
        flagged=flagged,
        flag_reasons=reasons,
    )


class TwoSpeedRunner:
    """Screens candidates quickly with the GNS core, then checks uncertain or surviving ones with the exact engine."""

    def __init__(
        self,
        fast_core: GNSImaginationCore,
        exact_sim: UnifiedExactSimulator,
        discrepancy_threshold_abs: float = 0.22,
        discrepancy_threshold_rel: float = 0.25,
    ) -> None:
        self.fast_core = fast_core
        self.exact_sim = exact_sim
        self.abs_threshold = discrepancy_threshold_abs
        self.rel_threshold = discrepancy_threshold_rel

    def run_single(
        self,
        scene: TypedScene,
        reasoner_pred: ReasonerPrediction,
        force_exact: bool = False,
        uncertainty_escalate: float = 0.20,
    ) -> Tuple[DomainForecast, Optional[DomainForecast], DiscrepancyReport]:
        fast_f = self.fast_core.simulate(scene)
        disc_initial = compute_discrepancy(reasoner_pred, fast_f, None, self.rel_threshold, self.abs_threshold)
        exact_f: Optional[DomainForecast] = None
        if force_exact or fast_f.uncertainty >= uncertainty_escalate or disc_initial.flagged:
            exact_f = self.exact_sim.simulate(scene)
            disc_final = compute_discrepancy(reasoner_pred, fast_f, exact_f, self.rel_threshold, self.abs_threshold)
            return fast_f, exact_f, disc_final
        return fast_f, None, disc_initial

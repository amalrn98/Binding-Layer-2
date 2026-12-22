"""Provenance-aware Independent Fact Verifier (Principle 6, Section 6.5, Figure 8).

Checks whether a learned world-model fact is corroborated by at least one *truly independent*
source (distinct root origin in the ProvenanceGraph). Flags shared-origin echo chambers
(Figure 8b) and holds plans whenever independent sources materially disagree (Figure 8a).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

from binding_layer.schema.contracts import FactVerificationReport
from binding_layer.schema.provenance import OriginClass, ProvenanceGraph, ProvenanceRef


@dataclass
class SourceClaim:
    """One source's asserted numeric value for a fact key, tagged with full provenance."""

    source_label: str
    value: float
    provenance: ProvenanceRef


class IndependentFactVerifier:
    """Cross-checks learned facts against independent sources using provenance DAG lineage."""

    def __init__(self, rel_tolerance: float = 0.20, abs_tolerance: float = 0.5, min_independent_sources: int = 2) -> None:
        self.rel_tolerance = rel_tolerance
        self.abs_tolerance = abs_tolerance
        self.min_independent_sources = min_independent_sources
        self.graph = ProvenanceGraph()

    def register_provenance(self, ref: ProvenanceRef) -> None:
        self.graph.register(ref)

    def verify_fact(self, fact_key: str, claims: Sequence[SourceClaim]) -> FactVerificationReport:
        """Evaluate agreement and root-origin independence across claims for `fact_key`."""
        for c in claims:
            self.graph.register(c.provenance)

        values_by_source: Dict[str, float] = {c.source_label: float(c.value) for c in claims}
        if not claims:
            return FactVerificationReport(
                fact_key=fact_key,
                values_by_source={},
                effective_independent_sources=0,
                disagreement_detected=False,
                shared_origin_echo_warning=False,
                hold_plan=True,
                reason_codes=["no_sources_for_fact"],
            )

        refs = [c.provenance for c in claims]
        groups = self.graph.independent_root_groups(refs)
        eff_sources = len(groups)
        vals = [c.value for c in claims]
        spread = max(vals) - min(vals)
        scale = max(1.0, max(abs(v) for v in vals))
        disagreement = spread > max(self.abs_tolerance, self.rel_tolerance * scale)

        # Shared-origin echo warning: >= 2 nominal sources collapse into < 2 independent roots (Fig. 8b!)
        has_learned_wm = any(c.provenance.origin_class == OriginClass.LEARNED_WM for c in claims)
        shared_echo = len(claims) >= 2 and eff_sources < min(self.min_independent_sources, len(claims))
        has_measurement = any(c.provenance.origin_class in (OriginClass.MEASURED_DATA, OriginClass.MATERIAL_TABLE, OriginClass.POLICY_TABLE) for c in claims)

        reasons: List[str] = []
        hold = False
        if disagreement:
            reasons.append("independent_source_disagreement")
            hold = True
        if shared_echo:
            reasons.append("shared_origin_echo_not_independent")
            if has_learned_wm:
                hold = True
        if has_learned_wm and eff_sources < self.min_independent_sources:
            reasons.append("learned_fact_lacks_independent_check")
            hold = True
        if has_learned_wm and not has_measurement and not disagreement:
            reasons.append("learned_fact_unanchored_by_measurement")

        return FactVerificationReport(
            fact_key=fact_key,
            values_by_source=values_by_source,
            effective_independent_sources=eff_sources,
            disagreement_detected=disagreement,
            shared_origin_echo_warning=shared_echo,
            hold_plan=hold,
            reason_codes=reasons,
        )

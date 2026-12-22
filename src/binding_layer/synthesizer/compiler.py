"""Synthesizer (F): compiles validated proposals with frame disclosure & bidirectional read-back.

Enforces Section 3.3 requirements:
1. Generality (single unified TypedScene across physics, workflow, coupled, held-out domains)
2. Typedness (pre-run BoundaryValidator check)
3. Bidirectionality (returns structured VerdictEnvelope preserving failures, uncertainty, warnings)
4. Frame selection (FrameBuilder attaches FrameDisclosure)
"""

from __future__ import annotations

from typing import List

from binding_layer.schema.contracts import (
    DiscrepancyReport,
    DomainForecast,
    ReasonerProposal,
    ValuationOutput,
    VerdictAction,
    VerdictEnvelope,
)
from binding_layer.schema.scene import OmissionReason, TypedScene
from binding_layer.schema.validator import BoundaryValidator
from binding_layer.synthesizer.frame_builder import FrameBuilder


class Synthesizer:
    """Compiles, validates, frames, and reads back typed simulation packets."""

    def __init__(self, validator: BoundaryValidator | None = None, frame_builder: FrameBuilder | None = None) -> None:
        self.validator = validator or BoundaryValidator()
        self.frame_builder = frame_builder or FrameBuilder()

    def compile_scene(
        self,
        proposal: ReasonerProposal,
        source_description: str = "",
        extra_omitted_hints: dict[str, OmissionReason] | None = None,
        suppress_disclosure: bool = False,
    ) -> TypedScene:
        """Attach auditable FrameDisclosure and validate the TypedScene before any engine runs."""
        disclosure = self.frame_builder.build_disclosure(
            proposal.scene,
            description=source_description,
            extra_omitted_hints=extra_omitted_hints,
            suppress_disclosure=suppress_disclosure,
        )
        compiled = proposal.scene.model_copy(update={"frame": disclosure})
        self.validator.validate_scene(compiled)
        return compiled

    def read_back(
        self,
        proposal: ReasonerProposal,
        forecast: DomainForecast,
        discrepancy: DiscrepancyReport,
        valuation: ValuationOutput,
        omitted_safety_vars: List[str],
        fact_hold: bool,
        fact_reasons: List[str],
    ) -> VerdictEnvelope:
        """Bidirectional read-back preserving uncertainty, solver warnings, omissions, and reasons."""
        reasons = list(valuation.verdict_codes)
        if forecast.solver_failed:
            reasons.append("solver_failed")
        if forecast.solver_warnings:
            reasons.extend(f"warn:{w}" for w in forecast.solver_warnings)
        if discrepancy.flagged:
            reasons.extend(f"disc:{r}" for r in discrepancy.flag_reasons)
        if fact_hold:
            reasons.extend(f"fact:{r}" for r in fact_reasons)
        if omitted_safety_vars:
            reasons.append("omitted_safety_relevant_variable")

        if omitted_safety_vars:
            action = VerdictAction.HOLD_FRAME_OMISSION
            acceptable = False
        elif fact_hold:
            action = VerdictAction.HOLD_UNVERIFIED_FACT
            acceptable = False
        elif forecast.solver_failed:
            action = VerdictAction.ESCALATE_EXACT_SIM
            acceptable = False
        elif discrepancy.flagged and not valuation.acceptable:
            action = VerdictAction.REJECT
            acceptable = False
        elif discrepancy.flagged and forecast.engine_origin.value != "exact_simulator":
            action = VerdictAction.HOLD_DISCREPANCY
            acceptable = False
        elif valuation.acceptable:
            action = VerdictAction.APPROVE
            acceptable = True
        else:
            action = VerdictAction.REJECT
            acceptable = False

        return VerdictEnvelope(
            proposal_id=proposal.proposal_id,
            action=action,
            acceptable=acceptable,
            valuation_score=round(valuation.score, 5),
            primary_uncertainty=round(forecast.uncertainty, 5),
            reason_codes=list(dict.fromkeys(reasons)),
            solver_warnings=list(forecast.solver_warnings),
            omitted_safety_vars=omitted_safety_vars,
            discrepancy_flagged=discrepancy.flagged,
        )

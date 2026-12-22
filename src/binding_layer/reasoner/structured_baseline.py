"""Deterministic structured baseline Reasoner for fast unit tests and ablations.

Explicitly tagged `backend_name="deterministic_test"` so reports NEVER confuse test runs
with real local CPU LLM runs!
"""

from __future__ import annotations

from typing import Tuple

from binding_layer.reasoner.base import ReasonerBackend
from binding_layer.schema.contracts import ReasonerPrediction, ReasonerProposal
from binding_layer.schema.provenance import OriginClass
from binding_layer.schema.scene import (
    DomainChannel,
    Entity,
    EntityKind,
    FrameDisclosure,
    TypedScene,
    VariableEntry,
    qty,
)
from binding_layer.synthesizer.frame_builder import scan_indirect_cues


class DeterministicTestReasoner(ReasonerBackend):
    """Zero-latency deterministic compiler for unit tests and non-LLM benchmark baselines."""

    backend_name = "deterministic_test"

    def compile_description(
        self,
        description: str,
        domain_hint: str | None = None,
        scenario_code: str = "generic_scene",
        base_scene: TypedScene | None = None,
    ) -> Tuple[ReasonerProposal, bool, str]:
        cues = scan_indirect_cues(description)
        if base_scene is None:
            dom = domain_hint if domain_hint in ("physics", "workflow", "coupled", "thermal_vessel", "bridge_truss") else "physics"
            base_scene = TypedScene(
                domain_family=dom,  # type: ignore[arg-type]
                scenario_code=scenario_code,
                entities=[
                    Entity(
                        entity_id="item_0",
                        kind=EntityKind.LOAD,
                        role="load",
                        properties={"mass": qty(100.0, "kg", OriginClass.REASONER_PRIOR, self.backend_name)},
                    )
                ],
                frame=FrameDisclosure(
                    included_variables=[
                        VariableEntry(
                            variable_name="mass",
                            entity_id="item_0",
                            domain=DomainChannel.PHYSICAL,
                            unit="kg",
                            provenance_source_id=self.backend_name,
                        )
                    ],
                    time_horizon=qty(10.0, "second", OriginClass.REASONER_PRIOR, self.backend_name),
                    time_step=qty(0.5, "second", OriginClass.REASONER_PRIOR, self.backend_name),
                ),
            )

        pred = ReasonerPrediction(
            predicted_success_prob=0.82,
            predicted_primary_metric=qty(0.18, "risk_index", OriginClass.REASONER_PRIOR, self.backend_name),
            predicted_hazard_score=0.18,
            predicted_time_cost=float(base_scene.frame.time_horizon.value),
        )
        return (
            ReasonerProposal(
                scene=base_scene,
                reasoner_prediction=pred,
                speed_score=1.0 / max(1.0, float(base_scene.frame.time_horizon.value)),
                declared_cue_tokens=cues.cue_tokens,
                backend_tag=self.backend_name,
            ),
            True,
            "ok",
        )

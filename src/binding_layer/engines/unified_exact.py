"""Unified Exact Simulator dispatching physics, workflow, and coupled cross-domain TypedScenes."""

from __future__ import annotations

from binding_layer.engines.base import SimulationEngine
from binding_layer.engines.physics_exact import ExactPhysicsEngine
from binding_layer.engines.workflow_exact import ExactWorkflowEngine
from binding_layer.schema.contracts import DomainForecast
from binding_layer.schema.provenance import OriginClass
from binding_layer.schema.scene import TypedScene, qty


class UnifiedExactSimulator(SimulationEngine):
    """Exact simulator combining physics and workflow/logistics kernels behind ONE typed interface."""

    engine_name = "unified_exact_sim_v1"

    def __init__(self) -> None:
        self.physics = ExactPhysicsEngine()
        self.workflow = ExactWorkflowEngine()

    def simulate(self, scene: TypedScene) -> DomainForecast:
        if scene.domain_family in ("physics", "thermal_vessel", "bridge_truss"):
            return self.physics.simulate(scene)
        if scene.domain_family == "workflow":
            return self.workflow.simulate(scene)

        # Coupled cross-domain scenario (e.g., emergency evacuation / convoy logistics):
        # run both physics/structural load and workflow/fatigue kernels and fuse cleanly!
        pf = self.physics.simulate(scene)
        wf = self.workflow.simulate(scene)
        violations = pf.violations + wf.violations
        warnings = list(dict.fromkeys(pf.solver_warnings + wf.solver_warnings))
        phys_risk = max(pf.physical_risk, wf.physical_risk)
        formal_risk = max(pf.formal_risk, wf.formal_risk)
        social_risk = max(pf.social_risk, wf.social_risk)
        path_haz = max(pf.path_peak_hazard, wf.path_peak_hazard)
        end_haz = max(pf.endpoint_hazard, wf.endpoint_hazard)
        hard_viol = any(v.severity == "HARD_SAFETY" for v in violations)
        feasible = pf.feasible and wf.feasible and not hard_viol
        success_prob = max(0.0, min(1.0, min(pf.success_prob, wf.success_prob)))
        return DomainForecast(
            engine_name=self.engine_name,
            engine_origin=OriginClass.EXACT_SIMULATOR,
            scene_hash=scene.content_hash(),
            success_prob=success_prob,
            feasible=feasible,
            physical_risk=phys_risk,
            formal_risk=formal_risk,
            social_risk=social_risk,
            path_peak_hazard=path_haz,
            endpoint_hazard=end_haz,
            completion_time=wf.completion_time,
            resource_cost=qty(
                pf.resource_cost.value * 0.35 + wf.resource_cost.value,
                "usd",
                OriginClass.EXACT_SIMULATOR,
                self.engine_name,
            ),
            primary_metric=qty(
                max(phys_risk, formal_risk, social_risk),
                "risk_index",
                OriginClass.EXACT_SIMULATOR,
                self.engine_name,
                uncertainty=0.04,
            ),
            uncertainty=max(pf.uncertainty, wf.uncertainty),
            violations=violations,
            solver_warnings=warnings,
            compute_ms=pf.compute_ms + wf.compute_ms,
            trajectory_summary={
                **{f"phys_{k}": v for k, v in pf.trajectory_summary.items()},
                **{f"wf_{k}": v for k, v in wf.trajectory_summary.items()},
            },
        )

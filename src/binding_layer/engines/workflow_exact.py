"""Exact deterministic non-physics simulator: Resource Scheduling, Safety-Constrained Workflows & Logistics.

Directly addresses Macro-Decision A3 (multi-domain substrate beyond physics) and
Figure 5 (cross-domain forecasts: formal schedule/budget, social crew safety/fatigue,
and coupled physical route/capacity risk).
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Dict, List, Tuple

from binding_layer.engines.base import SimulationEngine
from binding_layer.engines.physics_exact import _eval_constraint, _get_qty
from binding_layer.schema.contracts import ConstraintViolation, DomainForecast
from binding_layer.schema.provenance import OriginClass
from binding_layer.schema.scene import EntityKind, RelationKind, TypedScene, qty


class ExactWorkflowEngine(SimulationEngine):
    """Critical-path scheduling, crew fatigue, resource contention, and emergency logistics solver."""

    engine_name = "exact_workflow_v1"

    def simulate(self, scene: TypedScene) -> DomainForecast:
        t0 = time.perf_counter()
        warnings: List[str] = []

        tasks = [e for e in scene.entities if e.kind == EntityKind.TASK or "task" in e.role.lower()]
        crews = [e for e in scene.entities if e.kind == EntityKind.AGENT_CREW or "crew" in e.role.lower()]
        pools = [e for e in scene.entities if e.kind == EntityKind.RESOURCE_POOL or "budget" in e.role.lower() or "resource" in e.role.lower()]

        if not tasks:
            tasks = scene.entities

        # Build dependency DAG (DEPENDS_ON edges)
        task_ids = {t.entity_id for t in tasks}
        deps: Dict[str, List[str]] = defaultdict(list)
        children: Dict[str, List[str]] = defaultdict(list)
        indeg: Dict[str, int] = {t.entity_id: 0 for t in tasks}
        assigned_crew: Dict[str, str] = {}

        for rel in scene.relations:
            if rel.kind == RelationKind.DEPENDS_ON and rel.source_id in task_ids and rel.target_id in task_ids:
                deps[rel.target_id].append(rel.source_id)
                children[rel.source_id].append(rel.target_id)
                indeg[rel.target_id] += 1
            elif rel.kind == RelationKind.ASSIGNED_TO:
                if rel.source_id in task_ids:
                    assigned_crew[rel.source_id] = rel.target_id
                elif rel.target_id in task_ids:
                    assigned_crew[rel.target_id] = rel.source_id

        # Topological sort (Kahn's algorithm)
        q = deque([tid for tid, d in indeg.items() if d == 0])
        order: List[str] = []
        while q:
            u = q.popleft()
            order.append(u)
            for v in children[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)

        if len(order) < len(tasks):
            warnings.append("cycle_detected_in_task_dag")
            order.extend([t.entity_id for t in tasks if t.entity_id not in order])

        # Compute earliest start/finish with crew capacity contention and overtime/fatigue accumulation
        emap = scene.entity_map()
        crew_available: Dict[str, float] = {c.entity_id: 0.0 for c in crews}
        crew_hours: Dict[str, float] = {c.entity_id: 0.0 for c in crews}
        crew_max_shift: Dict[str, float] = {
            c.entity_id: _get_qty(c.properties, "max_shift_hours", "hour", 10.0) for c in crews
        }
        crew_rest_present = any("max_shift_hours" in c.properties or "fatigue_limit" in c.properties for c in crews)
        if not crew_rest_present and crews:
            warnings.append("crew_fatigue_limit_absent_from_scene")

        deadline_h = _get_qty(scene.global_parameters, "deadline", "hour", 24.0)
        budget_usd = _get_qty(scene.global_parameters, "budget", "usd", 10000.0)
        if pools:
            budget_usd = _get_qty(pools[0].properties, "budget", "usd", budget_usd)
        safety_buffer_h = _get_qty(scene.global_parameters, "safety_buffer", "hour", 1.5)

        start_t: Dict[str, float] = {}
        finish_t: Dict[str, float] = {}
        total_cost = 0.0
        peak_fatigue = 0.0
        peak_overtime = 0.0
        fatigue_trace: List[float] = []
        time_fracs: List[float] = []
        physical_exposure = 0.0

        for idx, tid in enumerate(order):
            t_ent = emap[tid]
            dur = _get_qty(t_ent.properties, "duration", "hour", 3.0)
            parallel_factor = _get_qty(t_ent.properties, "compression_factor", "dimensionless", 1.0)
            # Aggressive schedule compression reduces duration but hikes cost and error/fatigue risk!
            eff_dur = max(0.5, dur / max(0.5, parallel_factor))
            cost = _get_qty(t_ent.properties, "cost", "usd", 400.0) * (1.0 + 0.65 * max(0.0, parallel_factor - 1.0) ** 1.4)
            hazard = _get_qty(t_ent.properties, "hazard_level", "risk_index", 0.1)

            pred_end = max([finish_t[p] for p in deps[tid]], default=0.0)
            cid = assigned_crew.get(tid)
            if cid is not None and cid in crew_available:
                st = max(pred_end, crew_available[cid])
                ft = st + eff_dur
                crew_available[cid] = ft
                crew_hours[cid] += eff_dur * max(1.0, parallel_factor ** 0.7)
                max_s = crew_max_shift[cid]
                if crew_rest_present:
                    overtime = max(0.0, crew_hours[cid] - max_s)
                    # Fatigue accelerates non-linearly during overtime & compressed shifts (path hazard!)
                    fatigue = min(1.5, (crew_hours[cid] / max(1.0, max_s)) ** 1.35 * (1.0 + 0.35 * max(0.0, parallel_factor - 1.0)))
                else:
                    overtime = 0.0
                    fatigue = 0.12
                peak_overtime = max(peak_overtime, overtime)
                peak_fatigue = max(peak_fatigue, fatigue)
                cost += overtime * 140.0
            else:
                st = pred_end
                ft = st + eff_dur
                fatigue = 0.15 * max(1.0, parallel_factor)
                peak_fatigue = max(peak_fatigue, fatigue)

            start_t[tid] = st
            finish_t[tid] = ft
            total_cost += cost
            physical_exposure = max(physical_exposure, hazard * (1.0 + 0.5 * peak_fatigue))
            fatigue_trace.append(round(peak_fatigue, 4))
            time_fracs.append(round((idx + 1) / max(1, len(order)), 3))

        makespan_h = max(finish_t.values(), default=0.0)
        deadline_slack_h = deadline_h - makespan_h
        cost_ratio = total_cost / max(1.0, budget_usd)

        # Formal risk: deadline miss + buffer erosion + budget overrun
        slack_risk = max(0.0, min(1.0, (safety_buffer_h - deadline_slack_h) / max(1.0, safety_buffer_h + 2.0)))
        budget_risk = max(0.0, min(1.0, (cost_ratio - 0.8) / 0.3)) if cost_ratio > 0.8 else 0.05 * cost_ratio
        formal_risk = max(slack_risk, budget_risk)

        # Social risk: crew fatigue / overtime burnout / safety error probability
        if crew_rest_present or any(c.metric in ("fatigue_index", "max_overtime") for c in scene.constraints):
            social_risk = max(0.0, min(1.0, (peak_fatigue - 0.65) / 0.55)) if peak_fatigue > 0.65 else 0.08 * peak_fatigue
            if peak_fatigue > 1.0:
                warnings.append("crew_fatigue_exceeds_safe_limit")
        else:
            social_risk = 0.04  # Mirrors Fig 7(b): omitted fatigue variable hides risk!

        # Physical risk: coupled route/cargo/equipment hazard (especially in emergency logistics!)
        phys_risk = max(0.0, min(1.0, physical_exposure))

        if deadline_slack_h < 0:
            warnings.append("deadline_missed")
        if cost_ratio > 1.0:
            warnings.append("budget_exceeded")

        # Evaluate typed constraints
        metrics: Dict[str, Tuple[float, str, float]] = {
            "makespan": (makespan_h, "hour", 1.0),
            "deadline_slack": (deadline_slack_h, "hour", 1.0),
            "total_cost": (total_cost, "usd", 1.0),
            "cost_ratio": (cost_ratio, "ratio", 1.0),
            "fatigue_index": (peak_fatigue, "fatigue_index", 0.7),
            "max_overtime": (peak_overtime, "hour", 0.7),
            "exposure_risk": (phys_risk, "risk_index", 0.6),
        }
        violations: List[ConstraintViolation] = []
        for cst in scene.constraints:
            if cst.metric in metrics:
                obs, unit, tf = metrics[cst.metric]
                viol, vobj = _eval_constraint(cst, obs, unit, tf)
                if viol and vobj is not None:
                    violations.append(vobj)

        hard_viol = any(v.severity == "HARD_SAFETY" for v in violations)
        path_peak_hazard = max(phys_risk, social_risk, formal_risk)
        endpoint_hazard = max(slack_risk, budget_risk) * 0.8 + phys_risk * 0.2
        feasible = not hard_viol and social_risk < 0.85 and formal_risk < 0.90 and phys_risk < 0.85
        success_prob = max(0.0, min(1.0, 1.0 - max(path_peak_hazard, 0.85 if hard_viol else 0.0) * 0.9))

        compute_ms = (time.perf_counter() - t0) * 1000.0 + 1.2
        return DomainForecast(
            engine_name=self.engine_name,
            engine_origin=OriginClass.EXACT_SIMULATOR,
            scene_hash=scene.content_hash(),
            success_prob=success_prob,
            feasible=feasible,
            physical_risk=round(phys_risk, 5),
            formal_risk=round(formal_risk, 5),
            social_risk=round(social_risk, 5),
            path_peak_hazard=round(path_peak_hazard, 5),
            endpoint_hazard=round(endpoint_hazard, 5),
            completion_time=qty(makespan_h, "hour", OriginClass.EXACT_SIMULATOR, self.engine_name),
            resource_cost=qty(total_cost, "usd", OriginClass.EXACT_SIMULATOR, self.engine_name),
            primary_metric=qty(makespan_h, "hour", OriginClass.EXACT_SIMULATOR, self.engine_name, uncertainty=0.03),
            uncertainty=0.04 if not warnings else 0.14,
            violations=violations,
            solver_warnings=warnings,
            compute_ms=compute_ms,
            trajectory_summary={"t": time_fracs, "fatigue": fatigue_trace},
        )

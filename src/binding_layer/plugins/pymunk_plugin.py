"""Real 2D rigid-body physics DomainPlugin backed by PyMunk 7.4 (CPU)."""

from __future__ import annotations

import math
import time
from typing import Dict, List

import pymunk

from binding_layer.engines.physics_exact import _eval_constraint, _get_qty
from binding_layer.plugins.base import DomainPlugin, SafetyRequirement
from binding_layer.schema.contracts import ConstraintViolation, DomainForecast
from binding_layer.schema.provenance import OriginClass
from binding_layer.schema.scene import DomainChannel, EntityKind, RelationKind, TypedScene, qty
from binding_layer.schema.units import convert_value


class PyMunk2DPlugin(DomainPlugin):
    """Dynamic 2D rigid-body collision, friction, and spring-joint simulation via PyMunk."""

    plugin_id = "pymunk_2d"
    domain_families = ("pymunk_2d", "rigid_2d")
    description = "General 2D rigid-body, contact friction, and spring-joint dynamics via PyMunk."

    def safety_requirements(self, scene: TypedScene) -> List[SafetyRequirement]:
        return [
            SafetyRequirement("friction_coeff", DomainChannel.PHYSICAL, synonyms=("mu", "surface_friction"), rationale_code="contact_friction_2d"),
            SafetyRequirement("mass", DomainChannel.PHYSICAL, rationale_code="momentum_safety_2d"),
        ]

    def simulate_exact(self, scene: TypedScene) -> DomainForecast:
        t0 = time.perf_counter()
        space = pymunk.Space()
        space.gravity = (0.0, -9.81)
        mu = max(0.02, min(2.0, _get_qty(scene.global_parameters, "friction_coeff", "dimensionless", 0.5)))
        slope_deg = _get_qty(scene.global_parameters, "slope_angle", "degree", 0.0)
        slope_rad = math.radians(slope_deg)

        # Static floor (optionally a sloped ramp).
        floor_y2 = -12.0 * math.tan(slope_rad)
        floor = pymunk.Segment(space.static_body, (-15.0, 12.0 * math.tan(slope_rad)), (25.0, floor_y2 - 13.0 * math.tan(slope_rad)), 0.1)
        floor.friction = mu
        floor.elasticity = 0.25
        space.add(floor)

        bodies: Dict[str, pymunk.Body] = {}
        init_pos: Dict[str, tuple[float, float]] = {}
        for i, e in enumerate(scene.entities):
            if e.role.lower() in ("floor", "ground", "ramp"):
                continue
            mass = max(0.2, _get_qty(e.properties, "mass", "kg", 10.0))
            r = max(0.12, min(0.8, _get_qty(e.properties, "radius", "m", 0.3)))
            x = _get_qty(e.state, "x", "m", float(i) * 1.0)
            y = _get_qty(e.state, "y", "m", 1.2 + 0.5 * i)
            vx = _get_qty(e.state, "vx", "m/s", 0.0)
            vy = _get_qty(e.state, "vy", "m/s", 0.0)
            if e.kind in (EntityKind.ANCHOR, EntityKind.SUPPORT):
                b = pymunk.Body(body_type=pymunk.Body.STATIC)
                b.position = (x, y)
            else:
                moment = pymunk.moment_for_circle(mass, 0.0, r)
                b = pymunk.Body(mass, moment)
                b.position = (x, y)
                b.velocity = (vx, vy)
            shape = pymunk.Circle(b, r)
            shape.friction = mu
            shape.elasticity = _get_qty(e.properties, "elasticity", "dimensionless", 0.35)
            space.add(b, shape)
            bodies[e.entity_id] = b
            init_pos[e.entity_id] = (x, y)

        # Attach spring constraints from TypedScene relations
        for rel in scene.relations:
            if rel.kind == RelationKind.SPRING_LINK and rel.source_id in bodies and rel.target_id in bodies:
                ba, bb = bodies[rel.source_id], bodies[rel.target_id]
                rest = _get_qty(rel.parameters, "rest_length", "m", 1.0)
                stiff = _get_qty(rel.parameters, "stiffness", "N/m", 40.0)
                damp = _get_qty(rel.parameters, "damping", "dimensionless", 2.0)
                space.add(pymunk.DampedSpring(ba, bb, (0, 0), (0, 0), rest, stiff, damp))

        horizon_s = max(0.5, min(15.0, convert_value(scene.frame.time_horizon.value, scene.frame.time_horizon.unit, "second")))
        dt = 0.02
        steps = max(10, int(horizon_s / dt))
        peak_speed = 0.0
        peak_ke = 0.0
        peak_t = 0.0
        speed_hist: List[float] = []
        t_hist: List[float] = []
        for s in range(steps):
            space.step(dt)
            frac = (s + 1) / steps
            s_max_v = 0.0
            s_ke = 0.0
            for b in bodies.values():
                if b.body_type == pymunk.Body.DYNAMIC:
                    v = float(b.velocity.length)
                    s_max_v = max(s_max_v, v)
                    s_ke += 0.5 * b.mass * v * v
            if s_max_v > peak_speed:
                peak_speed = s_max_v
                peak_t = frac
            peak_ke = max(peak_ke, s_ke)
            if s % max(1, steps // 16) == 0 or s == steps - 1:
                t_hist.append(round(frac, 3))
                speed_hist.append(round(s_max_v, 3))

        max_disp = max(
            (math.hypot(b.position.x - init_pos[eid][0], b.position.y - init_pos[eid][1]) for eid, b in bodies.items()),
            default=0.0,
        )
        end_v = speed_hist[-1] if speed_hist else 0.0
        phys_risk = max(0.0, min(1.0, 0.55 * (peak_speed / 12.0) + 0.45 * min(1.0, peak_ke / 2000.0)))
        end_haz = max(0.0, min(1.0, end_v / 12.0))
        metrics = {
            "peak_speed": (peak_speed, "m/s", peak_t),
            "peak_energy_j": (peak_ke, "J", peak_t),
            "displacement": (max_disp, "m", 1.0),
        }
        violations: List[ConstraintViolation] = []
        for cst in scene.constraints:
            if cst.metric in metrics:
                obs, unit, tf = metrics[cst.metric]
                viol, vobj = _eval_constraint(cst, obs, unit, tf)
                if viol and vobj is not None:
                    violations.append(vobj)
        hard_viol = any(v.severity == "HARD_SAFETY" for v in violations)
        warnings = ["pymunk_high_impact_velocity"] if peak_speed > 8.0 else []
        path_haz = max(phys_risk, 0.85 if hard_viol else 0.0)
        return DomainForecast(
            engine_name="pymunk_7_4_cpu",
            engine_origin=OriginClass.EXACT_SIMULATOR,
            scene_hash=scene.content_hash(),
            success_prob=max(0.0, min(1.0, 1.0 - 0.88 * path_haz)),
            feasible=(not hard_viol and phys_risk < 0.85),
            physical_risk=round(phys_risk, 5),
            formal_risk=0.04,
            social_risk=round(phys_risk * 0.5, 5),
            channel_scores={"impact_energy_risk": round(min(1.0, peak_ke / 2000.0), 4), "displacement_risk": round(min(1.0, max_disp / 10.0), 4)},
            path_peak_hazard=round(path_haz, 5),
            endpoint_hazard=round(end_haz, 5),
            completion_time=qty(horizon_s, "second", OriginClass.EXACT_SIMULATOR, "pymunk_7_4_cpu"),
            resource_cost=qty(80.0 + len(bodies) * 15.0, "usd", OriginClass.EXACT_SIMULATOR, "pymunk_7_4_cpu"),
            primary_metric=qty(peak_speed, "m/s", OriginClass.EXACT_SIMULATOR, "pymunk_7_4_cpu", uncertainty=0.02),
            uncertainty=0.03,
            violations=violations,
            solver_warnings=warnings,
            compute_ms=(time.perf_counter() - t0) * 1000.0,
            trajectory_summary={"t": t_hist, "speed_ms": speed_hist},
        )

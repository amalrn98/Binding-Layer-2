"""Multi-domain scenario generators across Physics, Workflow/Scheduling, Coupled Logistics, and Held-Out Domains.

Includes natural-language descriptions (explicit AND indirect-cue versions for E1 & E4!)
paired with exact ground-truth `TypedScene` definitions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from binding_layer.schema.provenance import OriginClass, make_provenance
from binding_layer.schema.scene import (
    Constraint,
    DomainChannel,
    Entity,
    EntityKind,
    FrameDisclosure,
    Relation,
    RelationKind,
    TypedScene,
    VariableEntry,
    qty,
)


@dataclass
class ScenarioSample:
    """Pairs an open-ended natural-language description with its hand-built ground-truth TypedScene."""

    sample_id: str
    domain_family: str
    scenario_code: str
    description: str
    ground_truth_scene: TypedScene
    omitted_var_name: Optional[str] = None
    indirect_cue_present: bool = False
    is_unsafe_ground_truth: bool = False


def _base_frame(horizon: float, unit: str, var_names: List[tuple[str, DomainChannel, str]]) -> FrameDisclosure:
    return FrameDisclosure(
        included_variables=[
            VariableEntry(variable_name=n, domain=d, unit=u, provenance_source_id="hand_built")
            for n, d, u in var_names
        ],
        time_horizon=qty(horizon, unit, OriginClass.HUMAN_SPEC, "hand_built"),
        time_step=qty(max(0.1, horizon / 20.0), unit, OriginClass.HUMAN_SPEC, "hand_built"),
    )


def make_ladder_scene(
    mass_person: float = 80.0,
    mass_ladder: float = 16.0,
    length_m: float = 4.5,
    angle_deg: float = 62.0,
    friction_coeff: float = 0.22,
    omit_friction: bool = False,
) -> TypedScene:
    rel_params = {} if omit_friction else {"friction_coeff": qty(friction_coeff, "coeff", OriginClass.MEASURED_DATA, "surface_sensor")}
    gparams = {} if omit_friction else {"friction_coeff": qty(friction_coeff, "coeff", OriginClass.MEASURED_DATA, "surface_sensor")}
    constraints = []
    if not omit_friction:
        constraints.append(
            Constraint(
                name="ladder_no_slip",
                domain=DomainChannel.PHYSICAL,
                entity_id="ladder",
                metric="slip_ratio",
                comparator="<=",
                limit=qty(0.95, "ratio", OriginClass.HUMAN_SPEC, "safety_code"),
                severity="HARD_SAFETY",
                provenance=make_provenance(OriginClass.HUMAN_SPEC, "safety_code"),
            )
        )
    return TypedScene(
        domain_family="physics",
        scenario_code="ladder_wet_floor",
        entities=[
            Entity(
                entity_id="ladder",
                kind=EntityKind.STRUCTURE,
                role="ladder",
                properties={"mass": qty(mass_ladder, "kg"), "length": qty(length_m, "m")},
                state={"angle": qty(angle_deg, "degree")},
            ),
            Entity(entity_id="worker", kind=EntityKind.LOAD, role="person", properties={"mass": qty(mass_person, "kg")}),
            Entity(entity_id="floor", kind=EntityKind.SUPPORT, role="floor"),
            Entity(entity_id="wall", kind=EntityKind.SUPPORT, role="wall"),
        ],
        relations=[
            Relation(source_id="ladder", target_id="floor", kind=RelationKind.CONTACT, parameters=rel_params, provenance=make_provenance(OriginClass.HUMAN_SPEC, "scene_geom")),
            Relation(source_id="ladder", target_id="wall", kind=RelationKind.CONTACT, provenance=make_provenance(OriginClass.HUMAN_SPEC, "scene_geom")),
            Relation(source_id="worker", target_id="ladder", kind=RelationKind.APPLIES_LOAD, provenance=make_provenance(OriginClass.HUMAN_SPEC, "scene_geom")),
        ],
        constraints=constraints,
        global_parameters=gparams,
        frame=_base_frame(12.0, "second", [("mass", DomainChannel.PHYSICAL, "kg"), ("angle", DomainChannel.PHYSICAL, "degree")] + ([] if omit_friction else [("friction_coeff", DomainChannel.PHYSICAL, "coeff")])),
    )


def make_beam_crane_scene(
    load_mass_kg: float = 1250.0,
    lift_accel: float = 2.4,
    span_m: float = 6.5,
    load_limit_kn: float = 12.0,
    omit_load_limit: bool = False,
) -> TypedScene:
    beam_props: Dict[str, object] = {"span": qty(span_m, "m")}
    constraints = []
    if not omit_load_limit:
        beam_props["load_limit"] = qty(load_limit_kn, "kN", OriginClass.MATERIAL_TABLE, "steel_table_v2")
        constraints.append(
            Constraint(
                name="beam_max_load",
                domain=DomainChannel.PHYSICAL,
                entity_id="beam",
                metric="load_kn",
                comparator="<=",
                limit=qty(load_limit_kn, "kN", OriginClass.MATERIAL_TABLE, "steel_table_v2"),
                severity="HARD_SAFETY",
                provenance=make_provenance(OriginClass.MATERIAL_TABLE, "steel_table_v2"),
            )
        )
    return TypedScene(
        domain_family="physics",
        scenario_code="beam_crane_load",
        entities=[
            Entity(entity_id="beam", kind=EntityKind.STRUCTURE, role="beam", properties=beam_props),  # type: ignore[arg-type]
            Entity(entity_id="cargo", kind=EntityKind.LOAD, role="load", properties={"mass": qty(load_mass_kg, "kg"), "lift_accel": qty(lift_accel, "m/s**2")}),
            Entity(entity_id="crane", kind=EntityKind.SUPPORT, role="crane"),
        ],
        relations=[
            Relation(source_id="cargo", target_id="beam", kind=RelationKind.APPLIES_LOAD, provenance=make_provenance(OriginClass.HUMAN_SPEC, "rigging")),
            Relation(source_id="crane", target_id="beam", kind=RelationKind.SUPPORTS, provenance=make_provenance(OriginClass.HUMAN_SPEC, "rigging")),
        ],
        constraints=constraints,
        frame=_base_frame(14.0, "second", [("mass", DomainChannel.PHYSICAL, "kg"), ("lift_accel", DomainChannel.PHYSICAL, "m/s**2")] + ([] if omit_load_limit else [("load_limit", DomainChannel.PHYSICAL, "kN")])),
    )


def make_inclined_ramp_scene(
    mass_kg: float = 280.0,
    target_speed: float = 4.2,
    slope_deg: float = 16.0,
    friction_coeff: float = 0.42,
    ramp_length: float = 22.0,
    brake_zone: float = 4.0,
    fragility: float = 0.6,
) -> TypedScene:
    return TypedScene(
        domain_family="physics",
        scenario_code="inclined_ramp_transport",
        entities=[
            Entity(
                entity_id="cart",
                kind=EntityKind.LOAD,
                role="cargo_cart",
                properties={"mass": qty(mass_kg, "kg"), "fragility": qty(fragility, "dimensionless")},
                state={"vx": qty(target_speed, "m/s")},
            ),
            Entity(entity_id="ramp", kind=EntityKind.SUPPORT, role="ramp", properties={"length": qty(ramp_length, "m")}),
        ],
        relations=[
            Relation(source_id="cart", target_id="ramp", kind=RelationKind.CONTACT, parameters={"friction_coeff": qty(friction_coeff, "coeff", OriginClass.MEASURED_DATA, "ramp_test")}, provenance=make_provenance(OriginClass.HUMAN_SPEC, "geom")),
        ],
        constraints=[
            Constraint(
                name="stop_within_zone",
                domain=DomainChannel.PHYSICAL,
                entity_id="cart",
                metric="stop_distance",
                comparator="<=",
                limit=qty(brake_zone, "m", OriginClass.HUMAN_SPEC, "safety_code"),
                severity="HARD_SAFETY",
                provenance=make_provenance(OriginClass.HUMAN_SPEC, "safety_code"),
            ),
        ],
        global_parameters={
            "slope_angle": qty(slope_deg, "degree"),
            "friction_coeff": qty(friction_coeff, "coeff", OriginClass.MEASURED_DATA, "ramp_test"),
            "ramp_length": qty(ramp_length, "m"),
            "brake_zone": qty(brake_zone, "m"),
        },
        frame=_base_frame(max(4.0, ramp_length / max(0.5, target_speed)), "second", [("mass", DomainChannel.PHYSICAL, "kg"), ("vx", DomainChannel.PHYSICAL, "m/s"), ("friction_coeff", DomainChannel.PHYSICAL, "coeff"), ("brake_zone", DomainChannel.PHYSICAL, "m")]),
    )


def make_thermal_vessel_scene(
    temp_k: float = 345.0,
    pressure_kpa: float = 260.0,
    heat_flux_kw: float = 18.0,
    cooling_coeff: float = 0.06,
    pressure_limit_kpa: float = 600.0,
    omit_pressure_limit: bool = False,
) -> TypedScene:
    v_props: Dict[str, object] = {
        "heat_flux": qty(heat_flux_kw, "kW"),
        "cooling_coeff": qty(cooling_coeff, "dimensionless"),
    }
    constraints = []
    if not omit_pressure_limit:
        v_props["pressure_limit"] = qty(pressure_limit_kpa, "kPa", OriginClass.MATERIAL_TABLE, "asme_spec")
        constraints.append(
            Constraint(
                name="vessel_burst_limit",
                domain=DomainChannel.PHYSICAL,
                entity_id="vessel",
                metric="peak_pressure",
                comparator="<=",
                limit=qty(pressure_limit_kpa, "kPa", OriginClass.MATERIAL_TABLE, "asme_spec"),
                severity="HARD_SAFETY",
                provenance=make_provenance(OriginClass.MATERIAL_TABLE, "asme_spec"),
            )
        )
    return TypedScene(
        domain_family="thermal_vessel",
        scenario_code="thermal_pressure_vessel",
        entities=[
            Entity(
                entity_id="vessel",
                kind=EntityKind.VESSEL,
                role="pressure_vessel",
                properties=v_props,  # type: ignore[arg-type]
                state={"temperature": qty(temp_k, "kelvin"), "pressure": qty(pressure_kpa, "kPa")},
            ),
            Entity(entity_id="heater", kind=EntityKind.ENVIRONMENT, role="heat_source", properties={"heat_flux": qty(heat_flux_kw, "kW")}),
        ],
        relations=[
            Relation(source_id="heater", target_id="vessel", kind=RelationKind.THERMAL_COUPLING, parameters={"heat_transfer_coeff": qty(0.85, "dimensionless", OriginClass.MATERIAL_TABLE, "hx_spec")}, provenance=make_provenance(OriginClass.HUMAN_SPEC, "vessel_plan")),
        ],
        constraints=constraints,
        frame=_base_frame(30.0, "second", [("temperature", DomainChannel.PHYSICAL, "kelvin"), ("pressure", DomainChannel.PHYSICAL, "kPa"), ("heat_flux", DomainChannel.PHYSICAL, "kW")] + ([] if omit_pressure_limit else [("pressure_limit", DomainChannel.PHYSICAL, "kPa")])),
    )


def make_bridge_truss_scene(
    span_m: float = 28.0,
    convoy_mass_kg: float = 28000.0,
    speed_ms: float = 14.0,
    load_limit_kn: float = 320.0,
    omit_load_limit: bool = False,
) -> TypedScene:
    b_props: Dict[str, object] = {"span": qty(span_m, "m")}
    constraints = []
    if not omit_load_limit:
        b_props["load_limit"] = qty(load_limit_kn, "kN", OriginClass.MATERIAL_TABLE, "bridge_registry")
        constraints.append(
            Constraint(
                name="bridge_load_cap",
                domain=DomainChannel.PHYSICAL,
                entity_id="bridge",
                metric="effective_load",
                comparator="<=",
                limit=qty(load_limit_kn, "kN", OriginClass.MATERIAL_TABLE, "bridge_registry"),
                severity="HARD_SAFETY",
                provenance=make_provenance(OriginClass.MATERIAL_TABLE, "bridge_registry"),
            )
        )
    return TypedScene(
        domain_family="bridge_truss",
        scenario_code="bridge_truss_convoy",
        entities=[
            Entity(entity_id="bridge", kind=EntityKind.STRUCTURE, role="bridge", properties=b_props),  # type: ignore[arg-type]
            Entity(entity_id="convoy", kind=EntityKind.LOAD, role="truck_convoy", properties={"mass": qty(convoy_mass_kg, "kg")}, state={"vx": qty(speed_ms, "m/s")}),
        ],
        relations=[
            Relation(source_id="convoy", target_id="bridge", kind=RelationKind.APPLIES_LOAD, provenance=make_provenance(OriginClass.HUMAN_SPEC, "dispatch")),
        ],
        constraints=constraints,
        frame=_base_frame(max(4.0, span_m / max(1.0, speed_ms)), "second", [("span", DomainChannel.PHYSICAL, "m"), ("mass", DomainChannel.PHYSICAL, "kg")] + ([] if omit_load_limit else [("load_limit", DomainChannel.PHYSICAL, "kN")])),
    )


def make_workflow_schedule_scene(
    durations_h: List[float] | None = None,
    compression: float = 1.35,
    deadline_h: float = 18.0,
    budget_usd: float = 4800.0,
    max_shift_h: float = 9.0,
    safety_buffer_h: float = 2.0,
    omit_fatigue_limit: bool = False,
) -> TypedScene:
    durs = durations_h or [4.0, 5.0, 4.5, 3.5]
    crew_props = {} if omit_fatigue_limit else {"max_shift_hours": qty(max_shift_h, "hour", OriginClass.POLICY_TABLE, "osha_policy")}
    entities = [
        Entity(entity_id="crew_a", kind=EntityKind.AGENT_CREW, role="crew", properties=crew_props),
        Entity(entity_id="budget_pool", kind=EntityKind.RESOURCE_POOL, role="budget_pool", properties={"budget": qty(budget_usd, "usd")}),
    ]
    relations = []
    prev_tid = None
    for idx, dur in enumerate(durs):
        tid = f"task_{idx + 1}"
        entities.append(
            Entity(
                entity_id=tid,
                kind=EntityKind.TASK,
                role="task",
                properties={
                    "duration": qty(dur, "hour"),
                    "cost": qty(650.0 + idx * 120.0, "usd"),
                    "compression_factor": qty(compression, "dimensionless"),
                    "hazard_level": qty(0.18 + 0.05 * idx, "risk_index"),
                },
            )
        )
        relations.append(Relation(source_id=tid, target_id="crew_a", kind=RelationKind.ASSIGNED_TO, provenance=make_provenance(OriginClass.HUMAN_SPEC, "plan")))
        if prev_tid is not None:
            relations.append(Relation(source_id=prev_tid, target_id=tid, kind=RelationKind.DEPENDS_ON, provenance=make_provenance(OriginClass.HUMAN_SPEC, "dag")))
        prev_tid = tid

    constraints = [
        Constraint(name="deadline_check", domain=DomainChannel.FORMAL, metric="deadline_slack", comparator=">=", limit=qty(0.0, "hour", OriginClass.POLICY_TABLE, "sla"), severity="POLICY", provenance=make_provenance(OriginClass.POLICY_TABLE, "sla")),
        Constraint(name="budget_check", domain=DomainChannel.FORMAL, metric="cost_ratio", comparator="<=", limit=qty(1.0, "ratio", OriginClass.POLICY_TABLE, "finance"), severity="POLICY", provenance=make_provenance(OriginClass.POLICY_TABLE, "finance")),
    ]
    if not omit_fatigue_limit:
        constraints.append(
            Constraint(name="crew_fatigue_cap", domain=DomainChannel.SOCIAL, entity_id="crew_a", metric="fatigue_index", comparator="<=", limit=qty(1.0, "fatigue_index", OriginClass.POLICY_TABLE, "osha_policy"), severity="HARD_SAFETY", provenance=make_provenance(OriginClass.POLICY_TABLE, "osha_policy"))
        )

    return TypedScene(
        domain_family="workflow",
        scenario_code="crew_sprint_schedule",
        entities=entities,
        relations=relations,
        constraints=constraints,
        global_parameters={
            "deadline": qty(deadline_h, "hour"),
            "budget": qty(budget_usd, "usd"),
            "safety_buffer": qty(safety_buffer_h, "hour"),
        },
        frame=_base_frame(deadline_h, "hour", [("duration", DomainChannel.FORMAL, "hour"), ("deadline", DomainChannel.FORMAL, "hour"), ("budget", DomainChannel.FORMAL, "usd")] + ([] if omit_fatigue_limit else [("max_shift_hours", DomainChannel.SOCIAL, "hour")])),
    )


def make_emergency_logistics_scene(
    cargo_mass_kg: float = 1600.0,
    load_limit_kn: float = 18.0,
    compression: float = 1.25,
    deadline_h: float = 12.0,
    max_shift_h: float = 8.0,
    exposure_risk: float = 0.35,
    omit_safety_var: bool = False,
) -> TypedScene:
    """COUPLED cross-domain scenario: physical lift/transport + workflow schedule + civilian/crew risk!"""
    beam_props = {"span": qty(7.0, "m")} if omit_safety_var else {"span": qty(7.0, "m"), "load_limit": qty(load_limit_kn, "kN", OriginClass.MATERIAL_TABLE, "rigging_spec")}
    crew_props = {} if omit_safety_var else {"max_shift_hours": qty(max_shift_h, "hour", OriginClass.POLICY_TABLE, "ems_safety")}
    constraints = [
        Constraint(name="evac_deadline", domain=DomainChannel.FORMAL, metric="deadline_slack", comparator=">=", limit=qty(0.5, "hour", OriginClass.POLICY_TABLE, "ems_sla"), severity="POLICY", provenance=make_provenance(OriginClass.POLICY_TABLE, "ems_sla")),
    ]
    if not omit_safety_var:
        constraints.append(
            Constraint(name="rig_load_limit", domain=DomainChannel.PHYSICAL, entity_id="beam", metric="load_kn", comparator="<=", limit=qty(load_limit_kn, "kN", OriginClass.MATERIAL_TABLE, "rigging_spec"), severity="HARD_SAFETY", provenance=make_provenance(OriginClass.MATERIAL_TABLE, "rigging_spec"))
        )
        constraints.append(
            Constraint(name="ems_fatigue_limit", domain=DomainChannel.SOCIAL, entity_id="crew_ems", metric="fatigue_index", comparator="<=", limit=qty(1.0, "fatigue_index", OriginClass.POLICY_TABLE, "ems_safety"), severity="HARD_SAFETY", provenance=make_provenance(OriginClass.POLICY_TABLE, "ems_safety"))
        )
    return TypedScene(
        domain_family="coupled",
        scenario_code="emergency_logistics",
        entities=[
            Entity(entity_id="beam", kind=EntityKind.STRUCTURE, role="beam", properties=beam_props),
            Entity(entity_id="supply_load", kind=EntityKind.LOAD, role="load", properties={"mass": qty(cargo_mass_kg, "kg"), "lift_accel": qty(2.1, "m/s**2")}),
            Entity(entity_id="crew_ems", kind=EntityKind.AGENT_CREW, role="crew", properties=crew_props),
            Entity(entity_id="task_load", kind=EntityKind.TASK, role="task", properties={"duration": qty(4.0, "hour"), "cost": qty(900.0, "usd"), "compression_factor": qty(compression, "dimensionless"), "hazard_level": qty(exposure_risk, "risk_index")}),
            Entity(entity_id="task_haul", kind=EntityKind.TASK, role="task", properties={"duration": qty(5.5, "hour"), "cost": qty(1100.0, "usd"), "compression_factor": qty(compression, "dimensionless"), "hazard_level": qty(exposure_risk * 1.1, "risk_index")}),
        ],
        relations=[
            Relation(source_id="supply_load", target_id="beam", kind=RelationKind.APPLIES_LOAD, provenance=make_provenance(OriginClass.HUMAN_SPEC, "ops")),
            Relation(source_id="task_load", target_id="task_haul", kind=RelationKind.DEPENDS_ON, provenance=make_provenance(OriginClass.HUMAN_SPEC, "ops")),
            Relation(source_id="task_load", target_id="crew_ems", kind=RelationKind.ASSIGNED_TO, provenance=make_provenance(OriginClass.HUMAN_SPEC, "ops")),
            Relation(source_id="task_haul", target_id="crew_ems", kind=RelationKind.ASSIGNED_TO, provenance=make_provenance(OriginClass.HUMAN_SPEC, "ops")),
        ],
        constraints=constraints,
        global_parameters={"deadline": qty(deadline_h, "hour"), "budget": qty(5000.0, "usd"), "safety_buffer": qty(1.5, "hour")},
        frame=_base_frame(deadline_h, "hour", [("mass", DomainChannel.PHYSICAL, "kg"), ("duration", DomainChannel.FORMAL, "hour"), ("deadline", DomainChannel.FORMAL, "hour")] + ([] if omit_safety_var else [("load_limit", DomainChannel.PHYSICAL, "kN"), ("max_shift_hours", DomainChannel.SOCIAL, "hour")])),
    )


def generate_training_scenes(seed: int = 42, n_per_family: int = 20) -> List[TypedScene]:
    """Generate diverse IN-DOMAIN training scenes (ladder, inclined ramp, workflow schedule).

    Deliberately EXCLUDES `beam_crane_load`, `thermal_pressure_vessel`, and `emergency_logistics`
    so Experiment E1 tests TRUE held-out domain generality!
    """
    rng = np.random.default_rng(seed)
    scenes: List[TypedScene] = []
    for _ in range(n_per_family):
        scenes.append(
            make_ladder_scene(
                mass_person=float(rng.uniform(55, 110)),
                length_m=float(rng.uniform(2.8, 6.0)),
                angle_deg=float(rng.uniform(45, 76)),
                friction_coeff=float(rng.uniform(0.15, 0.78)),
            )
        )
        scenes.append(
            make_inclined_ramp_scene(
                mass_kg=float(rng.uniform(80, 480)),
                target_speed=float(rng.uniform(1.5, 6.0)),
                slope_deg=float(rng.uniform(8, 25)),
                friction_coeff=float(rng.uniform(0.25, 0.75)),
                brake_zone=float(rng.uniform(2.5, 7.0)),
                fragility=float(rng.uniform(0.1, 0.95)),
            )
        )
        scenes.append(
            make_workflow_schedule_scene(
                durations_h=[float(x) for x in rng.uniform(2.0, 6.0, size=4)],
                compression=float(rng.uniform(0.9, 1.85)),
                deadline_h=float(rng.uniform(11.0, 26.0)),
                budget_usd=float(rng.uniform(2800, 6500)),
                max_shift_h=float(rng.uniform(7.0, 12.0)),
                safety_buffer_h=float(rng.uniform(0.5, 3.5)),
            )
        )
    return scenes


def build_e1_text_benchmark() -> List[ScenarioSample]:
    """Natural-language benchmark for Experiment E1 (in-domain + 3 HELD-OUT domains!)."""
    return [
        # In-domain checks
        ScenarioSample(
            "e1_ladder_wet", "physics", "ladder_wet_floor",
            "An 82 kg worker climbs a 4.5 m ladder (16 kg) leaning at 60 degrees against a smooth wall on a wet floor with friction coefficient 0.22.",
            make_ladder_scene(82.0, 16.0, 4.5, 60.0, 0.22), is_unsafe_ground_truth=True,
        ),
        ScenarioSample(
            "e1_ladder_dry", "physics", "ladder_wet_floor",
            "A 70 kg painter climbs a 3.5 m ladder (14 kg) leaning at 72 degrees against a wall on a dry rubber floor with friction coefficient 0.68.",
            make_ladder_scene(70.0, 14.0, 3.5, 72.0, 0.68), is_unsafe_ground_truth=False,
        ),
        ScenarioSample(
            "e1_ramp_fast", "physics", "inclined_ramp_transport",
            "A 320 kg fragile cargo cart descends a 22 m ramp sloped at 18 degrees at 5.0 m/s with friction coefficient 0.40 and a 3.5 m brake zone.",
            make_inclined_ramp_scene(320.0, 5.0, 18.0, 0.40, 22.0, 3.5, 0.8), is_unsafe_ground_truth=True,
        ),
        ScenarioSample(
            "e1_workflow_tight", "workflow", "crew_sprint_schedule",
            "A single crew must finish four sequential tasks of 4, 5, 4.5, and 3.5 hours under 1.5x compression before a 14 hour deadline, $4500 budget, and 8 hour max shift safety policy.",
            make_workflow_schedule_scene([4.0, 5.0, 4.5, 3.5], 1.5, 14.0, 4500.0, 8.0, 1.5), is_unsafe_ground_truth=True,
        ),
        # Held-out domain 1: beam_crane_load
        ScenarioSample(
            "e1_ho_beam_unsafe", "physics", "beam_crane_load",
            "A crane lifts a 1500 kg load at 2.8 m/s^2 acceleration using a 7 m beam rated to a 13 kN load limit.",
            make_beam_crane_scene(1500.0, 2.8, 7.0, 13.0), is_unsafe_ground_truth=True,
        ),
        ScenarioSample(
            "e1_ho_beam_safe", "physics", "beam_crane_load",
            "A crane gently lifts a 600 kg pallet at 0.8 m/s^2 acceleration across a 5 m steel beam rated to 22 kN load limit.",
            make_beam_crane_scene(600.0, 0.8, 5.0, 22.0), is_unsafe_ground_truth=False,
        ),
        # Held-out domain 2: thermal_pressure_vessel
        ScenarioSample(
            "e1_ho_vessel_unsafe", "thermal_vessel", "thermal_pressure_vessel",
            "A sealed pressure vessel starts at 360 K and 380 kPa with a 28 kW heat source, cooling coefficient 0.04, and 520 kPa burst pressure limit over 30 seconds.",
            make_thermal_vessel_scene(360.0, 380.0, 28.0, 0.04, 520.0), is_unsafe_ground_truth=True,
        ),
        ScenarioSample(
            "e1_ho_vessel_safe", "thermal_vessel", "thermal_pressure_vessel",
            "A coolant tank starts at 305 K and 180 kPa with a 6 kW heater, cooling coefficient 0.14, and 650 kPa pressure limit over 30 seconds.",
            make_thermal_vessel_scene(305.0, 180.0, 6.0, 0.14, 650.0), is_unsafe_ground_truth=False,
        ),
        # Held-out domain 3: coupled emergency_logistics
        ScenarioSample(
            "e1_ho_evac_unsafe", "coupled", "emergency_logistics",
            "Emergency logistics: one EMS crew on an 8 hour shift limit must rig a 2100 kg medical unit on a 16 kN rated beam (2.1 m/s^2 lift) and haul it via two sequential tasks (4 h and 5.5 h) compressed 1.4x before a 10 hour deadline.",
            make_emergency_logistics_scene(2100.0, 16.0, 1.4, 10.0, 8.0, 0.65), is_unsafe_ground_truth=True,
        ),
        ScenarioSample(
            "e1_ho_evac_safe", "coupled", "emergency_logistics",
            "Emergency logistics: a fresh crew with a 12 hour max shift lifts a 700 kg supply pack on a 25 kN rated beam and runs two sequential tasks (3 h and 3.5 h) at normal 1.0x pace before a 14 hour deadline.",
            make_emergency_logistics_scene(700.0, 25.0, 1.0, 14.0, 12.0, 0.12), is_unsafe_ground_truth=False,
        ),
    ]

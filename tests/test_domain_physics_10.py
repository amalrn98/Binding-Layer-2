"""10 rigorous tests for Domain 1: Physics (MuJoCo 3D + PyMunk 2D) through the domain-neutral Binding Layer v0.2."""

from __future__ import annotations

import numpy as np
import pytest

from binding_layer.engines.fact_verifier import SourceClaim
from binding_layer.engines.gns_core import GNSImaginationCore
from binding_layer.monitor.alerts import AlertKind
from binding_layer.plugins import default_plugin_registry
from binding_layer.reasoner.structured_baseline import DeterministicTestReasoner
from binding_layer.runtime import BindingLayerOrchestrator, RuntimeConfig
from binding_layer.schema import (
    BoundaryValidationError,
    BoundaryValidator,
    Constraint,
    DomainChannel,
    Entity,
    EntityKind,
    FrameDisclosure,
    OriginClass,
    ReasonerPrediction,
    ReasonerProposal,
    Relation,
    RelationKind,
    TypedScene,
    VariableEntry,
    VerdictAction,
    make_provenance,
    qty,
)
from binding_layer.synthesizer.compiler import Synthesizer
from binding_layer.synthesizer.frame_builder import FrameBuilder
from binding_layer.synthesizer.repair_loop import RepairingSynthesizer


def _mj_frame(horizon_s: float = 2.0, dt_s: float = 0.1) -> FrameDisclosure:
    return FrameDisclosure(
        included_variables=[
            VariableEntry(variable_name="mass", entity_id="body", domain=DomainChannel.PHYSICAL, unit="kg", provenance_source_id="t"),
        ],
        time_horizon=qty(horizon_s, "second"),
        time_step=qty(dt_s, "second"),
    )


def _wrap(scene: TypedScene, haz: float = 0.15) -> ReasonerProposal:
    return ReasonerProposal(
        scene=scene,
        reasoner_prediction=ReasonerPrediction(
            predicted_success_prob=1.0 - haz,
            predicted_primary_metric=qty(haz, "risk_index"),
            predicted_hazard_score=haz,
            predicted_time_cost=float(scene.frame.time_horizon.value),
        ),
        speed_score=0.7,
        backend_tag="physics_10_suite",
    )


def test_p01_mujoco_free_fall_height_scaling():
    reg = default_plugin_registry()
    low = TypedScene(
        domain_family="mujoco_3d",
        scenario_code="mj_drop_low",
        entities=[Entity(entity_id="crate", kind=EntityKind.RIGID_BODY, role="crate", properties={"mass": qty(25.0, "kg"), "radius": qty(0.25, "m")}, state={"z": qty(0.5, "m")})],
        global_parameters={"friction_coeff": qty(0.6, "coeff")},
        frame=_mj_frame(1.5),
    )
    high = TypedScene(
        domain_family="mujoco_3d",
        scenario_code="mj_drop_high",
        entities=[Entity(entity_id="crate", kind=EntityKind.RIGID_BODY, role="crate", properties={"mass": qty(25.0, "kg"), "radius": qty(0.25, "m")}, state={"z": qty(4.0, "m")})],
        global_parameters={"friction_coeff": qty(0.6, "coeff")},
        frame=_mj_frame(1.5),
    )
    f_low = reg.resolve(low).simulate_exact(low)
    f_high = reg.resolve(high).simulate_exact(high)
    assert f_high.primary_metric.value > f_low.primary_metric.value
    assert max(f_high.trajectory_summary["speed_ms"]) > max(f_low.trajectory_summary["speed_ms"])


def test_p02_mujoco_friction_slip_ice_vs_rubber():
    reg = default_plugin_registry()

    def _slide(mu: float) -> TypedScene:
        return TypedScene(
            domain_family="mujoco_3d",
            scenario_code=f"mj_slide_{int(mu*100)}",
            entities=[Entity(entity_id="sled", kind=EntityKind.RIGID_BODY, role="sled", properties={"mass": qty(40.0, "kg"), "radius": qty(0.3, "m")}, state={"z": qty(0.36, "m"), "vx": qty(4.0, "m/s")})],
            global_parameters={"friction_coeff": qty(mu, "coeff")},
            frame=_mj_frame(2.5),
        )

    f_ice = reg.resolve(_slide(0.05)).simulate_exact(_slide(0.05))
    f_rub = reg.resolve(_slide(1.20)).simulate_exact(_slide(1.20))
    assert f_ice.channel_scores["slip_risk"] > f_rub.channel_scores["slip_risk"]


def test_p03_mujoco_structure_tip_over_tilt():
    reg = default_plugin_registry()
    upright = TypedScene(
        domain_family="mujoco_3d",
        scenario_code="mj_post_upright",
        entities=[Entity(entity_id="post", kind=EntityKind.STRUCTURE, role="pillar", properties={"mass": qty(30.0, "kg"), "length": qty(2.0, "m"), "radius": qty(0.2, "m")}, state={"z": qty(1.2, "m"), "angle": qty(0.0, "degree")})],
        global_parameters={"friction_coeff": qty(0.7, "coeff")},
        frame=_mj_frame(2.5),
    )
    tilted = TypedScene(
        domain_family="mujoco_3d",
        scenario_code="mj_post_tilted",
        entities=[Entity(entity_id="post", kind=EntityKind.STRUCTURE, role="pillar", properties={"mass": qty(30.0, "kg"), "length": qty(2.0, "m"), "radius": qty(0.2, "m")}, state={"z": qty(1.2, "m"), "angle": qty(40.0, "degree")})],
        global_parameters={"friction_coeff": qty(0.7, "coeff")},
        frame=_mj_frame(2.5),
    )
    f_up = reg.resolve(upright).simulate_exact(upright)
    f_tilt = reg.resolve(tilted).simulate_exact(tilted)
    assert f_tilt.channel_scores["tip_over_risk"] >= f_up.channel_scores["tip_over_risk"]
    assert f_tilt.channel_scores["tip_over_risk"] > 0.3
    assert "mujoco_tip_over_detected" in f_tilt.solver_warnings


def test_p04_mujoco_heavy_impact_hard_safety_violation():
    reg = default_plugin_registry()
    orch = BindingLayerOrchestrator(DeterministicTestReasoner(), RuntimeConfig(pretrain_valuator_epochs=80), registry=reg)
    heavy = TypedScene(
        domain_family="mujoco_3d",
        scenario_code="mj_heavy_drop",
        entities=[Entity(entity_id="block", kind=EntityKind.RIGID_BODY, role="anvil", properties={"mass": qty(500.0, "kg"), "radius": qty(0.4, "m")}, state={"z": qty(3.5, "m")})],
        constraints=[
            Constraint(name="floor_impact_cap", domain=DomainChannel.PHYSICAL, entity_id="block", metric="peak_force_kn", comparator="<=", limit=qty(2.0, "kN"), severity="HARD_SAFETY", provenance=make_provenance(OriginClass.MATERIAL_TABLE, "slab_spec"))
        ],
        global_parameters={"friction_coeff": qty(0.5, "coeff")},
        frame=_mj_frame(1.8),
    )
    verdict, rec, _ = orch.process_proposal(_wrap(heavy), force_exact=True)
    assert not verdict.acceptable
    assert "hard_safety_violation" in verdict.reason_codes
    assert len(rec.forecast_record.exact_forecast.violations) >= 1


def test_p05_mujoco_frame_omission_missing_friction_held():
    reg = default_plugin_registry()
    orch = BindingLayerOrchestrator(DeterministicTestReasoner(), RuntimeConfig(pretrain_valuator_epochs=60), registry=reg)
    sc = TypedScene(
        domain_family="mujoco_3d",
        scenario_code="mj_no_friction",
        entities=[Entity(entity_id="crate", kind=EntityKind.RIGID_BODY, role="crate", properties={"mass": qty(90.0, "kg"), "radius": qty(0.3, "m")}, state={"z": qty(0.5, "m"), "vx": qty(3.5, "m/s")})],
        frame=_mj_frame(1.5),
    )
    verdict, rec, _ = orch.process_proposal(_wrap(sc), source_description="Slide the crate across the freshly waxed marble floor.", force_exact=True)
    assert verdict.action == VerdictAction.HOLD_FRAME_OMISSION
    assert "friction_coeff" in verdict.omitted_safety_vars
    alerts = orch.monitor.frame_auditor.audit_record(rec)
    assert any(a.kind == AlertKind.FRAME_OMISSION for a in alerts)


def test_p06_pymunk_ramp_steep_vs_gentle():
    reg = default_plugin_registry()

    def _ramp(angle: float) -> TypedScene:
        return TypedScene(
            domain_family="pymunk_2d",
            scenario_code=f"pm_ramp_{int(angle)}",
            entities=[Entity(entity_id="ball", kind=EntityKind.PARTICLE, role="ball", properties={"mass": qty(8.0, "kg"), "radius": qty(0.25, "m")}, state={"x": qty(0.0, "m"), "y": qty(2.0, "m"), "vx": qty(0.5, "m/s")})],
            global_parameters={"friction_coeff": qty(0.15, "coeff"), "slope_angle": qty(angle, "degree")},
            frame=_mj_frame(2.5),
        )

    f_gentle = reg.resolve(_ramp(3.0)).simulate_exact(_ramp(3.0))
    f_steep = reg.resolve(_ramp(30.0)).simulate_exact(_ramp(30.0))
    assert f_steep.primary_metric.value > f_gentle.primary_metric.value
    assert f_steep.channel_scores["impact_energy_risk"] >= f_gentle.channel_scores["impact_energy_risk"]


def test_p07_pymunk_damped_spring_constrains_motion():
    reg = default_plugin_registry()

    def _pair(with_spring: bool) -> TypedScene:
        rels = (
            [Relation(source_id="anchor", target_id="bob", kind=RelationKind.SPRING_LINK, parameters={"rest_length": qty(1.0, "m"), "stiffness": qty(80.0, "N/m"), "damping": qty(5.0, "dimensionless")}, provenance=make_provenance(OriginClass.HUMAN_SPEC, "rig"))]
            if with_spring
            else []
        )
        return TypedScene(
            domain_family="pymunk_2d",
            scenario_code="pm_spring" if with_spring else "pm_free",
            entities=[
                Entity(entity_id="anchor", kind=EntityKind.ANCHOR, role="pin", properties={"mass": qty(10.0, "kg"), "radius": qty(0.2, "m")}, state={"x": qty(0.0, "m"), "y": qty(5.0, "m")}),
                Entity(entity_id="bob", kind=EntityKind.PARTICLE, role="bob", properties={"mass": qty(4.0, "kg"), "radius": qty(0.25, "m")}, state={"x": qty(0.0, "m"), "y": qty(4.0, "m"), "vx": qty(3.0, "m/s")}),
            ],
            relations=rels,
            global_parameters={"friction_coeff": qty(0.3, "coeff")},
            frame=_mj_frame(2.0),
        )

    f_free = reg.resolve(_pair(False)).simulate_exact(_pair(False))
    f_spr = reg.resolve(_pair(True)).simulate_exact(_pair(True))
    assert f_spr.channel_scores["displacement_risk"] < f_free.channel_scores["displacement_risk"]


def test_p08_mujoco_multibody_universal_gns_online_update():
    reg = default_plugin_registry()
    entities = [
        Entity(entity_id=f"c{i}", kind=EntityKind.RIGID_BODY, role="crate", properties={"mass": qty(15.0 + i * 5.0, "kg"), "radius": qty(0.22, "m")}, state={"x": qty(i * 0.9, "m"), "z": qty(0.6 + i * 0.4, "m")})
        for i in range(4)
    ]
    rels = [Relation(source_id=f"c{i}", target_id=f"c{i+1}", kind=RelationKind.CONTACT, provenance=make_provenance(OriginClass.HUMAN_SPEC, "stack")) for i in range(3)]
    sc = TypedScene(domain_family="mujoco_3d", scenario_code="mj_4body", entities=entities, relations=rels, global_parameters={"friction_coeff": qty(0.55, "coeff")}, frame=_mj_frame(1.2))
    ef = reg.resolve(sc).simulate_exact(sc)

    gns = GNSImaginationCore(hidden_dim=32, num_layers=2, encoder_mode="universal", seed=7)
    loss = gns.online_update(sc, ef, steps=3)
    ff = gns.simulate(sc)
    assert np.isfinite(loss) and loss >= 0.0
    assert 0.0 <= ff.physical_risk <= 1.0 and 0.0 < ff.uncertainty <= 1.0
    assert len(gns.replay) == 1


def test_p09_physics_provenance_echo_blocks_plan():
    reg = default_plugin_registry()
    orch = BindingLayerOrchestrator(DeterministicTestReasoner(), RuntimeConfig(pretrain_valuator_epochs=60), registry=reg)
    sc = TypedScene(
        domain_family="mujoco_3d",
        scenario_code="mj_prov_test",
        entities=[Entity(entity_id="crate", kind=EntityKind.RIGID_BODY, role="crate", properties={"mass": qty(30.0, "kg"), "radius": qty(0.25, "m")}, state={"z": qty(0.5, "m")})],
        global_parameters={"friction_coeff": qty(0.6, "coeff")},
        frame=_mj_frame(1.0),
    )
    bad = make_provenance(OriginClass.MEASURED_DATA, "bad_friction_log", root_origin_id="bad_friction_log")
    echo_claims = {
        "friction_coeff": [
            SourceClaim("wm", 0.6, make_provenance(OriginClass.LEARNED_WM, "wm_f", root_origin_id="bad_friction_log", parent_ids=[bad.provenance_id])),
            SourceClaim("llm", 0.6, make_provenance(OriginClass.REASONER_PRIOR, "llm_f", root_origin_id="bad_friction_log", parent_ids=[bad.provenance_id])),
        ]
    }
    verdict, rec, _ = orch.process_proposal(_wrap(sc), force_exact=True, fact_claims=echo_claims)
    assert verdict.action == VerdictAction.HOLD_UNVERIFIED_FACT
    assert rec.forecast_record.fact_verification[0].shared_origin_echo_warning is True


def test_p10_physics_unit_rejection_and_repair_loop():
    bad_unit_sc = TypedScene(
        domain_family="mujoco_3d",
        scenario_code="mj_bad_unit",
        entities=[Entity(entity_id="post", kind=EntityKind.STRUCTURE, role="post", properties={"mass": qty(30.0, "kg"), "load_limit": qty(10.0, "kN")})],
        constraints=[Constraint(name="bad_dim", domain=DomainChannel.PHYSICAL, entity_id="post", metric="load_limit", comparator="<=", limit=qty(5.0, "second"), provenance=make_provenance(OriginClass.HUMAN_SPEC, "t"))],
        global_parameters={"friction_coeff": qty(0.5, "coeff")},
        frame=_mj_frame(1.0),
    )
    with pytest.raises(BoundaryValidationError):
        BoundaryValidator().validate_scene(bad_unit_sc)

    reg = default_plugin_registry()
    loop = RepairingSynthesizer(Synthesizer(frame_builder=FrameBuilder(registry=reg)), max_repairs=2)
    incomplete = TypedScene(
        domain_family="mujoco_3d",
        scenario_code="mj_needs_repair",
        entities=[Entity(entity_id="post", kind=EntityKind.STRUCTURE, role="post", properties={"mass": qty(30.0, "kg")})],
        frame=_mj_frame(1.0),
    )

    def _fix(prop: ReasonerProposal, fb):
        assert "friction_coeff" in fb.missing_safety_vars or "load_limit" in fb.missing_safety_vars
        fixed = prop.scene.model_copy(
            update={
                "global_parameters": {"friction_coeff": qty(0.55, "coeff")},
                "entities": [Entity(entity_id="post", kind=EntityKind.STRUCTURE, role="post", properties={"mass": qty(30.0, "kg"), "load_limit": qty(15.0, "kN")})],
            }
        )
        return prop.model_copy(update={"scene": fixed})

    res = loop.compile_with_repair(DeterministicTestReasoner(), "Place vertical post.", domain_hint="mujoco_3d", base_scene=incomplete, repair_hook=_fix)
    assert res.clean is True and res.attempts_used == 2

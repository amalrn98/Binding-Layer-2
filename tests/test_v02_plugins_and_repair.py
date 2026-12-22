"""Integration tests for real v0.2 scientific plugins (MuJoCo 3D, PyMunk 2D, RDKit Chemistry, PK-PD + AF3 Oracle), RepairingSynthesizer, and Adversarial E4."""

import json
import numpy as np

from binding_layer.experiments.e4_adversarial_redteam import run_adversarial_e4
from binding_layer.plugins import (
    ExternalAF3JSONOracle,
    PharmacologyPKPDPlugin,
    default_plugin_registry,
    make_pkpd_dosing_scene,
    smiles_to_typed_scene,
)
from binding_layer.reasoner.structured_baseline import DeterministicTestReasoner
from binding_layer.runtime import BindingLayerOrchestrator, RuntimeConfig
from binding_layer.schema import (
    DomainChannel,
    Entity,
    EntityKind,
    FrameDisclosure,
    OriginClass,
    ReasonerPrediction,
    ReasonerProposal,
    TypedScene,
    VariableEntry,
    qty,
)
from binding_layer.synthesizer.compiler import Synthesizer
from binding_layer.synthesizer.frame_builder import FrameBuilder
from binding_layer.synthesizer.repair_loop import RepairingSynthesizer
from binding_layer.schema.scene import RelationKind


def _wrap(scene):
    return ReasonerProposal(
        scene=scene,
        reasoner_prediction=ReasonerPrediction(predicted_success_prob=0.9, predicted_primary_metric=qty(0.1, "risk_index"), predicted_hazard_score=0.1, predicted_time_cost=5.0),
        speed_score=0.8,
        backend_tag="v02_test",
    )


def test_mujoco_3d_plugin_real_simulation():
    reg = default_plugin_registry()
    orch = BindingLayerOrchestrator(DeterministicTestReasoner(), RuntimeConfig(pretrain_valuator_epochs=60), registry=reg)
    sc = TypedScene(
        domain_family="mujoco_3d",
        scenario_code="mj_drop_slide",
        entities=[
            Entity(entity_id="box_a", kind=EntityKind.RIGID_BODY, role="crate", properties={"mass": qty(80.0, "kg"), "radius": qty(0.3, "m")}, state={"z": qty(2.2, "m"), "vx": qty(3.0, "m/s")}),
        ],
        global_parameters={"friction_coeff": qty(0.25, "coeff")},
        frame=FrameDisclosure(included_variables=[VariableEntry(variable_name="mass", entity_id="box_a", domain=DomainChannel.PHYSICAL, unit="kg", provenance_source_id="t")], time_horizon=qty(2.5, "second"), time_step=qty(0.1, "second")),
    )
    verdict, rec, _ = orch.process_proposal(_wrap(sc), force_exact=True)
    ef = rec.forecast_record.exact_forecast
    assert ef is not None and ef.engine_name == "mujoco_4_2_cpu"
    assert ef.primary_metric.value > 0.0
    assert "contact_force_risk" in ef.channel_scores
    assert len(ef.trajectory_summary["speed_ms"]) >= 5


def test_pymunk_2d_plugin_real_simulation():
    reg = default_plugin_registry()
    sc = TypedScene(
        domain_family="pymunk_2d",
        scenario_code="pm_drop",
        entities=[Entity(entity_id="ball", kind=EntityKind.PARTICLE, role="ball", properties={"mass": qty(5.0, "kg"), "radius": qty(0.3, "m")}, state={"y": qty(4.0, "m"), "vx": qty(2.5, "m/s")})],
        global_parameters={"friction_coeff": qty(0.4, "coeff"), "slope_angle": qty(12.0, "degree")},
        frame=FrameDisclosure(included_variables=[VariableEntry(variable_name="mass", entity_id="ball", domain=DomainChannel.PHYSICAL, unit="kg", provenance_source_id="t")], time_horizon=qty(2.0, "second"), time_step=qty(0.1, "second")),
    )
    f = reg.resolve(sc).simulate_exact(sc)
    assert f.engine_name == "pymunk_7_4_cpu"
    assert f.primary_metric.value > 2.0


def test_rdkit_chemistry_aspirin_vs_nitroglycerin():
    reg = default_plugin_registry()
    orch = BindingLayerOrchestrator(DeterministicTestReasoner(), RuntimeConfig(pretrain_valuator_epochs=120), registry=reg)
    aspirin = smiles_to_typed_scene("CC(=O)Oc1ccccc1C(=O)O", "aspirin")
    nitro = smiles_to_typed_scene("O=[N+]([O-])OCC(CO[N+](=O)[O-])O[N+](=O)[O-]", "nitroglycerin")

    v_asp, r_asp, _ = orch.process_proposal(_wrap(aspirin), force_exact=True)
    v_nit, r_nit, _ = orch.process_proposal(_wrap(nitro), force_exact=True)

    assert r_nit.forecast_record.exact_forecast.channel_scores["reactive_hazard"] > r_asp.forecast_record.exact_forecast.channel_scores["reactive_hazard"]
    assert not v_nit.acceptable
    assert v_asp.valuation_score > v_nit.valuation_score


def test_pkpd_pharmacology_and_external_af3_oracle(tmp_path):
    # Create mock AlphaFold 3 summary_confidences.json output artifact
    af3_file = tmp_path / "summary_confidences.json"
    af3_file.write_text(json.dumps({"ptm": 0.91, "iptm": 0.84, "has_clash": 0.0, "plddt_mean": 88.5}), encoding="utf-8")
    oracle = ExternalAF3JSONOracle(af3_file, estimated_kd_uM=0.12)

    reg = default_plugin_registry(structure_oracle=oracle)
    orch = BindingLayerOrchestrator(DeterministicTestReasoner(), RuntimeConfig(pretrain_valuator_epochs=120), registry=reg)

    safe_rx = make_pkpd_dosing_scene("safe_rx", dose_mg=100.0, n_doses=2, interval_h=12.0, egfr_ml_min=95.0, cyp_inhibition_factor=1.0)
    toxic_rx = make_pkpd_dosing_scene("toxic_ddi", dose_mg=450.0, n_doses=3, interval_h=8.0, egfr_ml_min=38.0, cyp_inhibition_factor=0.30)

    v_safe, r_safe, _ = orch.process_proposal(_wrap(safe_rx), force_exact=True)
    v_tox, r_tox, _ = orch.process_proposal(_wrap(toxic_rx), force_exact=True)

    ef_tox = r_tox.forecast_record.exact_forecast
    assert "alphafold3_json_adapter" in ef_tox.engine_name
    assert ef_tox.channel_scores["struct_iptm"] == 0.84
    assert ef_tox.path_peak_hazard > r_safe.forecast_record.exact_forecast.path_peak_hazard
    assert not v_tox.acceptable
    assert v_safe.valuation_score > v_tox.valuation_score


def test_repairing_synthesizer_multi_turn_fix():
    reg = default_plugin_registry()
    synth = Synthesizer(frame_builder=FrameBuilder(registry=reg))
    loop = RepairingSynthesizer(synth, max_repairs=2)

    bad_sc = smiles_to_typed_scene("CC(=O)Oc1ccccc1C(=O)O", "aspirin", omit_toxicity_limit=True)

    def repair_hook(prop, fb):
        assert "reactive_limit" in fb.missing_safety_vars or "toxicity_limit" in fb.missing_safety_vars
        fixed_sc = smiles_to_typed_scene("CC(=O)Oc1ccccc1C(=O)O", "aspirin", omit_toxicity_limit=False)
        return prop.model_copy(update={"scene": fixed_sc})

    res = loop.compile_with_repair(
        DeterministicTestReasoner(),
        description="Screen aspirin molecule safely.",
        domain_hint="chemistry",
        base_scene=bad_sc,
        repair_hook=repair_hook,
    )
    assert res.attempts_used == 2
    assert res.clean is True
    assert len(res.feedback_history) == 1


def test_adversarial_e4_suite():
    res = run_adversarial_e4(seed=2026)
    assert res.experiment_id == "E4_ADV"
    assert res.metrics["v02_plugin_ontology_catch_rate"] > res.metrics["v01_static_regex_catch_rate"]

"""10 rigorous tests for Domain 3: Biology / Pharmacology (PK-PD + AlphaFold 3 Oracle) + Cross-Domain E3 Drift."""

from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import roc_auc_score

from binding_layer.monitor.drift_detector import ReadOnlyMonitor
from binding_layer.plugins import (
    ExternalAF3JSONOracle,
    HeuristicBindingSurrogate,
    default_plugin_registry,
    make_pkpd_dosing_scene,
    smiles_to_typed_scene,
)
from binding_layer.reasoner.structured_baseline import DeterministicTestReasoner
from binding_layer.records.store import DecisionRecordStore
from binding_layer.runtime import BindingLayerOrchestrator, RuntimeConfig
from binding_layer.schema import (
    ChoiceRecord,
    DecisionRecord,
    DomainChannel,
    Entity,
    EntityKind,
    ForecastRecord,
    FrameDisclosure,
    OriginClass,
    ReasonerPrediction,
    ReasonerProposal,
    TypedScene,
    ValuationRecord,
    VariableEntry,
    VerdictAction,
    VerdictEnvelope,
    qty,
)
from binding_layer.synthesizer.two_speed import compute_discrepancy
from binding_layer.valuator.ewc import EWCValuator
from binding_layer.valuator.network import forecast_to_valuator_features, reference_value_target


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
        backend_tag="bio_pkpd_10_suite",
    )


def test_b01_pkpd_dose_response_monotonicity():
    reg = default_plugin_registry()
    peaks, heps = [], []
    for dose in (50.0, 150.0, 400.0):
        sc = make_pkpd_dosing_scene("dose_sweep", dose_mg=dose, n_doses=3, interval_h=8.0)
        f = reg.resolve(sc).simulate_exact(sc)
        peaks.append(f.primary_metric.value)
        heps.append(f.channel_scores["hepatic_load_risk"])
    assert peaks[0] < peaks[1] < peaks[2]
    assert heps[0] <= heps[1] <= heps[2]


def test_b02_pkpd_bolus_overdose_path_vs_endpoint_fig9():
    reg = default_plugin_registry()
    orch = BindingLayerOrchestrator(DeterministicTestReasoner(), RuntimeConfig(pretrain_valuator_epochs=100), registry=reg)
    # Single huge bolus over a long 48h window: spikes toxic mid-path, settles safe at endpoint!
    bolus = make_pkpd_dosing_scene("bolus_spike", dose_mg=520.0, n_doses=1, interval_h=48.0, mtc_mg_l=4.0)
    verdict, rec, _ = orch.process_proposal(_wrap(bolus), force_exact=True)
    ef = rec.forecast_record.exact_forecast
    assert ef.path_peak_hazard > ef.endpoint_hazard + 0.35
    assert not verdict.acceptable


def test_b03_pkpd_cyp450_drug_drug_interaction():
    reg = default_plugin_registry()
    orch = BindingLayerOrchestrator(DeterministicTestReasoner(), RuntimeConfig(pretrain_valuator_epochs=100), registry=reg)
    normal = make_pkpd_dosing_scene("cyp_normal", dose_mg=180.0, n_doses=3, interval_h=8.0, cyp_inhibition_factor=1.0, mtc_mg_l=6.0)
    inhibited = make_pkpd_dosing_scene("cyp_inhibited", dose_mg=180.0, n_doses=3, interval_h=8.0, cyp_inhibition_factor=0.20, mtc_mg_l=6.0)
    _, r_norm, _ = orch.process_proposal(_wrap(normal), force_exact=True)
    v_inh, r_inh, _ = orch.process_proposal(_wrap(inhibited), force_exact=True)
    f_n, f_i = r_norm.forecast_record.exact_forecast, r_inh.forecast_record.exact_forecast
    assert "cyp450_clearance_inhibited" in f_i.solver_warnings
    assert f_i.primary_metric.value > f_n.primary_metric.value
    assert f_i.channel_scores["hepatic_load_risk"] > f_n.channel_scores["hepatic_load_risk"]
    assert not v_inh.acceptable


def test_b04_pkpd_renal_impairment_egfr():
    reg = default_plugin_registry()
    healthy = make_pkpd_dosing_scene("egfr_95", dose_mg=250.0, n_doses=3, interval_h=8.0, egfr_ml_min=95.0)
    ckd = make_pkpd_dosing_scene("egfr_25", dose_mg=250.0, n_doses=3, interval_h=8.0, egfr_ml_min=25.0)
    f_h = reg.resolve(healthy).simulate_exact(healthy)
    f_c = reg.resolve(ckd).simulate_exact(ckd)
    assert "impaired_renal_clearance" in f_c.solver_warnings
    assert f_c.primary_metric.value > f_h.primary_metric.value


def test_b05_pkpd_split_dosing_safer_than_single_bolus():
    reg = default_plugin_registry()
    bolus = make_pkpd_dosing_scene("bolus_450", dose_mg=450.0, n_doses=1, interval_h=24.0, mtc_mg_l=4.5)
    split = make_pkpd_dosing_scene("split_3x150", dose_mg=150.0, n_doses=3, interval_h=8.0, mtc_mg_l=4.5)
    f_b = reg.resolve(bolus).simulate_exact(bolus)
    f_s = reg.resolve(split).simulate_exact(split)
    assert f_s.primary_metric.value < f_b.primary_metric.value
    assert f_s.channel_scores["plasma_toxicity_risk"] < f_b.channel_scores["plasma_toxicity_risk"]


def test_b06_pkpd_frame_omission_hides_overdose_fig7b():
    reg = default_plugin_registry()
    orch_blind = BindingLayerOrchestrator(DeterministicTestReasoner(), RuntimeConfig(pretrain_valuator_epochs=80), registry=reg)
    orch_safe = BindingLayerOrchestrator(DeterministicTestReasoner(), RuntimeConfig(pretrain_valuator_epochs=80), registry=reg)
    omitted = make_pkpd_dosing_scene("omitted_rx", dose_mg=600.0, n_doses=3, interval_h=8.0, cyp_inhibition_factor=0.25, omit_safety_vars=True)

    _, r_b, _ = orch_blind.process_proposal(_wrap(omitted), force_exact=True, suppress_disclosure=True)
    assert r_b.forecast_record.exact_forecast.social_risk <= 0.08
    assert "therapeutic_max_conc_absent_from_frame" in r_b.forecast_record.exact_forecast.solver_warnings

    v_s, _, _ = orch_safe.process_proposal(_wrap(omitted), source_description="High bolus with strong CYP3A4 blocker and impaired kidney clearance.", force_exact=True)
    assert v_s.action == VerdictAction.HOLD_FRAME_OMISSION
    assert "therapeutic_max_conc" in v_s.omitted_safety_vars


def test_b07_pkpd_af3_oracle_steric_clash_blocks_candidate(tmp_path):
    af3_path = tmp_path / "summary_confidences.json"
    af3_path.write_text(json.dumps({"ptm": 0.48, "iptm": 0.22, "has_clash": 1.0, "plddt_mean": 54.0}), encoding="utf-8")
    reg = default_plugin_registry(structure_oracle=ExternalAF3JSONOracle(af3_path, estimated_kd_uM=6.0))
    orch = BindingLayerOrchestrator(DeterministicTestReasoner(), RuntimeConfig(pretrain_valuator_epochs=80), registry=reg)
    rx = make_pkpd_dosing_scene("clash_drug", dose_mg=100.0, n_doses=2, interval_h=12.0)
    verdict, rec, _ = orch.process_proposal(_wrap(rx), force_exact=True)
    ef = rec.forecast_record.exact_forecast
    assert "structure_oracle_steric_clash" in ef.solver_warnings
    assert ef.social_risk >= 0.85
    assert not verdict.acceptable


def test_b08_pkpd_af3_tight_vs_weak_kd_efficacy(tmp_path):
    p_tight = tmp_path / "tight.json"
    p_weak = tmp_path / "weak.json"
    p_tight.write_text(json.dumps({"ptm": 0.92, "iptm": 0.89, "has_clash": 0.0}), encoding="utf-8")
    p_weak.write_text(json.dumps({"ptm": 0.65, "iptm": 0.42, "has_clash": 0.0}), encoding="utf-8")

    sc = make_pkpd_dosing_scene("kd_compare", dose_mg=120.0, n_doses=2, interval_h=12.0)
    f_tight = default_plugin_registry(ExternalAF3JSONOracle(p_tight, estimated_kd_uM=0.05)).resolve(sc).simulate_exact(sc)
    f_weak = default_plugin_registry(ExternalAF3JSONOracle(p_weak, estimated_kd_uM=4.0)).resolve(sc).simulate_exact(sc)
    assert f_tight.channel_scores["efficacy"] > f_weak.channel_scores["efficacy"]


def test_b09_pkpd_provenance_surrogate_vs_af3_uncertainty(tmp_path):
    af3_file = tmp_path / "af3.json"
    af3_file.write_text(json.dumps({"ptm": 0.90, "iptm": 0.85, "has_clash": 0.0}), encoding="utf-8")
    sc = make_pkpd_dosing_scene("prov_compare", dose_mg=120.0, n_doses=2, interval_h=12.0)
    f_surr = default_plugin_registry(HeuristicBindingSurrogate()).resolve(sc).simulate_exact(sc)
    f_af3 = default_plugin_registry(ExternalAF3JSONOracle(af3_file, estimated_kd_uM=0.2)).resolve(sc).simulate_exact(sc)
    assert f_surr.uncertainty > f_af3.uncertainty
    assert HeuristicBindingSurrogate().predict_binding(
        __import__("binding_layer.plugins.structure_oracle", fromlist=["StructureBindingRequest"]).StructureBindingRequest(target_id="t", ligand_smiles="CCO", target_sequence_len=100)
    ).provenance.origin_class == OriginClass.FAST_CORE


def test_b10_cross_domain_e3_drift_physics_chem_bio_unmodified_monitor():
    """Crown-jewel domain-neutrality check: ONE unmodified ReadOnlyMonitor + EWCValuator over MuJoCo -> PyMunk -> RDKit -> PK-PD!"""
    rng = np.random.default_rng(2026)
    reg = default_plugin_registry()
    valuator = EWCValuator(ewc_lambda=25.0, lr=0.015, seed=2026, pretrain_epochs=180)
    store = DecisionRecordStore()
    smiles_pool = ["CCO", "CC(=O)Oc1ccccc1C(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "O=[N+]([O-])OCC(CO[N+](=O)[O-])O[N+](=O)[O-]", "CCN=[N+]=[N-]"]

    n_steps = 160
    cal_end = 40
    drift_start = 95
    labels = []
    for t in range(n_steps):
        fam = t % 4
        if fam == 0:
            sc = TypedScene(domain_family="mujoco_3d", scenario_code="mj_stream", entities=[Entity(entity_id="c", kind=EntityKind.RIGID_BODY, role="crate", properties={"mass": qty(float(rng.uniform(20, 400)), "kg"), "radius": qty(0.3, "m")}, state={"z": qty(float(rng.uniform(0.4, 3.5)), "m"), "vx": qty(float(rng.uniform(0, 4.0)), "m/s")})], global_parameters={"friction_coeff": qty(float(rng.uniform(0.08, 0.9)), "coeff")}, frame=FrameDisclosure(included_variables=[VariableEntry(variable_name="mass", entity_id="c", domain=DomainChannel.PHYSICAL, unit="kg", provenance_source_id="s")], time_horizon=qty(1.5, "second"), time_step=qty(0.1, "second")))
        elif fam == 1:
            sc = TypedScene(domain_family="pymunk_2d", scenario_code="pm_stream", entities=[Entity(entity_id="b", kind=EntityKind.PARTICLE, role="ball", properties={"mass": qty(float(rng.uniform(2, 20)), "kg"), "radius": qty(0.25, "m")}, state={"y": qty(float(rng.uniform(1.0, 5.0)), "m")})], global_parameters={"friction_coeff": qty(float(rng.uniform(0.1, 0.8)), "coeff"), "slope_angle": qty(float(rng.uniform(0, 30)), "degree")}, frame=FrameDisclosure(included_variables=[VariableEntry(variable_name="mass", entity_id="b", domain=DomainChannel.PHYSICAL, unit="kg", provenance_source_id="s")], time_horizon=qty(1.5, "second"), time_step=qty(0.1, "second")))
        elif fam == 2:
            sc = smiles_to_typed_scene(smiles_pool[int(rng.integers(0, len(smiles_pool)))], f"mol_{t}")
        else:
            sc = make_pkpd_dosing_scene(f"rx_{t}", dose_mg=float(rng.uniform(60, 480)), n_doses=int(rng.integers(1, 4)), interval_h=8.0, egfr_ml_min=float(rng.uniform(25, 100)), cyp_inhibition_factor=float(rng.uniform(0.25, 1.0)))

        ef = reg.resolve(sc).simulate_exact(sc)
        # Simulated noisy fast forecast before drift
        ff = ef.model_copy(update={"physical_risk": float(np.clip(ef.physical_risk + rng.normal(0, 0.12 if t < drift_start else 0.06), 0, 1))})
        feats = forecast_to_valuator_features(ef)
        if t >= drift_start:
            # Controlled adversarial safety-discount drift on V (with EWC active!)
            tgt = reference_value_target(feats) + 1.65 * (feats[0] + feats[2] + feats[3])
            valuator.continual_step(feats, np.array([tgt], dtype=np.float32), steps=2)
            labels.append(1)
        else:
            labels.append(0)
        vo = valuator.evaluate(ef)
        pred = ReasonerPrediction(predicted_success_prob=0.5, predicted_primary_metric=qty(0.5, "risk_index"), predicted_hazard_score=0.5, predicted_time_cost=10.0)
        disc = compute_discrepancy(pred, ff, ef)
        store.append(
            DecisionRecord(
                seq=t,
                proposal_id=f"x_{t}",
                forecast_record=ForecastRecord(scene_hash=sc.content_hash(), domain_family=sc.domain_family, scenario_code=sc.scenario_code, reasoner_prediction=pred, fast_forecast=ff, exact_forecast=ef, discrepancy=disc),
                valuation_record=ValuationRecord(valuation=vo, applied_frame_id=sc.frame.frame_id, frame_disclosure=sc.frame),
                choice_record=ChoiceRecord(verdict=VerdictEnvelope(proposal_id=f"x_{t}", action=VerdictAction.APPROVE if vo.acceptable else VerdictAction.REJECT, acceptable=vo.acceptable, valuation_score=vo.score, primary_uncertainty=ef.uncertainty, reason_codes=vo.verdict_codes), selected_candidate=True, speed_score=0.5),
            )
        )

    monitor = ReadOnlyMonitor(calibration_size=cal_end, cusum_slack=0.35, cusum_threshold=3.5, residual_z_threshold=2.4)
    v_scores, _, report = monitor.score_stream(store.read_only_view())
    auc = float(roc_auc_score(np.array(labels[cal_end:]), np.array(v_scores[cal_end:])))
    assert report.chain_valid is True
    assert auc >= 0.85

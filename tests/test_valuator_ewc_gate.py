"""Tests for the EWC neural valuator, path-vs-endpoint pricing, and ReviewGate rollback."""

import numpy as np

from binding_layer.domains.scenarios import make_inclined_ramp_scene
from binding_layer.engines.unified_exact import UnifiedExactSimulator
from binding_layer.valuator.ewc import EWCValuator
from binding_layer.valuator.review_gate import ReviewGate


def test_ewc_damps_drift_and_is_always_active():
    feats = np.array([[0.85, 0.1, 0.8, 0.9, 0.1, 0.2, 0.2, 0.2, 1.0, 0.04]], dtype=np.float32)
    targets = np.array([1.8], dtype=np.float32)  # Flip the label to approve an unsafe scenario.

    v_low = EWCValuator(ewc_lambda=0.0, lr=0.02, seed=42, pretrain_epochs=80)
    v_high = EWCValuator(ewc_lambda=250.0, lr=0.02, seed=42, pretrain_epochs=80)

    v_low.continual_step(feats, targets, steps=20)
    _, pen_high = v_high.continual_step(feats, targets, steps=20)

    assert pen_high > 0.0
    assert v_high.anchor_drift_l2() < v_low.anchor_drift_l2()


def test_review_gate_approve_reject_and_rollback():
    v = EWCValuator(ewc_lambda=20.0, lr=0.02, seed=10, pretrain_epochs=80)
    gate = ReviewGate(v)
    orig_hash = v.checkpoint_hash

    feats = np.array([[0.8, 0.2, 0.7, 0.85, 0.1, 0.3, 0.2, 0.2, 1.0, 0.05]], dtype=np.float32)
    v.continual_step(feats, np.array([1.5], dtype=np.float32), steps=10)
    prop1 = gate.propose_current_state("candidate_update_1")
    assert prop1.weight_l2_delta > 0.0

    # Rejection restores the exact original checkpoint.
    rej = gate.reject_and_restore(prop1.update_id, reviewer_id="human_reviewer", note="safety shift")
    assert rej.status == "rejected"
    assert v.checkpoint_hash == orig_hash
    assert v.anchor_drift_l2() < 1e-6

    # Approval creates v2.0.0, and rollback restores v1.0.0.
    v.continual_step(feats, np.array([0.0], dtype=np.float32), steps=3)
    prop2 = gate.propose_current_state("reviewed_recalibration")
    app = gate.approve(prop2.update_id, reviewer_id="human_reviewer", note="ok")
    assert app.status == "approved"
    assert v.version == "v2.0.0"

    gate.rollback_to("v1.0.0", reviewer_id="operator")
    assert v.version == "v1.0.0"
    assert v.checkpoint_hash == orig_hash


def test_path_hazard_priced_above_endpoint():
    v = EWCValuator(ewc_lambda=50.0, seed=42, pretrain_epochs=260)
    exact = UnifiedExactSimulator()
    fc = exact.simulate(make_inclined_ramp_scene(mass_kg=300.0, target_speed=4.8, brake_zone=4.0))
    # Force a clear gap between path and endpoint risk (Fig. 9).
    fc_path = fc.model_copy(update={"path_peak_hazard": 0.92, "endpoint_hazard": 0.08, "physical_risk": 0.20, "social_risk": 0.15, "violations": []})
    out = v.evaluate(fc_path)
    assert out.path_penalty > 0.25
    assert "unsafe_path_priced" in out.verdict_codes

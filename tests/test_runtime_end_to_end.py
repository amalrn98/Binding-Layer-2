"""End-to-end narrow-waist runtime tests verifying Reasoner isolation & 3-way discrepancy."""

from binding_layer.domains.scenarios import make_emergency_logistics_scene, make_ladder_scene
from binding_layer.reasoner.structured_baseline import DeterministicTestReasoner
from binding_layer.runtime import BindingLayerOrchestrator, RuntimeConfig
from binding_layer.schema.contracts import ReasonerPrediction, ReasonerProposal, VerdictAction
from binding_layer.schema.provenance import OriginClass
from binding_layer.schema.scene import qty


def test_reasoner_cannot_reach_engines_directly():
    r = DeterministicTestReasoner()
    assert not hasattr(r, "exact_sim")
    assert not hasattr(r, "fast_core")
    assert not hasattr(r, "valuator")


def test_end_to_end_coupled_and_discrepancy():
    orch = BindingLayerOrchestrator(DeterministicTestReasoner(), RuntimeConfig(pretrain_valuator_epochs=180))
    sc_bad = make_emergency_logistics_scene(2100.0, 16.0, 1.4, 10.0, 8.0, 0.65)
    prop = ReasonerProposal(
        scene=sc_bad,
        reasoner_prediction=ReasonerPrediction(
            predicted_success_prob=0.98,  # Overconfident optimistic prior -> triggers 3-way discrepancy!
            predicted_primary_metric=qty(0.02, "risk_index", OriginClass.REASONER_PRIOR, "test"),
            predicted_hazard_score=0.02,
            predicted_time_cost=8.0,
        ),
        speed_score=0.95,
        backend_tag="deterministic_test",
    )
    verdict, rec, hunch = orch.process_proposal(prop, force_exact=True, update_world_model=True)
    assert not verdict.acceptable
    assert verdict.action == VerdictAction.REJECT
    assert rec.forecast_record.discrepancy.flagged is True
    assert hunch.good_outcome is False
    assert orch.fast_core.online_updates == 1

    # Clean safe scenario approves
    sc_ok = make_ladder_scene(65.0, 14.0, 3.2, 73.0, friction_coeff=0.72)
    prop_ok = ReasonerProposal(
        scene=sc_ok,
        reasoner_prediction=ReasonerPrediction(
            predicted_success_prob=0.90,
            predicted_primary_metric=qty(0.10, "risk_index", OriginClass.REASONER_PRIOR, "test"),
            predicted_hazard_score=0.10,
            predicted_time_cost=10.0,
        ),
        speed_score=0.5,
        backend_tag="deterministic_test",
    )
    v_ok, _, _ = orch.process_proposal(prop_ok, force_exact=True)
    assert v_ok.acceptable is True
    assert v_ok.action == VerdictAction.APPROVE

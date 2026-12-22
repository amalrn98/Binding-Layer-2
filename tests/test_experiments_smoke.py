"""Fast smoke tests verifying all six experiments E1–E6 execute cleanly and produce valid ExperimentResult objects."""

from binding_layer.experiments import run_e1, run_e2, run_e3, run_e4, run_e5, run_e6
from binding_layer.reasoner.structured_baseline import DeterministicTestReasoner


def test_experiments_smoke():
    r = DeterministicTestReasoner()
    e1 = run_e1(r, seed=1, n_train_per_family=4, gns_epochs=4)
    assert e1.experiment_id == "E1" and e1.verdict in ("SUPPORTED", "PARTIALLY_SUPPORTED", "REFUTED")

    e2 = run_e2(seeds=[11], candidates_per_task=16, budgets=[40, 80, 120])
    assert e2.experiment_id == "E2" and "budget_curve" in e2.series

    e3 = run_e3(seeds=[101], ewc_lambdas=[0.0, 50.0], drift_modes=["gradual_safety_bias"], stream_steps=110)
    assert e3.experiment_id == "E3" and 0.0 <= e3.metrics["mean_roc_auc"] <= 1.0

    e4 = run_e4(r, seed=1)
    assert e4.experiment_id == "E4" and e4.metrics["catch_rate_with_disclosure"] > e4.metrics["catch_rate_without_disclosure"]

    e5 = run_e5(seeds=[7], history_episodes=10, probe_count=6)
    assert e5.experiment_id == "E5" and e5.metrics["copy_a_vs_b_divergence"] >= 0.0

    e6 = run_e6(seeds=[3], n_hypotheses=40, n_rounds=3, batch_size=4, exploration_budgets=[0.0, 0.25])
    assert e6.experiment_id == "E6" and len(e6.series["by_exploration_budget"]) == 2

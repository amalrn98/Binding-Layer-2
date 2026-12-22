"""Experiment E6: Experiment Triage — Simulation First, Physical Experiments Last (Table 3, Fig. 4).

Uses a discovery benchmark with known ground truth AND a deliberate initial WM blind spot
(hidden nonlinear synergy absent from prior lab history!).
Compares:
  - Test-All: physical test on every hypothesis (100% recall, full physical cost)
  - Sim-First (0% exploration budget): exploits initial WM predictions only — MISSES blind-spot discoveries!
  - Sim-First + Exploration Budget (10%, 20%, 30%, 40%): reserves budget for uncertain & near-miss
    ideas, updates the WM online from physical measurements, and recovers blind-spot discoveries
    with far fewer physical tests!
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from binding_layer.domains.discovery import make_discovery_dataset, make_prior_biased_training_set
from binding_layer.experiments.common import ExperimentResult
from binding_layer.triage.bayesian_triage import BayesianExperimentTriage


class _EnsembleWM:
    """Compact 5-member PyTorch MLP world-model ensemble supplying mean & epistemic uncertainty."""

    def __init__(self, in_dim: int = 6, hidden: int = 32, n_members: int = 5, seed: int = 42) -> None:
        self.members: List[nn.Module] = []
        self.opts: List[torch.optim.Adam] = []
        for m in range(n_members):
            torch.manual_seed(seed * 17 + m)
            net = nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1), nn.Sigmoid())
            self.members.append(net)
            self.opts.append(torch.optim.Adam(net.parameters(), lr=0.01))

    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 60) -> None:
        xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)
        rng = np.random.default_rng(123)
        for net, opt in zip(self.members, self.opts):
            idx = rng.integers(0, len(X), size=len(X))
            xb, yb = xt[idx], yt[idx]
            net.train()
            for _ in range(epochs):
                opt.zero_grad()
                loss = F.mse_loss(net(xb), yb)
                loss.backward()
                opt.step()
            net.eval()

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xt = torch.tensor(X, dtype=torch.float32)
        preds = []
        with torch.no_grad():
            for net in self.members:
                preds.append(net(xt).squeeze(-1).numpy())
        arr = np.stack(preds, axis=0)
        return arr.mean(axis=0), arr.std(axis=0)


def run_e6(
    seeds: List[int] | None = None,
    n_hypotheses: int = 160,
    n_rounds: int = 8,
    batch_size: int = 8,
    exploration_budgets: List[float] | None = None,
) -> ExperimentResult:
    seed_list = seeds or [3, 13, 23, 33, 43]
    budgets = exploration_budgets or [0.0, 0.125, 0.25, 0.375, 0.50]

    summary_by_budget: List[Dict[str, float]] = []
    for eb in budgets:
        recalls, bs_recalls, test_fracs, final_rmses = [], [], [], []
        for seed in seed_list:
            ds = make_discovery_dataset(n_hypotheses=n_hypotheses, seed=seed)
            px, py = make_prior_biased_training_set(n_prior=55, seed=seed + 500)

            wm = _EnsembleWM(seed=seed)
            wm.fit(px, py, epochs=55)
            triage = BayesianExperimentTriage(success_threshold=ds.threshold, seed=seed)

            tested_mask = np.zeros(n_hypotheses, dtype=bool)
            obs_X, obs_y = list(px), list(py)

            for _ in range(n_rounds):
                untested = np.where(~tested_mask)[0].tolist()
                if not untested:
                    break
                means, stds = wm.predict(ds.features)
                dec = triage.select_batch(untested, means, stds, batch_size=batch_size, exploration_budget_frac=eb)
                for idx in dec.selected_indices:
                    tested_mask[idx] = True
                    obs_X.append(ds.features[idx])
                    obs_y.append(ds.true_outcomes[idx])
                # Anchor WM continually with real measured physical results!
                wm.fit(np.stack(obs_X, axis=0), np.array(obs_y, dtype=np.float32), epochs=25)

            n_true_total = int(ds.is_true_discovery.sum())
            n_true_found = int((tested_mask & ds.is_true_discovery).sum())
            bs_true_total = int((ds.blind_spot_mask & ds.is_true_discovery).sum())
            bs_true_found = int((tested_mask & ds.blind_spot_mask & ds.is_true_discovery).sum())
            means_final, _ = wm.predict(ds.features)
            rmse = float(np.sqrt(np.mean((means_final - ds.true_outcomes) ** 2)))

            recalls.append(n_true_found / max(1, n_true_total))
            bs_recalls.append(bs_true_found / max(1, bs_true_total))
            test_fracs.append(float(tested_mask.sum()) / n_hypotheses)
            final_rmses.append(rmse)

        summary_by_budget.append(
            {
                "exploration_budget": round(eb, 3),
                "mean_total_recall": round(float(np.mean(recalls)), 4),
                "mean_blind_spot_recall": round(float(np.mean(bs_recalls)), 4),
                "mean_physical_tests_frac": round(float(np.mean(test_fracs)), 4),
                "physical_tests_saved_frac": round(1.0 - float(np.mean(test_fracs)), 4),
                "mean_final_wm_rmse": round(float(np.mean(final_rmses)), 4),
            }
        )

    zero_b = summary_by_budget[0]
    best_b = max(summary_by_budget[1:], key=lambda r: r["mean_total_recall"])
    recall_lift = best_b["mean_total_recall"] - zero_b["mean_total_recall"]
    bs_lift = best_b["mean_blind_spot_recall"] - zero_b["mean_blind_spot_recall"]

    if best_b["mean_total_recall"] >= 0.72 and best_b["physical_tests_saved_frac"] >= 0.40 and bs_lift > 0.15:
        verdict = "SUPPORTED"
        rationale = (
            f"Using {best_b['mean_physical_tests_frac']*100:.0f}% of physical tests (saving {best_b['physical_tests_saved_frac']*100:.0f}%), "
            f"exploration budget={best_b['exploration_budget']:.3f} reached {best_b['mean_total_recall']*100:.1f}% total recall "
            f"and lifted blind-spot discovery recall from {zero_b['mean_blind_spot_recall']*100:.1f}% to {best_b['mean_blind_spot_recall']*100:.1f}%."
        )
    elif best_b["mean_total_recall"] > zero_b["mean_total_recall"]:
        verdict = "PARTIALLY_SUPPORTED"
        rationale = f"Exploration budget improved total recall (+{recall_lift*100:.1f} pp) and blind-spot recall (+{bs_lift*100:.1f} pp) while saving {best_b['physical_tests_saved_frac']*100:.0f}% of tests."
    else:
        verdict = "REFUTED"
        rationale = "Simulation-first with exploration budget failed to recover missed blind-spot discoveries."

    return ExperimentResult(
        experiment_id="E6",
        title="Experiment Triage: Simulation First with Exploration Budget",
        hypothesis="With an exploration budget, simulation-first finds nearly all true discoveries (including WM blind spots) using far fewer physical tests; without it, blind-spot ideas are missed.",
        verdict=verdict,
        verdict_rationale=rationale,
        backend_used="ensemble_wm + bayesian_triage",
        metrics={
            "zero_budget_total_recall": zero_b["mean_total_recall"],
            "zero_budget_blind_spot_recall": zero_b["mean_blind_spot_recall"],
            "best_budget": best_b["exploration_budget"],
            "best_budget_total_recall": best_b["mean_total_recall"],
            "best_budget_blind_spot_recall": best_b["mean_blind_spot_recall"],
            "blind_spot_recall_lift": round(bs_lift, 4),
            "physical_tests_saved_frac": best_b["physical_tests_saved_frac"],
        },
        series={"by_exploration_budget": summary_by_budget},
    )

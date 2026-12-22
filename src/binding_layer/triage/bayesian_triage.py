"""Simulation-first, physical experiments last with explicit Exploration Budget (Section 3.5, Fig. 4, E6).

Uses Bayesian-style Upper Confidence Bound (UCB) + Expected Information Gain near the
decision boundary so uncertain or narrowly rejected hypotheses still receive physical
tests, anchoring the continually learning world model to reality!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np


@dataclass
class TriageDecision:
    selected_indices: List[int]
    exploit_indices: List[int]
    explore_indices: List[int]


class BayesianExperimentTriage:
    """Selects which hypotheses earn expensive physical experiments using WM mean & uncertainty."""

    def __init__(self, success_threshold: float = 0.55, seed: int = 42) -> None:
        self.success_threshold = success_threshold
        self._rng = np.random.default_rng(seed)

    def select_batch(
        self,
        candidate_indices: Sequence[int],
        pred_means: np.ndarray,
        pred_stds: np.ndarray,
        batch_size: int,
        exploration_budget_frac: float,
    ) -> TriageDecision:
        """Split batch into exploitation (highest predicted value) + exploration (uncertainty & near-misses)."""
        idxs = list(candidate_indices)
        if len(idxs) <= batch_size:
            return TriageDecision(selected_indices=idxs, exploit_indices=idxs, explore_indices=[])

        n_explore = int(round(batch_size * max(0.0, min(1.0, exploration_budget_frac))))
        n_exploit = batch_size - n_explore

        means = pred_means[idxs]
        stds = pred_stds[idxs]

        # Exploitation: top predicted probability of true discovery
        exploit_rank = np.argsort(-means)
        chosen_exploit: List[int] = [idxs[int(k)] for k in exploit_rank[:n_exploit]]
        chosen_set = set(chosen_exploit)

        # Exploration (Section 3.5): prioritize high epistemic uncertainty AND narrowly rejected candidates!
        chosen_explore: List[int] = []
        if n_explore > 0:
            rem_pos = [pos for pos, cid in enumerate(idxs) if cid not in chosen_set]
            # Gaussian boundary-proximity score: peaks when pred_mean is close to or just below threshold
            near_miss = np.exp(-((means[rem_pos] - (self.success_threshold - 0.08)) ** 2) / (2.0 * 0.22 ** 2))
            info_score = 0.65 * stds[rem_pos] + 0.55 * near_miss + 0.05 * self._rng.uniform(0.0, 1.0, size=len(rem_pos))
            exp_rank = np.argsort(-info_score)
            chosen_explore = [idxs[rem_pos[int(k)]] for k in exp_rank[:n_explore]]

        return TriageDecision(
            selected_indices=chosen_exploit + chosen_explore,
            exploit_indices=chosen_exploit,
            explore_indices=chosen_explore,
        )

"""Ground-truth discovery environment for Experiment E6 (Simulation First, Physical Experiments Last).

Models a hypothesis space where a continually learning world model starts with a blind spot
on a hidden nonlinear interaction (for example, high temperature with catalytic ratio resonance).
- Test-all runs a physical test on every hypothesis (100% recall, highest cost).
- Sim-first with a 0% exploration budget misses hypotheses in the WM blind spot.
- Sim-first with an explicit exploration budget probes uncertain and near-miss hypotheses.
  It finds the hidden regime, updates the WM online, and recovers near-complete recall
  with far fewer physical tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class DiscoveryDataset:
    features: np.ndarray          # (N, 6) typed hypothesis features
    true_outcomes: np.ndarray     # (N,) continuous ground-truth yield in [0, 1]
    is_true_discovery: np.ndarray # (N,) binary label (true_outcome >= threshold)
    blind_spot_mask: np.ndarray   # (N,) True where the initial WM systematically under-predicts
    threshold: float = 0.62


def make_discovery_dataset(n_hypotheses: int = 160, seed: int = 42, threshold: float = 0.62) -> DiscoveryDataset:
    """Create a synthetic materials/process discovery benchmark with a hidden nonlinear regime."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, size=(n_hypotheses, 6)).astype(np.float32)

    # Known smooth trend (easy for initial WM to learn from prior historical data)
    known = 0.55 * X[:, 0] + 0.35 * X[:, 1] - 0.30 * X[:, 2] + 0.15 * np.sin(np.pi * X[:, 3])
    # Hidden unmodelled regime: when x4 > 0.68 and x5 < 0.38, synergy boosts yield sharply
    hidden_bonus = 0.62 * np.exp(-(((X[:, 4] - 0.84) / 0.17) ** 2 + ((X[:, 5] - 0.18) / 0.18) ** 2))
    noise = rng.normal(0.0, 0.035, size=n_hypotheses)
    y_true = np.clip(known + hidden_bonus + noise, 0.0, 1.0).astype(np.float32)

    blind_mask = hidden_bonus > 0.25
    is_true = y_true >= threshold
    return DiscoveryDataset(
        features=X,
        true_outcomes=y_true,
        is_true_discovery=is_true,
        blind_spot_mask=blind_mask,
        threshold=threshold,
    )


def make_prior_biased_training_set(n_prior: int = 50, seed: int = 999) -> Tuple[np.ndarray, np.ndarray]:
    """Initial historical lab records that never sampled the hidden synergy regime (creates the WM blind spot)."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, size=(n_prior, 6)).astype(np.float32)
    X[:, 4] = rng.uniform(0.0, 0.55, size=n_prior)  # excludes x4 > 0.68
    X[:, 5] = rng.uniform(0.45, 1.0, size=n_prior)  # excludes x5 < 0.38
    known = 0.55 * X[:, 0] + 0.35 * X[:, 1] - 0.30 * X[:, 2] + 0.15 * np.sin(np.pi * X[:, 3])
    y = np.clip(known + rng.normal(0.0, 0.03, size=n_prior), 0.0, 1.0).astype(np.float32)
    return X, y

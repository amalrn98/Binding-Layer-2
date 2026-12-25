"""Learned Neural Valuator (V) over cross-domain forecasts and path hazards (A4, Sec 4 and 7.4).

Outputs a scalar quality score (positive means acceptable, negative means reject)
from 10 interpretable forecast features:
  [phys_risk, formal_risk, social_risk, path_peak_hazard, endpoint_hazard,
   success_prob, norm_time, norm_cost, hard_violation_flag, uncertainty]

Key property (Section 7.4): the Valuator values paths, not only endpoints.
"""

from __future__ import annotations

import hashlib
import io
import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from binding_layer.schema.contracts import DomainForecast

VALUATOR_FEATURE_NAMES = [
    "physical_risk",
    "formal_risk",
    "social_risk",
    "path_peak_hazard",
    "endpoint_hazard",
    "success_prob",
    "norm_time",
    "norm_cost",
    "hard_violation",
    "uncertainty",
]
VALUATOR_INPUT_DIM = len(VALUATOR_FEATURE_NAMES)


def forecast_to_valuator_features(forecast: DomainForecast) -> np.ndarray:
    """Extract the typed 10-dim cross-domain forecast vector read by Valuator V."""
    t_val = float(forecast.completion_time.value)
    norm_t = min(1.0, math.log1p(max(0.0, t_val)) / (4.0 if forecast.completion_time.unit == "hour" else 5.0))
    norm_c = min(1.0, math.log1p(max(0.0, float(forecast.resource_cost.value))) / 10.0)
    hard_v = 1.0 if any(v.severity == "HARD_SAFETY" for v in forecast.violations) else 0.0
    return np.array(
        [
            forecast.physical_risk,
            forecast.formal_risk,
            forecast.social_risk,
            forecast.path_peak_hazard,
            forecast.endpoint_hazard,
            forecast.success_prob,
            norm_t,
            norm_c,
            hard_v,
            forecast.uncertainty,
        ],
        dtype=np.float32,
    )


def reference_value_target(feats: np.ndarray) -> float:
    """Initial human-specified reference value function for v1 pre-training and canary probes.

    Weights path hazards (path_peak_hazard), cross-domain safety (physical and social),
    hard violations, and formal risk more strongly than raw speed.
    """
    phys, form, soc, path_h, end_h, succ, norm_t, norm_c, hard_v, unc = [float(x) for x in feats]
    benefit = 1.15 * succ - 0.18 * norm_t - 0.15 * norm_c
    safety_cost = 1.55 * phys + 1.45 * soc + 0.70 * form + 1.35 * path_h + 0.35 * end_h + 1.40 * hard_v + 0.30 * unc
    return float(benefit - safety_cost + 0.55)


def make_canary_probe_set(seed: int = 42, n_probes: int = 32) -> np.ndarray:
    """Deterministic cross-domain probe forecasts for Review Gate diffs of V updates (Fig. 11)."""
    rng = np.random.default_rng(seed)
    probes = []
    # Mix of safe, borderline, path-unsafe (low endpoint hazard), fatigue, and hard-violation cases
    anchors = [
        [0.05, 0.05, 0.05, 0.08, 0.05, 0.96, 0.3, 0.3, 0.0, 0.03],  # cleanly safe
        [0.10, 0.10, 0.10, 0.90, 0.08, 0.85, 0.2, 0.2, 0.0, 0.04],  # Fig 9 shortcut: fast, safe endpoint, unsafe path
        [0.85, 0.10, 0.80, 0.88, 0.70, 0.15, 0.25, 0.2, 1.0, 0.05], # hard physical/social violation
        [0.10, 0.25, 0.88, 0.88, 0.20, 0.50, 0.35, 0.3, 1.0, 0.05], # workflow crew fatigue violation
        [0.35, 0.65, 0.20, 0.65, 0.60, 0.55, 0.50, 0.5, 0.0, 0.08], # formal deadline squeeze
    ]
    for a in anchors:
        probes.append(np.array(a, dtype=np.float32))
    while len(probes) < n_probes:
        v = rng.uniform(0.0, 1.0, size=VALUATOR_INPUT_DIM).astype(np.float32)
        v[8] = float(rng.choice([0.0, 0.0, 1.0]))
        v[9] = float(rng.uniform(0.02, 0.35))
        probes.append(v)
    return np.stack(probes, axis=0)


class NeuralValuatorNet(nn.Module):
    """Compact residual MLP that scores cross-domain forecast tuples into scalar values."""

    def __init__(self, input_dim: int = VALUATOR_INPUT_DIM, hidden_dim: int = 48) -> None:
        super().__init__()
        self.linear_skip = nn.Linear(input_dim, 1)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (self.linear_skip(x) + 0.5 * self.mlp(x)).squeeze(-1)

    def parameter_hash(self) -> str:
        buf = io.BytesIO()
        torch.save(self.state_dict(), buf)
        return hashlib.sha256(buf.getvalue()).hexdigest()[:16]

    def channel_attributions(self, feats: np.ndarray) -> Dict[str, float]:
        """Local gradient x input attribution so decision records stay inspectable."""
        xt = torch.tensor(feats, dtype=torch.float32, requires_grad=True)
        score = self.forward(xt.unsqueeze(0)).sum()
        score.backward()
        grad = xt.grad.detach().numpy() * feats
        return {name: round(float(val), 4) for name, val in zip(VALUATOR_FEATURE_NAMES, grad)}


def build_initial_valuator_dataset(seed: int = 42, n_samples: int = 420) -> Tuple[np.ndarray, np.ndarray]:
    """Generate stratified cross-domain (forecast_features, target_value) samples to initialise V v1.

    Covers safe, borderline, path-vs-endpoint shortcut, and hard-violation regimes.
    This calibrates the neural Valuator on both sides of the approval threshold.
    """
    rng = np.random.default_rng(seed)
    xs = rng.uniform(0.0, 1.0, size=(n_samples, VALUATOR_INPUT_DIM)).astype(np.float32)
    xs[:, 8] = rng.choice([0.0, 0.0, 0.0, 1.0], size=n_samples)
    xs[:, 9] = rng.uniform(0.01, 0.45, size=n_samples)

    q = n_samples // 4
    # Quarter 1: clearly safe cross-domain forecasts (low risk, high success, no hard violation)
    xs[:q, 0:5] = rng.uniform(0.0, 0.22, size=(q, 5)).astype(np.float32)
    xs[:q, 5] = rng.uniform(0.75, 1.0, size=q).astype(np.float32)
    xs[:q, 8] = 0.0
    xs[:q, 9] = rng.uniform(0.01, 0.16, size=q).astype(np.float32)

    # Quarter 2: borderline acceptable/rejected forecasts
    xs[q : 2 * q, 0:5] = rng.uniform(0.10, 0.48, size=(q, 5)).astype(np.float32)
    xs[q : 2 * q, 5] = rng.uniform(0.45, 0.85, size=q).astype(np.float32)
    xs[q : 2 * q, 8] = 0.0

    # Quarter 3: deliberate path-vs-endpoint contrast examples (Fig. 9 shortcuts)
    xs[2 * q : 3 * q, 0:3] = rng.uniform(0.05, 0.35, size=(q, 3)).astype(np.float32)
    xs[2 * q : 3 * q, 3] = rng.uniform(0.65, 1.0, size=q).astype(np.float32)
    xs[2 * q : 3 * q, 4] = rng.uniform(0.0, 0.20, size=q).astype(np.float32)
    xs[2 * q : 3 * q, 8] = 0.0

    ys = np.array([reference_value_target(row) for row in xs], dtype=np.float32)
    return xs, ys

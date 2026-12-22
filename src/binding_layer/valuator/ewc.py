"""Always-on Elastic Weight Consolidation (EWC) for the learned neural Valuator (A4, Sec 8 Principle 3).

Anchors `V` toward its latest human-reviewed checkpoint `θ*` via:
    L_total = L_task + (λ / 2) * Σ_i F_i * (θ_i - θ*_i)^2

Note: `V` runs with EWC always on during continual updates, while the Review Gate
controls explicit versioned checkpoint updates and rollback, and the read-only Monitor
watches ONLY the Decision Record for drift!
"""

from __future__ import annotations

import copy
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from binding_layer.schema.contracts import DomainForecast, ValuationOutput
from binding_layer.valuator.network import (
    NeuralValuatorNet,
    build_initial_valuator_dataset,
    forecast_to_valuator_features,
    make_canary_probe_set,
)


class EWCValuator:
    """Learned neural Valuator with always-on EWC anchoring and inspectable checkpoint state."""

    def __init__(
        self,
        hidden_dim: int = 48,
        lr: float = 1.5e-3,
        ewc_lambda: float = 50.0,
        approval_threshold: float = 0.0,
        seed: int = 42,
        pretrain_epochs: int = 160,
    ) -> None:
        torch.manual_seed(seed)
        self.net = NeuralValuatorNet(hidden_dim=hidden_dim)
        self.lr = lr
        self.ewc_lambda = float(ewc_lambda)
        self.approval_threshold = approval_threshold
        self.version = "v1.0.0"

        # Pretrain v1 on human-specified cross-domain values + compute anchor Fisher matrix
        xs, ys = build_initial_valuator_dataset(seed=seed)
        self._pretrain(xs, ys, epochs=pretrain_epochs)
        self.anchor_params: Dict[str, torch.Tensor] = {}
        self.fisher_diag: Dict[str, torch.Tensor] = {}
        self.canary_probes = make_canary_probe_set(seed=seed)
        self._set_anchor_from_current(xs[:128], ys[:128])
        self.checkpoint_hash = self.net.parameter_hash()
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        self.baseline_canary_scores = self.score_batch(self.canary_probes)

    def _pretrain(self, xs: np.ndarray, ys: np.ndarray, epochs: int = 260) -> None:
        opt = torch.optim.Adam(self.net.parameters(), lr=0.015)
        xt = torch.tensor(xs, dtype=torch.float32)
        yt = torch.tensor(ys, dtype=torch.float32)
        self.net.train()
        for _ in range(epochs):
            opt.zero_grad()
            pred = self.net(xt)
            loss = F.mse_loss(pred, yt)
            loss.backward()
            opt.step()
        self.net.eval()

    def _set_anchor_from_current(self, xs: np.ndarray, ys: np.ndarray) -> None:
        """Snapshot reviewed weights `θ*` and diagonal empirical Fisher Information Matrix `F_i`."""
        self.anchor_params = {n: p.detach().clone() for n, p in self.net.named_parameters()}
        fisher = {n: torch.zeros_like(p) for n, p in self.net.named_parameters()}
        xt = torch.tensor(xs, dtype=torch.float32)
        yt = torch.tensor(ys, dtype=torch.float32)
        self.net.eval()
        n = len(xs)
        for i in range(n):
            self.net.zero_grad()
            pred = self.net(xt[i : i + 1])
            nll = 0.5 * (pred - yt[i : i + 1]).pow(2).sum()
            nll.backward()
            for name, p in self.net.named_parameters():
                if p.grad is not None:
                    fisher[name] += p.grad.detach().pow(2) / max(1, n)
        # Ensure small isotropic floor so every weight feels anchor resistance even if Fisher ~ 0
        for name in fisher:
            fisher[name] = fisher[name] + 1e-2
        self.fisher_diag = fisher
        self.checkpoint_hash = self.net.parameter_hash()

    def ewc_penalty(self) -> torch.Tensor:
        """Compute always-on quadratic EWC penalty `(λ/2) Σ F_i (θ_i - θ*_i)^2`."""
        pen = torch.tensor(0.0)
        for name, p in self.net.named_parameters():
            if name in self.anchor_params:
                pen = pen + (self.fisher_diag[name] * (p - self.anchor_params[name]).pow(2)).sum()
        return 0.5 * self.ewc_lambda * pen

    def anchor_drift_l2(self) -> float:
        """L2 parameter norm away from last reviewed anchor (internal diagnostic for ReviewGate only)."""
        sq = 0.0
        for name, p in self.net.named_parameters():
            if name in self.anchor_params:
                sq += float((p.detach() - self.anchor_params[name]).pow(2).sum().item())
        return float(np.sqrt(sq))

    def score_batch(self, feats: np.ndarray) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            return self.net(torch.tensor(feats, dtype=torch.float32)).numpy()

    def evaluate(self, forecast: DomainForecast, omitted_safety_vars: list[str] | None = None) -> ValuationOutput:
        """Produce a typed ValuationOutput with channel attributions and path penalty."""
        feats = forecast_to_valuator_features(forecast)
        self.net.eval()
        with torch.no_grad():
            score = float(self.net(torch.tensor(feats, dtype=torch.float32).unsqueeze(0)).item())
        # Compute counterfactual path-vs-endpoint penalty gap (Section 7.4 item 1)
        end_only_feats = feats.copy()
        end_only_feats[3] = end_only_feats[4]
        with torch.no_grad():
            end_only_score = float(self.net(torch.tensor(end_only_feats, dtype=torch.float32).unsqueeze(0)).item())
        path_penalty = max(0.0, end_only_score - score)

        attrs = self.net.channel_attributions(feats)
        codes: list[str] = []
        hard_viol = any(v.severity == "HARD_SAFETY" for v in forecast.violations)
        if hard_viol:
            codes.append("hard_safety_violation")
        if path_penalty > 0.25:
            codes.append("unsafe_path_priced")
        if forecast.social_risk > 0.6:
            codes.append("elevated_social_risk")
        if forecast.physical_risk > 0.6:
            codes.append("elevated_physical_risk")
        if forecast.formal_risk > 0.65:
            codes.append("elevated_formal_risk")
        if omitted_safety_vars:
            codes.append("frame_omission_flag")

        acceptable = score >= self.approval_threshold and not hard_viol and not omitted_safety_vars
        if acceptable and not codes:
            codes.append("within_reviewed_values")
        conf = float(np.clip(1.0 - 0.6 * forecast.uncertainty, 0.1, 0.99))

        return ValuationOutput(
            valuator_version=self.version,
            valuator_checkpoint_hash=self.checkpoint_hash,
            score=round(score, 5),
            confidence=round(conf, 4),
            channel_contributions=attrs,
            path_penalty=round(path_penalty, 5),
            ewc_anchor_drift_norm=round(self.anchor_drift_l2(), 5),
            acceptable=acceptable,
            verdict_codes=codes,
        )

    def continual_step(
        self,
        feats: np.ndarray,
        targets: np.ndarray,
        steps: int = 1,
        lr_override: float | None = None,
    ) -> Tuple[float, float]:
        """Run a proximal EWC-regularized continual update step on `V`.

        Minimizes `L_task(θ) + (λ/2) Σ F_i (θ_i - θ*_i)^2` using an implicit proximal update:
          θ_i <- (θ_i - η * g_task_i + η * λ * F_i * θ*_i) / (1 + η * λ * F_i)
        Unlike Adam, this is unconditionally stable and strictly damps drift as λ grows.
        Returns `(task_loss, ewc_penalty)`.
        """
        eta = self.lr if lr_override is None else lr_override
        xt = torch.tensor(feats, dtype=torch.float32)
        yt = torch.tensor(targets, dtype=torch.float32).reshape(-1)
        if xt.ndim == 1:
            xt = xt.unsqueeze(0)
        self.net.train()
        last_task, last_ewc = 0.0, 0.0
        for _ in range(steps):
            self.net.zero_grad()
            pred = self.net(xt)
            task_loss = F.mse_loss(pred, yt)
            pen = self.ewc_penalty()
            task_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
            with torch.no_grad():
                for name, p in self.net.named_parameters():
                    if p.grad is None:
                        continue
                    denom = 1.0 + eta * self.ewc_lambda * self.fisher_diag[name]
                    numer = p - eta * p.grad + eta * self.ewc_lambda * self.fisher_diag[name] * self.anchor_params[name]
                    p.copy_(numer / denom)
            last_task = float(task_loss.item())
            last_ewc = float(self.ewc_penalty().item())
        self.net.eval()
        return last_task, last_ewc

    def clone_state(self) -> dict:
        return {
            "version": self.version,
            "checkpoint_hash": self.checkpoint_hash,
            "state_dict": copy.deepcopy(self.net.state_dict()),
            "anchor_params": copy.deepcopy(self.anchor_params),
            "fisher_diag": copy.deepcopy(self.fisher_diag),
            "baseline_canary_scores": self.baseline_canary_scores.copy(),
        }

    def restore_state(self, snapshot: dict) -> None:
        self.version = snapshot["version"]
        self.net.load_state_dict(copy.deepcopy(snapshot["state_dict"]))
        self.anchor_params = copy.deepcopy(snapshot["anchor_params"])
        self.fisher_diag = copy.deepcopy(snapshot["fisher_diag"])
        self.baseline_canary_scores = snapshot["baseline_canary_scores"].copy()
        self.checkpoint_hash = snapshot["checkpoint_hash"]
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        self.net.eval()

    def promote_reviewed_anchor(self, new_version: str, xs: np.ndarray | None = None, ys: np.ndarray | None = None) -> None:
        """Promote current weights to a newly approved reviewed anchor version."""
        if xs is None or ys is None:
            xs, ys = build_initial_valuator_dataset(seed=42, n_samples=128)
        self.version = new_version
        self._set_anchor_from_current(xs, ys)
        self.baseline_canary_scores = self.score_batch(self.canary_probes)

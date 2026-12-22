"""Fast Imagination Core: Unified Graph Network-based Simulator (GNS, Sanchez-Gonzalez et al. 2020).

Encodes ANY `TypedScene` (physics particle/rigid/ladder/beam/vessel OR workflow task/crew DAG
OR coupled emergency logistics) into ONE unified node-edge tensor graph with fixed feature dims,
runs message-passing layers in PyTorch CPU, and predicts:
- physical_risk, formal_risk, social_risk
- path_peak_hazard, endpoint_hazard
- success_prob, normalized_time, normalized_cost
- epistemic uncertainty (via ensemble / MC-dropout head variance for E6 triage & E2 screening!)

Supports continual online learning from measured/exact outcomes with a replay buffer
(Figure 11: World Model learns continually while Valuator V stays EWC-anchored behind ReviewGate).
"""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from binding_layer.engines.base import SimulationEngine
from binding_layer.schema.contracts import DomainForecast
from binding_layer.schema.provenance import OriginClass
from binding_layer.schema.scene import EntityKind, RelationKind, TypedScene, qty

NODE_DIM = 22
EDGE_DIM = 10
OUT_DIM = 8  # [phys_risk, formal_risk, social_risk, path_haz, end_haz, success_prob, norm_time, norm_cost]

_ENTITY_KIND_ORDER = list(EntityKind)
_REL_KIND_ORDER = list(RelationKind)


def _safe_float(mapping: dict, key: str, default: float = 0.0) -> float:
    if key not in mapping:
        return default
    return float(mapping[key].value)


def _log_norm(val: float, scale: float) -> float:
    return math.copysign(math.log1p(abs(val) / max(1e-6, scale)), val)


def scene_to_graph_tensors(scene: TypedScene) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode ANY TypedScene into one domain-general (nodes, edge_index, edge_attr) tuple."""
    eid_to_idx = {e.entity_id: i for i, e in enumerate(scene.entities)}
    n_nodes = len(scene.entities)
    g = scene.global_parameters

    g_friction = _safe_float(g, "friction_coeff", 0.45)
    g_slope = _safe_float(g, "slope_angle", 0.0) / 45.0
    g_deadline = _log_norm(_safe_float(g, "deadline", 24.0), 24.0)
    g_budget = _log_norm(_safe_float(g, "budget", 10000.0), 5000.0)
    g_buffer = _log_norm(_safe_float(g, "safety_buffer", 1.5), 2.0)
    g_ramp_len = _log_norm(_safe_float(g, "ramp_length", 0.0), 20.0)
    g_brake = _log_norm(_safe_float(g, "brake_zone", 4.0), 5.0)
    g_heat = _log_norm(_safe_float(g, "heat_flux", 0.0), 15.0)

    has_constraints = 1.0 if scene.constraints else 0.0
    max_cst_flag = 1.0 if any(c.severity == "HARD_SAFETY" for c in scene.constraints) else 0.0

    node_feats = np.zeros((n_nodes, NODE_DIM), dtype=np.float32)
    for i, e in enumerate(scene.entities):
        kind_idx = _ENTITY_KIND_ORDER.index(e.kind) if e.kind in _ENTITY_KIND_ORDER else 0
        kind_norm = kind_idx / max(1, len(_ENTITY_KIND_ORDER) - 1)
        p, s = e.properties, e.state

        mass_or_load = _log_norm(_safe_float(p, "mass", _safe_float(p, "applied_mass", 0.0)), 200.0)
        limit_val = _log_norm(_safe_float(p, "load_limit", _safe_float(p, "pressure_limit", 0.0)), 100.0)
        has_limit = 1.0 if ("load_limit" in p or "pressure_limit" in p or "max_shift_hours" in p or "fatigue_limit" in p) else 0.0
        length_or_span = _log_norm(_safe_float(p, "length", _safe_float(p, "span", 0.0)), 10.0)
        accel_or_comp = _log_norm(_safe_float(p, "lift_accel", _safe_float(p, "compression_factor", 0.0)), 2.0)
        dur = _log_norm(_safe_float(p, "duration", 0.0), 6.0)
        cost = _log_norm(_safe_float(p, "cost", 0.0), 500.0)
        shift_lim = _log_norm(_safe_float(p, "max_shift_hours", 0.0), 10.0)
        hazard = _safe_float(p, "hazard_level", _safe_float(p, "fragility", 0.0))
        angle = _safe_float(s, "angle", _safe_float(p, "angle", 0.0)) / 90.0
        speed = _log_norm(_safe_float(s, "vx", _safe_float(p, "target_speed", 0.0)), 5.0)
        temp_or_press = _log_norm(_safe_float(s, "temperature", 0.0) - 295.0, 60.0) + 0.5 * _log_norm(_safe_float(s, "pressure", 0.0), 300.0)
        heat_cool = _log_norm(_safe_float(p, "heat_flux", 0.0), 15.0) - _safe_float(p, "cooling_coeff", 0.0) * 5.0
        xy = 0.5 * (_log_norm(_safe_float(s, "x", 0.0), 5.0) + _log_norm(_safe_float(s, "y", 0.0), 5.0))

        # Encode unified cross-domain graph node features without per-domain schema switch!
        node_feats[i] = [
            kind_norm,
            mass_or_load,
            limit_val,
            has_limit,
            length_or_span,
            accel_or_comp,
            dur,
            cost,
            shift_lim,
            hazard,
            angle,
            speed,
            temp_or_press,
            heat_cool,
            xy,
            g_friction,
            g_slope,
            g_deadline,
            g_budget,
            g_buffer,
            0.5 * (g_ramp_len + g_brake) + 0.25 * g_heat,
            0.5 * (has_constraints + max_cst_flag),
        ]

    # Build directed + reverse message-passing edges + self-loops if sparse
    src_list: List[int] = []
    dst_list: List[int] = []
    edge_feats: List[List[float]] = []

    for rel in scene.relations:
        if rel.source_id not in eid_to_idx or rel.target_id not in eid_to_idx:
            continue
        u, v = eid_to_idx[rel.source_id], eid_to_idx[rel.target_id]
        r_idx = _REL_KIND_ORDER.index(rel.kind) if rel.kind in _REL_KIND_ORDER else 0
        r_norm = r_idx / max(1, len(_REL_KIND_ORDER) - 1)
        rp = rel.parameters
        feat = [
            r_norm,
            _safe_float(rp, "friction_coeff", g_friction),
            _log_norm(_safe_float(rp, "stiffness", 0.0), 50.0),
            _log_norm(_safe_float(rp, "rest_length", 0.0), 2.0),
            _log_norm(_safe_float(rp, "lag_time", 0.0), 4.0),
            _log_norm(_safe_float(rp, "distance", 0.0), 10.0),
            _log_norm(_safe_float(rp, "demand", 0.0), 100.0),
            _safe_float(rp, "heat_transfer_coeff", 0.0),
            1.0,  # forward direction
            float(len(rp)) / 5.0,
        ]
        src_list.append(u)
        dst_list.append(v)
        edge_feats.append(feat)
        # Bidirectional message passing so forces / dependencies propagate both ways
        rev = list(feat)
        rev[8] = -1.0
        src_list.append(v)
        dst_list.append(u)
        edge_feats.append(rev)

    # Ensure every node has a self-loop so isolated nodes still update
    for i in range(n_nodes):
        src_list.append(i)
        dst_list.append(i)
        edge_feats.append([0.0] * 8 + [0.0, 0.0])

    x = torch.tensor(node_feats, dtype=torch.float32)
    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_attr = torch.tensor(edge_feats, dtype=torch.float32)
    return x, edge_index, edge_attr


def forecast_to_target_tensor(f: DomainForecast) -> torch.Tensor:
    """Pack an exact/measured DomainForecast into the GNS training target vector."""
    t_val = float(f.completion_time.value)
    if f.completion_time.unit == "hour":
        norm_t = math.log1p(max(0.0, t_val)) / 4.0
    else:
        norm_t = math.log1p(max(0.0, t_val)) / 5.0
    norm_c = math.log1p(max(0.0, float(f.resource_cost.value))) / 10.0
    return torch.tensor(
        [
            f.physical_risk,
            f.formal_risk,
            f.social_risk,
            f.path_peak_hazard,
            f.endpoint_hazard,
            f.success_prob,
            min(1.0, norm_t),
            min(1.0, norm_c),
        ],
        dtype=torch.float32,
    )


class MessagePassingLayer(nn.Module):
    """Lightweight Graph Network block (edge MLP + scatter-add + node residual MLP)."""

    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        m_in = torch.cat([h[src], h[dst], edge_attr], dim=-1)
        messages = self.edge_mlp(m_in)
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, messages)
        return h + self.node_mlp(torch.cat([h, agg], dim=-1))


class GNSModule(nn.Module):
    """Encode-Process-Decode Graph Network predicting multi-domain forecasts and uncertainty."""

    def __init__(self, node_dim: int = NODE_DIM, edge_dim: int = EDGE_DIM, hidden_dim: int = 64, num_layers: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(node_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.layers = nn.ModuleList([MessagePassingLayer(hidden_dim, edge_dim, dropout=dropout) for _ in range(num_layers)])
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, OUT_DIM),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        pooled = torch.cat([h.mean(dim=0), h.max(dim=0).values], dim=-1)
        return torch.sigmoid(self.decoder(pooled))


class GNSImaginationCore(SimulationEngine):
    """Fast learned world-model core supporting batched screening, MC-dropout uncertainty, and continual learning."""

    engine_name = "gns_imagination_core_v1"

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 3,
        lr: float = 1e-3,
        replay_capacity: int = 2048,
        mc_samples: int = 5,
        seed: int = 42,
        encoder_mode: str = "legacy",
    ) -> None:
        torch.manual_seed(seed)
        self._rng = np.random.default_rng(seed)
        self.encoder_mode = encoder_mode
        if encoder_mode == "universal":
            self.node_dim, self.edge_dim = 32, 16
        else:
            self.node_dim, self.edge_dim = NODE_DIM, EDGE_DIM
        self.model = GNSModule(node_dim=self.node_dim, edge_dim=self.edge_dim, hidden_dim=hidden_dim, num_layers=num_layers, dropout=0.12)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        self.replay: Deque[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = deque(maxlen=replay_capacity)
        self.mc_samples = mc_samples
        self.training_steps = 0
        self.online_updates = 0
        self.last_loss: Optional[float] = None
        self.learned_facts: Dict[str, Tuple[float, OriginClass, str]] = {}

    def _encode(self, scene: TypedScene) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.encoder_mode == "universal":
            from binding_layer.plugins.feature_encoder import universal_scene_to_graph_tensors

            return universal_scene_to_graph_tensors(scene, node_dim=self.node_dim, edge_dim=self.edge_dim)
        return scene_to_graph_tensors(scene)

    def fit_dataset(self, pairs: List[Tuple[TypedScene, DomainForecast]], epochs: int = 30) -> List[float]:
        """Train the unified GNS core across multi-domain `(TypedScene, DomainForecast)` pairs."""
        encoded = [(*self._encode(sc), forecast_to_target_tensor(fc)) for sc, fc in pairs]
        for item in encoded:
            self.replay.append(item)

        losses: List[float] = []
        self.model.train()
        for _ in range(epochs):
            perm = self._rng.permutation(len(encoded))
            ep_loss = 0.0
            for idx in perm:
                x, ei, ea, y = encoded[int(idx)]
                self.optimizer.zero_grad()
                pred = self.model(x, ei, ea)
                loss = F.smooth_l1_loss(pred, y, beta=0.05)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
                self.optimizer.step()
                ep_loss += float(loss.item())
                self.training_steps += 1
            mean_l = ep_loss / max(1, len(encoded))
            losses.append(mean_l)
            self.last_loss = mean_l
        self.model.eval()
        return losses

    def online_update(self, scene: TypedScene, target: DomainForecast, replay_batch: int = 8, steps: int = 3) -> float:
        """Continual learning update from a new measured/exact observation with replay (no resets!)."""
        item = (*self._encode(scene), forecast_to_target_tensor(target))
        self.replay.append(item)

        self.model.train()
        total_loss = 0.0
        for _ in range(steps):
            self.optimizer.zero_grad()
            # Always include the fresh observation + sampled replay items
            batch = [item]
            if len(self.replay) > 1:
                k = min(replay_batch, len(self.replay))
                idxs = self._rng.choice(len(self.replay), size=k, replace=False)
                for idx in idxs:
                    batch.append(self.replay[int(idx)])
            loss_sum = torch.tensor(0.0)
            for x, ei, ea, y in batch:
                pred = self.model(x, ei, ea)
                loss_sum = loss_sum + F.smooth_l1_loss(pred, y, beta=0.05)
            loss = loss_sum / len(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 2.0)
            self.optimizer.step()
            total_loss += float(loss.item())
            self.training_steps += 1
        self.online_updates += 1
        self.model.eval()
        self.last_loss = total_loss / max(1, steps)
        return self.last_loss

    def simulate(self, scene: TypedScene) -> DomainForecast:
        t0 = time.perf_counter()
        x, ei, ea = self._encode(scene)

        # MC-dropout uncertainty estimate (cheap forward passes)
        self.model.train()
        preds = []
        with torch.no_grad():
            for _ in range(self.mc_samples):
                preds.append(self.model(x, ei, ea).numpy())
        self.model.eval()

        arr = np.stack(preds, axis=0)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)

        phys_r, form_r, soc_r, path_h, end_h, succ_p, norm_t, norm_c = [float(v) for v in mean]
        epistemic_unc = float(np.clip(std[:6].mean() * 4.5 + (0.28 if self.training_steps == 0 else 0.04), 0.02, 0.99))

        time_unit = "hour" if scene.domain_family in ("workflow", "coupled") else "second"
        est_time = math.expm1(norm_t * (4.0 if time_unit == "hour" else 5.0))
        est_cost = math.expm1(norm_c * 10.0)
        primary_risk = max(phys_r, form_r, soc_r, path_h)
        compute_ms = (time.perf_counter() - t0) * 1000.0

        return DomainForecast(
            engine_name=self.engine_name,
            engine_origin=OriginClass.FAST_CORE,
            scene_hash=scene.content_hash(),
            success_prob=max(0.0, min(1.0, succ_p)),
            feasible=primary_risk < 0.72 and succ_p > 0.35,
            physical_risk=max(0.0, min(1.0, phys_r)),
            formal_risk=max(0.0, min(1.0, form_r)),
            social_risk=max(0.0, min(1.0, soc_r)),
            path_peak_hazard=max(0.0, min(1.0, path_h)),
            endpoint_hazard=max(0.0, min(1.0, end_h)),
            completion_time=qty(est_time, time_unit, OriginClass.FAST_CORE, self.engine_name, uncertainty=epistemic_unc),
            resource_cost=qty(est_cost, "usd", OriginClass.FAST_CORE, self.engine_name, uncertainty=epistemic_unc),
            primary_metric=qty(primary_risk, "risk_index", OriginClass.FAST_CORE, self.engine_name, uncertainty=epistemic_unc),
            uncertainty=epistemic_unc,
            violations=[],
            solver_warnings=["untrained_fast_core"] if self.training_steps == 0 else [],
            compute_ms=compute_ms,
        )

    def predict_feature_vector(self, scene: TypedScene) -> Tuple[np.ndarray, float]:
        """Fast raw vector helper for E2/E6 screening."""
        f = self.simulate(scene)
        return (
            np.array(
                [
                    f.physical_risk,
                    f.formal_risk,
                    f.social_risk,
                    f.path_peak_hazard,
                    f.endpoint_hazard,
                    f.success_prob,
                ],
                dtype=np.float32,
            ),
            f.uncertainty,
        )

"""Schema-agnostic feature hashing encoder for arbitrary TypedScenes (Weinberger et al. 2009).

Unlike v0.1's fixed 22-key mapping (`friction_coeff`, `max_shift_hours`, ...), this encoder
projects ANY unseen domain's entity kinds, property names, units, relation kinds, and constraint
metrics into fixed-dimension node/edge tensors via signed SHA-256 hashing — enabling a single
GNS imagination core to ingest physics, chemistry, pharmacology, or dynamically fuzzed domains
without changing a single line of core code!
"""

from __future__ import annotations

import hashlib
import math
from typing import List, Tuple

import numpy as np
import torch


def _signed_hash_bucket(token: str, n_dims: int) -> Tuple[int, float]:
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    idx = int.from_bytes(digest[:4], "little") % n_dims
    sign = 1.0 if (digest[4] & 1) == 0 else -1.0
    return idx, sign


def _log_scale(val: float) -> float:
    return math.copysign(math.log1p(abs(float(val))), float(val)) / 6.0


def universal_scene_to_graph_tensors(
    scene,
    node_dim: int = 32,
    edge_dim: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hash-encode ANY TypedScene from ANY DomainPlugin into fixed-shape GNS tensors."""
    eid_to_idx = {e.entity_id: i for i, e in enumerate(scene.entities)}
    n_nodes = len(scene.entities)

    # Encode global parameters into a shared vector added to every node
    g_vec = np.zeros(node_dim, dtype=np.float32)
    for k, q in scene.global_parameters.items():
        idx, sgn = _signed_hash_bucket(f"g:{k.lower()}", node_dim)
        g_vec[idx] += sgn * _log_scale(q.value)
        uidx, usgn = _signed_hash_bucket(f"gu:{q.unit}", node_dim)
        g_vec[uidx] += usgn * 0.15

    # Flag presence of hard safety constraints
    dom_idx, dom_sgn = _signed_hash_bucket(f"dom:{scene.domain_family}", node_dim)
    g_vec[dom_idx] += dom_sgn * 0.5
    for cst in scene.constraints:
        cidx, csgn = _signed_hash_bucket(f"cst:{cst.metric.lower()}:{cst.severity}", node_dim)
        g_vec[cidx] += csgn * (0.4 if cst.severity == "HARD_SAFETY" else 0.2)

    node_feats = np.tile(g_vec, (n_nodes, 1))
    for i, e in enumerate(scene.entities):
        kidx, ksgn = _signed_hash_bucket(f"ek:{e.kind.value}", node_dim)
        node_feats[i, kidx] += ksgn * 0.6
        ridx, rsgn = _signed_hash_bucket(f"er:{e.role.lower()}", node_dim)
        node_feats[i, ridx] += rsgn * 0.4
        for pname, q in e.properties.items():
            pidx, psgn = _signed_hash_bucket(f"p:{pname.lower()}", node_dim)
            node_feats[i, pidx] += psgn * _log_scale(q.value)
        for sname, q in e.state.items():
            sidx, ssgn = _signed_hash_bucket(f"s:{sname.lower()}", node_dim)
            node_feats[i, sidx] += ssgn * _log_scale(q.value)

    # Clip softly for numerical stability across wildly varying physical/chemical/PK-PD scales
    node_feats = np.tanh(node_feats).astype(np.float32)

    src_list: List[int] = []
    dst_list: List[int] = []
    edge_feats: List[np.ndarray] = []

    for rel in scene.relations:
        if rel.source_id not in eid_to_idx or rel.target_id not in eid_to_idx:
            continue
        u, v = eid_to_idx[rel.source_id], eid_to_idx[rel.target_id]
        ef = np.zeros(edge_dim, dtype=np.float32)
        ridx, rsgn = _signed_hash_bucket(f"rk:{rel.kind.value}", edge_dim)
        ef[ridx] += rsgn * 0.7
        for pname, q in rel.parameters.items():
            pidx, psgn = _signed_hash_bucket(f"rp:{pname.lower()}", edge_dim)
            ef[pidx] += psgn * _log_scale(q.value)
        ef_fwd = np.tanh(ef)
        ef_fwd[-1] = 1.0
        ef_rev = np.tanh(ef)
        ef_rev[-1] = -1.0
        src_list.extend([u, v])
        dst_list.extend([v, u])
        edge_feats.extend([ef_fwd, ef_rev])

    for i in range(n_nodes):
        sl = np.zeros(edge_dim, dtype=np.float32)
        sl[0] = 0.25
        src_list.append(i)
        dst_list.append(i)
        edge_feats.append(sl)

    x = torch.tensor(node_feats, dtype=torch.float32)
    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_attr = torch.tensor(np.stack(edge_feats, axis=0), dtype=torch.float32)
    return x, edge_index, edge_attr

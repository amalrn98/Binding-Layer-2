"""Provenance tracking and independent-origin DAG utilities (Section 6.5, Figure 8).

Tracks where every value came from so that three agreeing sources that trace back
to the same bad dataset are counted as ONE effective source rather than three.
"""

from __future__ import annotations

import hashlib
import time
import uuid
from enum import Enum
from typing import Dict, Iterable, List, Set

from pydantic import BaseModel, ConfigDict, Field


class OriginClass(str, Enum):
    """High-level origin category for a quantity, parameter, or learned fact."""

    HUMAN_SPEC = "human_spec"
    MEASURED_DATA = "measured_data"
    MATERIAL_TABLE = "material_table"
    POLICY_TABLE = "policy_table"
    EXACT_SIMULATOR = "exact_simulator"
    FAST_CORE = "fast_core"
    LEARNED_WM = "learned_wm"
    REASONER_PRIOR = "reasoner_prior"
    SYNTHESIZER_DEFAULT = "synthesizer_default"
    DERIVED = "derived"


class ProvenanceRef(BaseModel):
    """Immutable provenance tag attached to every typed value crossing the boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provenance_id: str = Field(default_factory=lambda: f"prov_{uuid.uuid4().hex[:12]}")
    origin_class: OriginClass
    source_id: str = Field(..., min_length=1, max_length=128)
    root_origin_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Earliest upstream dataset/measurement/table ID for independence checks.",
    )
    parent_ids: Tuple_str = Field(
        default=(),
        description="Upstream provenance IDs from which this value was derived or copied.",
    )
    timestamp: float = Field(default_factory=lambda: time.time())
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    verified: bool = Field(default=False)

    def digest(self) -> str:
        payload = f"{self.origin_class.value}|{self.source_id}|{self.root_origin_id}|{','.join(sorted(self.parent_ids))}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


Tuple_str = tuple[str, ...]
ProvenanceRef.model_rebuild()


def make_provenance(
    origin_class: OriginClass,
    source_id: str,
    root_origin_id: str | None = None,
    parent_ids: Iterable[str] = (),
    confidence: float = 1.0,
    verified: bool = False,
) -> ProvenanceRef:
    """Convenience builder ensuring root_origin_id defaults cleanly to source_id."""
    return ProvenanceRef(
        origin_class=origin_class,
        source_id=source_id,
        root_origin_id=root_origin_id or source_id,
        parent_ids=tuple(parent_ids),
        confidence=confidence,
        verified=verified,
    )


class ProvenanceGraph:
    """Tracks provenance lineage across sources to compute truly independent origin counts."""

    def __init__(self) -> None:
        self._nodes: Dict[str, ProvenanceRef] = {}

    def register(self, ref: ProvenanceRef) -> None:
        self._nodes[ref.provenance_id] = ref

    def register_many(self, refs: Iterable[ProvenanceRef]) -> None:
        for ref in refs:
            self.register(ref)

    def get(self, provenance_id: str) -> ProvenanceRef | None:
        return self._nodes.get(provenance_id)

    def trace_root_origins(self, ref: ProvenanceRef) -> Set[str]:
        """Return the set of root origin IDs reachable upstream from `ref`."""
        visited: Set[str] = set()
        roots: Set[str] = set()
        stack: List[ProvenanceRef] = [ref]
        while stack:
            curr = stack.pop()
            if curr.provenance_id in visited:
                continue
            visited.add(curr.provenance_id)
            parent_found = False
            for pid in curr.parent_ids:
                parent = self._nodes.get(pid)
                if parent is not None:
                    parent_found = True
                    stack.append(parent)
            if not parent_found:
                roots.add(curr.root_origin_id)
        return roots

    def independent_root_groups(self, refs: Iterable[ProvenanceRef]) -> List[Set[str]]:
        """Group provenance references into disjoint root-origin connected components.

        If three sources all trace back to `bad_dataset_v1`, returns ONE group.
        If Reasoner prior, World Model, and Material Table each trace to distinct origins,
        returns THREE groups.
        """
        ref_list = list(refs)
        if not ref_list:
            return []
        root_sets = [self.trace_root_origins(r) for r in ref_list]
        groups: List[Set[str]] = []
        for rset in root_sets:
            merged_indices = [i for i, g in enumerate(groups) if g & rset]
            if not merged_indices:
                groups.append(set(rset))
            else:
                primary = groups[merged_indices[0]]
                primary.update(rset)
                for idx in reversed(merged_indices[1:]):
                    primary.update(groups.pop(idx))
        return groups

    def count_independent_sources(self, refs: Iterable[ProvenanceRef]) -> int:
        return len(self.independent_root_groups(refs))

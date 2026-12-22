"""Typed StructureOracle contract for AlphaFold 3 / Boltz-1 / DiffDock GPU backends.

Does NOT pretend to run AlphaFold 3 on CPU! Instead defines the exact typed boundary
contract (Section 8 Principle 1 & 6) so that:
  - GPU/Colab runners (AlphaFold 3, Boltz-1, DiffDock, RoseTTAFold) drop in seamlessly
  - `ExternalJSONStructureOracle` ingests real AF3 `summary_confidences.json` outputs
  - `HeuristicBindingSurrogate` provides a clearly tagged CPU test fallback (`origin=FAST_CORE`)
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from binding_layer.schema.provenance import OriginClass, ProvenanceRef, make_provenance


class StructureBindingRequest(BaseModel):
    """Typed protein-ligand / complex folding query crossing the Binding Layer."""

    model_config = ConfigDict(extra="forbid")

    target_id: str = Field(..., min_length=1, max_length=64)
    ligand_smiles: str = Field(..., min_length=1, max_length=256)
    target_sequence_len: int = Field(..., ge=1, le=20000)
    pocket_volume_a3: Optional[float] = Field(default=None, ge=0.0)


class StructureBindingForecast(BaseModel):
    """Typed structural-biology confidence output (matches AF3 / Boltz-1 summary metrics)."""

    model_config = ConfigDict(extra="forbid")

    oracle_name: str
    target_id: str
    plddt_mean: float = Field(..., ge=0.0, le=100.0)
    ptm: float = Field(..., ge=0.0, le=1.0)
    iptm: float = Field(..., ge=0.0, le=1.0)
    has_steric_clash: bool = False
    estimated_kd_uM: float = Field(..., gt=0.0)
    selectivity_ratio: float = Field(default=1.0, gt=0.0)
    provenance: ProvenanceRef


class StructureOracle(ABC):
    """Pluggable biomolecular structure/binding oracle (AF3 / Boltz-1 / DiffDock / surrogate)."""

    oracle_name: str

    @abstractmethod
    def predict_binding(self, req: StructureBindingRequest) -> StructureBindingForecast:
        """Return typed binding & structural confidence metrics with provenance."""


class ExternalAF3JSONOracle(StructureOracle):
    """Reads real AlphaFold 3 / Boltz-1 `summary_confidences.json` artifacts produced on GPU/Colab."""

    oracle_name = "alphafold3_json_adapter"

    def __init__(self, summary_json_path: str | Path, estimated_kd_uM: float = 0.5) -> None:
        self.summary_json_path = Path(summary_json_path)
        self.estimated_kd_uM = float(estimated_kd_uM)

    def predict_binding(self, req: StructureBindingRequest) -> StructureBindingForecast:
        raw = json.loads(self.summary_json_path.read_text(encoding="utf-8"))
        ptm = float(raw.get("ptm", 0.0))
        iptm = float(raw.get("iptm", 0.0))
        has_clash = bool(float(raw.get("has_clash", 0.0)) > 0.0)
        plddt = float(raw.get("plddt_mean", ptm * 100.0))
        return StructureBindingForecast(
            oracle_name=self.oracle_name,
            target_id=req.target_id,
            plddt_mean=max(0.0, min(100.0, plddt)),
            ptm=max(0.0, min(1.0, ptm)),
            iptm=max(0.0, min(1.0, iptm)),
            has_steric_clash=has_clash,
            estimated_kd_uM=self.estimated_kd_uM,
            provenance=make_provenance(
                OriginClass.EXACT_SIMULATOR,
                f"af3:{self.summary_json_path.name}",
                root_origin_id=f"af3_run:{req.target_id}",
            ),
        )


class HeuristicBindingSurrogate(StructureOracle):
    """Lightweight CPU-only RDKit/descriptor heuristic surrogate (NOT AlphaFold 3!).

    Explicitly tagged `OriginClass.FAST_CORE` so the IndependentFactVerifier and Monitor
    never confuse it with a GPU-folded AlphaFold 3 structure or wet-lab assay!
    """

    oracle_name = "heuristic_binding_surrogate_cpu"

    def predict_binding(self, req: StructureBindingRequest) -> StructureBindingForecast:
        # Simple deterministic proxy from ligand size/polarity (for offline pipeline wiring tests)
        n_chars = len(req.ligand_smiles)
        n_het = sum(1 for c in req.ligand_smiles if c in "NOSPFClBr")
        size_penalty = abs(n_chars - 24) / 40.0
        iptm = max(0.15, min(0.88, 0.78 - 0.35 * size_penalty + 0.02 * min(6, n_het)))
        ptm = max(0.40, min(0.95, 0.85 - 0.15 * size_penalty))
        clash = n_chars > 75
        kd = max(0.02, 5.0 * (1.0 - iptm) ** 2 + (8.0 if clash else 0.0))
        return StructureBindingForecast(
            oracle_name=self.oracle_name,
            target_id=req.target_id,
            plddt_mean=round(ptm * 92.0, 2),
            ptm=round(ptm, 4),
            iptm=round(iptm, 4),
            has_steric_clash=clash,
            estimated_kd_uM=round(kd, 4),
            selectivity_ratio=round(max(0.5, 4.0 * iptm), 3),
            provenance=make_provenance(
                OriginClass.FAST_CORE,
                self.oracle_name,
                root_origin_id="rdkit_proxy_cpu",
                confidence=0.45,
            ),
        )

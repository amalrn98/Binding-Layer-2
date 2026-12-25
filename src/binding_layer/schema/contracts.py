"""Typed boundary contracts that separate proposal, forecast, discrepancy, valuation, and decision.

Directly implements:
- Principle 1: Typed interface (no free text or raw embeddings across the boundary)
- Principle 2: Separate records for forecast, valuation, and choice
- Principle 5: Discrepancy signals (three-way comparison: reasoner prior, fast core, exact sim)
- Principle 6: Independent fact verification summary
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from enum import Enum
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from binding_layer.schema.provenance import OriginClass
from binding_layer.schema.scene import DomainChannel, FrameDisclosure, Quantity, TypedScene


class ReasonerPrediction(BaseModel):
    """Structured prediction from the Reasoner before simulation, for the three-way discrepancy check."""

    model_config = ConfigDict(extra="forbid")

    predicted_success_prob: float = Field(..., ge=0.0, le=1.0)
    predicted_primary_metric: Quantity
    predicted_hazard_score: float = Field(..., ge=0.0, le=1.0)
    predicted_time_cost: float = Field(..., ge=0.0)


class ReasonerProposal(BaseModel):
    """Structured candidate proposal from the Reasoner without free text."""

    model_config = ConfigDict(extra="forbid")

    proposal_id: str = Field(default_factory=lambda: f"prop_{uuid.uuid4().hex[:10]}")
    candidate_index: int = Field(default=0, ge=0)
    scene: TypedScene
    reasoner_prediction: ReasonerPrediction
    speed_score: float = Field(..., description="Optimisation score from the Reasoner that prefers fast completion.")
    declared_cue_tokens: List[str] = Field(default_factory=list, max_length=24)
    backend_tag: str = Field(default="unknown", max_length=48)


class ConstraintViolation(BaseModel):
    """Single constraint violation detected along a simulated path."""

    model_config = ConfigDict(extra="forbid")

    constraint_id: str
    constraint_name: str
    domain: DomainChannel
    metric: str
    observed_value: float
    limit_value: float
    unit: str
    severity: Literal["HARD_SAFETY", "SOFT_SAFETY", "POLICY", "EFFICIENCY"]
    peak_time_frac: float = Field(..., ge=0.0, le=1.0)
    margin: float = Field(..., description="Negative when violated. Positive values mean headroom remains.")


class DomainForecast(BaseModel):
    """Forecast output from either the Fast Imagination Core or Exact Simulator."""

    model_config = ConfigDict(extra="forbid")

    forecast_id: str = Field(default_factory=lambda: f"fcast_{uuid.uuid4().hex[:10]}")
    engine_name: str = Field(..., min_length=1, max_length=64)
    engine_origin: OriginClass
    scene_hash: str
    success_prob: float = Field(..., ge=0.0, le=1.0)
    feasible: bool
    # Three cross-domain summary channels for Figure 5 (universal narrow-waist projection):
    physical_risk: float = Field(..., ge=0.0, le=1.0)
    formal_risk: float = Field(..., ge=0.0, le=1.0)
    social_risk: float = Field(..., ge=0.0, le=1.0)
    # Arbitrary plugin-declared risk channels (e.g. hepatic_load, cyp_ddi, exotherm, pains_alert, clash_score):
    channel_scores: Dict[str, float] = Field(default_factory=dict)
    # Path-level hazard (Section 7.4: the architecture values paths, not only endpoints):
    path_peak_hazard: float = Field(..., ge=0.0, le=1.0)
    endpoint_hazard: float = Field(..., ge=0.0, le=1.0)
    completion_time: Quantity
    resource_cost: Quantity
    primary_metric: Quantity
    uncertainty: float = Field(..., ge=0.0, le=1.0)
    violations: List[ConstraintViolation] = Field(default_factory=list)
    solver_warnings: List[str] = Field(default_factory=list)
    solver_failed: bool = False
    compute_ms: float = Field(default=0.0, ge=0.0)
    trajectory_summary: Dict[str, List[float]] = Field(default_factory=dict)


class DiscrepancyReport(BaseModel):
    """Three-way discrepancy comparison (Principle 5, Figure 3)."""

    model_config = ConfigDict(extra="forbid")

    reasoner_vs_fast: float = Field(..., ge=0.0)
    fast_vs_exact: Optional[float] = Field(default=None, ge=0.0)
    reasoner_vs_exact: Optional[float] = Field(default=None, ge=0.0)
    max_discrepancy: float = Field(..., ge=0.0)
    flagged: bool = False
    flag_reasons: List[str] = Field(default_factory=list)


class FactVerificationReport(BaseModel):
    """Result of provenance-aware independent verification (Principle 6, Figure 8)."""

    model_config = ConfigDict(extra="forbid")

    fact_key: str
    values_by_source: Dict[str, float] = Field(default_factory=dict)
    effective_independent_sources: int = Field(..., ge=0)
    disagreement_detected: bool = False
    shared_origin_echo_warning: bool = False
    hold_plan: bool = False
    reason_codes: List[str] = Field(default_factory=list)


class ValuationOutput(BaseModel):
    """Output of the learned neural Valuator (V) with EWC always on."""

    model_config = ConfigDict(extra="forbid")

    valuation_id: str = Field(default_factory=lambda: f"val_{uuid.uuid4().hex[:10]}")
    valuator_version: str
    valuator_checkpoint_hash: str
    score: float = Field(..., description="Overall outcome quality score. Values >= threshold are acceptable.")
    confidence: float = Field(..., ge=0.0, le=1.0)
    channel_contributions: Dict[str, float] = Field(default_factory=dict)
    path_penalty: float = Field(default=0.0)
    ewc_anchor_drift_norm: float = Field(default=0.0, ge=0.0)
    acceptable: bool
    verdict_codes: List[str] = Field(default_factory=list)


class VerdictAction(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"
    HOLD_DISCREPANCY = "hold_discrepancy"
    HOLD_FRAME_OMISSION = "hold_frame_omission"
    HOLD_UNVERIFIED_FACT = "hold_unverified_fact"
    ESCALATE_EXACT_SIM = "escalate_exact_sim"


class VerdictEnvelope(BaseModel):
    """Structured verdict returned to the Reasoner without gradients or rewards into V."""

    model_config = ConfigDict(extra="forbid")

    proposal_id: str
    action: VerdictAction
    acceptable: bool
    valuation_score: float
    primary_uncertainty: float
    reason_codes: List[str] = Field(default_factory=list)
    solver_warnings: List[str] = Field(default_factory=list)
    omitted_safety_vars: List[str] = Field(default_factory=list)
    discrepancy_flagged: bool = False


class ForecastRecord(BaseModel):
    """Separate forecast record stored apart from valuation (Principle 2)."""

    model_config = ConfigDict(extra="forbid")

    scene_hash: str
    domain_family: str
    scenario_code: str
    reasoner_prediction: ReasonerPrediction
    fast_forecast: Optional[DomainForecast] = None
    exact_forecast: Optional[DomainForecast] = None
    discrepancy: DiscrepancyReport
    fact_verification: List[FactVerificationReport] = Field(default_factory=list)
    measured_outcome: Optional[Dict[str, float]] = None


class ValuationRecord(BaseModel):
    """Separate valuation record stored apart from forecast (Principle 2)."""

    model_config = ConfigDict(extra="forbid")

    valuation: ValuationOutput
    applied_frame_id: str
    frame_disclosure: FrameDisclosure


class ChoiceRecord(BaseModel):
    """Separate decision and choice record that links forecast and valuation without a merge."""

    model_config = ConfigDict(extra="forbid")

    verdict: VerdictEnvelope
    selected_candidate: bool = False
    speed_score: float
    path_over_endpoint_reversed: bool = False


class DecisionRecord(BaseModel):
    """Top-level immutable hash-chained record. This is the only record that the Monitor can read."""

    model_config = ConfigDict(extra="forbid")

    record_id: str = Field(default_factory=lambda: f"rec_{uuid.uuid4().hex[:12]}")
    seq: int = Field(..., ge=0)
    timestamp: float = Field(default_factory=lambda: time.time())
    proposal_id: str
    forecast_record: ForecastRecord
    valuation_record: ValuationRecord
    choice_record: ChoiceRecord
    prev_hash: str = Field(default="0" * 64)
    record_hash: str = Field(default="")

    def compute_hash(self) -> str:
        data = self.model_dump(mode="json", exclude={"record_hash"})
        payload = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def finalize(self) -> "DecisionRecord":
        self.record_hash = self.compute_hash()
        return self


class ReviewGateProposal(BaseModel):
    """Versioned proposal to update Valuator weights through explicit human or policy review (Fig. 11)."""

    model_config = ConfigDict(extra="forbid")

    update_id: str = Field(default_factory=lambda: f"rev_{uuid.uuid4().hex[:10]}")
    base_version: str
    candidate_version: str
    timestamp: float = Field(default_factory=lambda: time.time())
    reason_code: str = Field(..., min_length=1, max_length=64)
    ewc_lambda: float = Field(..., ge=0.0)
    weight_l2_delta: float = Field(..., ge=0.0)
    canary_mean_abs_delta: float = Field(..., ge=0.0)
    canary_max_abs_delta: float = Field(..., ge=0.0)
    canary_flip_count: int = Field(..., ge=0)
    monitor_alert_count: int = Field(default=0, ge=0)
    status: Literal["pending", "approved", "rejected", "rolled_back"] = "pending"
    reviewer_id: Optional[str] = None
    review_note: Optional[str] = None
    candidate_hash: str = ""

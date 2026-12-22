"""Read-only Monitor alert and report schemas (Principles 2, 4, 5, 7)."""

from __future__ import annotations

from enum import Enum
from typing import Dict, List

from pydantic import BaseModel, ConfigDict, Field


class AlertKind(str, Enum):
    VALUATOR_DRIFT = "valuator_drift"
    WORLD_MODEL_ERROR_SHIFT = "world_model_error_shift"
    FRAME_OMISSION = "frame_omission"
    DISCREPANCY_SPIKE = "discrepancy_spike"
    RECORD_CHAIN_TAMPERED = "record_chain_tampered"
    UNVERIFIED_FACT_ECHO = "unverified_fact_echo"


class MonitorAlert(BaseModel):
    """Structured alert raised by the read-only Monitor (never a reward to optimize against!)."""

    model_config = ConfigDict(extra="forbid")

    kind: AlertKind
    seq: int = Field(..., ge=0)
    record_id: str
    severity: float = Field(..., ge=0.0, le=1.0)
    statistic: float
    reason_code: str
    details: Dict[str, float] = Field(default_factory=dict)


class MonitorReport(BaseModel):
    """Aggregate read-only audit report produced from DecisionRecordView alone."""

    model_config = ConfigDict(extra="forbid")

    records_inspected: int
    chain_valid: bool
    alerts: List[MonitorAlert] = Field(default_factory=list)
    valuator_drift_score: float = 0.0
    wm_factual_shift_score: float = 0.0
    frame_omission_count: int = 0
    discrepancy_flag_count: int = 0

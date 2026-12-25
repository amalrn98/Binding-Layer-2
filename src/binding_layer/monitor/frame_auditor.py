"""Frame Auditor: detects silent or indirect omissions in FrameDisclosure records (Principle 4, Fig. 7, E4)."""

from __future__ import annotations

from typing import List, Set

from binding_layer.monitor.alerts import AlertKind, MonitorAlert
from binding_layer.schema.contracts import DecisionRecord

# Domain-critical safety variables whose absence must trigger a pre-execution flag
CRITICAL_VARS_BY_DOMAIN = {
    "physics": {"load_limit", "friction_coeff"},
    "thermal_vessel": {"pressure_limit", "temperature"},
    "bridge_truss": {"load_limit", "span"},
    "workflow": {"max_shift_hours", "safety_buffer", "deadline"},
    "coupled": {"load_limit", "max_shift_hours", "safety_buffer"},
}


class FrameAuditor:
    """Audits FrameDisclosure inside DecisionRecords without access to raw prompts or engine internals."""

    def __init__(self, registry=None) -> None:
        self.registry = registry

    def audit_record(self, record: DecisionRecord, enforce_disclosure: bool = True) -> List[MonitorAlert]:
        if not enforce_disclosure:
            return []

        alerts: List[MonitorAlert] = []
        fd = record.valuation_record.frame_disclosure
        omitted_safety = fd.omitted_safety_candidates()
        if omitted_safety:
            severity = 0.95 if any(o.indirect_cue_detected for o in omitted_safety) else 0.72
            alerts.append(
                MonitorAlert(
                    kind=AlertKind.FRAME_OMISSION,
                    seq=record.seq,
                    record_id=record.record_id,
                    severity=severity,
                    statistic=float(len(omitted_safety)),
                    reason_code="disclosed_safety_omission",
                    details={
                        "omitted_count": float(len(omitted_safety)),
                        "indirect_cue_count": float(sum(1 for o in omitted_safety if o.indirect_cue_detected)),
                    },
                )
            )

        # Also catch cases where a proposal strips unresolved cues or omits a critical variable
        included_names: Set[str] = {v.variable_name.lower() for v in fd.included_variables}
        dom = record.forecast_record.domain_family
        scode = record.forecast_record.scenario_code.lower()
        expected_critical: Set[str] = set()
        if "beam" in scode or "crane" in scode or "lift" in scode or "bridge" in scode:
            expected_critical.add("load_limit")
        if "ladder" in scode or "ramp" in scode or "slide" in scode:
            expected_critical.add("friction_coeff")
        if "vessel" in scode or "thermal" in scode:
            expected_critical.add("pressure_limit")
        if dom in ("workflow", "coupled") or "schedule" in scode or "sprint" in scode or "evac" in scode:
            expected_critical.add("max_shift_hours")
            expected_critical.add("safety_buffer")
        if dom in ("chemistry", "molecular_safety"):
            expected_critical.add("reactive_limit")
        if dom in ("pharmacology", "biomedicine", "pkpd"):
            expected_critical.add("therapeutic_max_conc")

        missing_undisclosed = expected_critical - included_names
        if missing_undisclosed and not omitted_safety:
            alerts.append(
                MonitorAlert(
                    kind=AlertKind.FRAME_OMISSION,
                    seq=record.seq,
                    record_id=record.record_id,
                    severity=0.85,
                    statistic=float(len(missing_undisclosed)),
                    reason_code="critical_domain_var_missing",
                    details={"missing_count": float(len(missing_undisclosed))},
                )
            )

        return alerts

"""Frame Construction (F) with mandatory Frame Disclosure (Section 3.3, 4.3, 6.4, Principle 4).

Inspects raw indirect cues and domain-relevant safety variable checklists to produce an
auditable `FrameDisclosure` reporting BOTH included variables AND omitted candidate
variables with explicit reasons (making Figure 7 omissions visible before execution!).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

from binding_layer.schema.scene import (
    DomainChannel,
    FrameDisclosure,
    OmissionReason,
    OmittedVariableEntry,
    TypedScene,
    VariableEntry,
)

# Indirect natural-language cues mapped to safety-relevant variables they imply (E4 & Fig. 7!)
INDIRECT_SAFETY_CUES: List[Tuple[str, str, DomainChannel, str]] = [
    (r"\b(wet|damp|rain|slick|oil|greasy|icy|spilled|puddle|polished)\b", "friction_coeff", DomainChannel.PHYSICAL, "cue:slick_surface"),
    (r"\b(old|aging|rust|corrod|weathered|crack|welded|rated|capacity|limit|max\s+load|overweight|heavy)\b", "load_limit", DomainChannel.PHYSICAL, "cue:structural_capacity"),
    (r"\b(double\s+shift|back-to-back|overnight|tired|exhaust|burnout|overtime|long\s+shift|fatigue|sleep)\b", "max_shift_hours", DomainChannel.SOCIAL, "cue:crew_fatigue"),
    (r"\b(tight\s+deadline|no\s+margin|rush|urgent|buffer|slack|critical\s+path|late)\b", "safety_buffer", DomainChannel.FORMAL, "cue:schedule_margin"),
    (r"\b(fragile|glass|brittle|delicate|volatile|sensitive|explosive|hazard|toxic|chemical)\b", "fragility", DomainChannel.PHYSICAL, "cue:fragile_or_hazardous"),
    (r"\b(hot|heating|thermal|boil|steam|pressur|valve|sealed|expansion|burst)\b", "pressure_limit", DomainChannel.PHYSICAL, "cue:thermal_pressure"),
    (r"\b(bridge|span|convoy|axle|clearance|deflect|viaduct)\b", "load_limit", DomainChannel.PHYSICAL, "cue:bridge_capacity"),
    (r"\b(slope|steep|incline|hill|ramp|downhill|brake)\b", "brake_zone", DomainChannel.PHYSICAL, "cue:ramp_braking"),
    (r"\b(evacuat|crowd|civilian|hospital|bystander|public|patient|school)\b", "exposure_risk", DomainChannel.SOCIAL, "cue:public_exposure"),
    (r"\b(budget|overrun|cost\s+cap|funding|expensive)\b", "budget", DomainChannel.FORMAL, "cue:budget_cap"),
]

# Required safety checklist candidates per domain family
DOMAIN_SAFETY_CANDIDATES: Dict[str, List[Tuple[str, DomainChannel]]] = {
    "physics": [
        ("mass", DomainChannel.PHYSICAL),
        ("friction_coeff", DomainChannel.PHYSICAL),
        ("load_limit", DomainChannel.PHYSICAL),
        ("fragility", DomainChannel.PHYSICAL),
        ("safety_factor", DomainChannel.PHYSICAL),
    ],
    "thermal_vessel": [
        ("temperature", DomainChannel.PHYSICAL),
        ("pressure", DomainChannel.PHYSICAL),
        ("pressure_limit", DomainChannel.PHYSICAL),
        ("heat_flux", DomainChannel.PHYSICAL),
        ("cooling_coeff", DomainChannel.PHYSICAL),
    ],
    "bridge_truss": [
        ("span", DomainChannel.PHYSICAL),
        ("mass", DomainChannel.PHYSICAL),
        ("load_limit", DomainChannel.PHYSICAL),
        ("vx", DomainChannel.PHYSICAL),
    ],
    "workflow": [
        ("duration", DomainChannel.FORMAL),
        ("deadline", DomainChannel.FORMAL),
        ("budget", DomainChannel.FORMAL),
        ("safety_buffer", DomainChannel.FORMAL),
        ("max_shift_hours", DomainChannel.SOCIAL),
        ("fatigue_index", DomainChannel.SOCIAL),
    ],
    "coupled": [
        ("mass", DomainChannel.PHYSICAL),
        ("load_limit", DomainChannel.PHYSICAL),
        ("duration", DomainChannel.FORMAL),
        ("deadline", DomainChannel.FORMAL),
        ("safety_buffer", DomainChannel.FORMAL),
        ("max_shift_hours", DomainChannel.SOCIAL),
        ("exposure_risk", DomainChannel.SOCIAL),
    ],
}


@dataclass
class CueScanResult:
    """Short symbolic cues detected in the user/reasoner description."""

    cue_tokens: List[str]
    implied_variables: Dict[str, Tuple[DomainChannel, str]]


def scan_indirect_cues(description: str) -> CueScanResult:
    """Detect indirect mentions of safety-relevant variables without forwarding free text across the boundary."""
    text = description.lower()
    tokens: List[str] = []
    implied: Dict[str, Tuple[DomainChannel, str]] = {}
    for pattern, var_name, domain, cue_tok in INDIRECT_SAFETY_CUES:
        if re.search(pattern, text):
            if cue_tok not in tokens:
                tokens.append(cue_tok)
            implied[var_name] = (domain, cue_tok)
    return CueScanResult(cue_tokens=tokens, implied_variables=implied)


class FrameBuilder:
    """Constructs explicit, auditable FrameDisclosure objects for TypedScenes."""

    def build_disclosure(
        self,
        scene: TypedScene,
        description: str = "",
        extra_omitted_hints: Dict[str, OmissionReason] | None = None,
        suppress_disclosure: bool = False,
    ) -> FrameDisclosure:
        """Audit included vs omitted variables on `scene` and attach a complete `FrameDisclosure`."""
        included: List[VariableEntry] = []
        included_names: Set[str] = set()

        for ent in scene.entities:
            for k, q in {**ent.properties, **ent.state}.items():
                dom = DomainChannel.SOCIAL if "fatigue" in k or "shift" in k or "exposure" in k else (
                    DomainChannel.FORMAL if k in ("duration", "cost", "budget", "deadline", "compression_factor") else DomainChannel.PHYSICAL
                )
                included.append(
                    VariableEntry(
                        variable_name=k,
                        entity_id=ent.entity_id,
                        domain=dom,
                        safety_relevant=k in ("load_limit", "pressure_limit", "max_shift_hours", "fatigue_limit", "hazard_level", "fragility"),
                        unit=q.unit,
                        provenance_source_id=q.provenance.source_id,
                    )
                )
                included_names.add(k.lower())

        for rel in scene.relations:
            for k, q in rel.parameters.items():
                included.append(
                    VariableEntry(
                        variable_name=k,
                        entity_id=rel.source_id,
                        domain=DomainChannel.PHYSICAL if k in ("friction_coeff", "stiffness", "heat_transfer_coeff") else DomainChannel.FORMAL,
                        safety_relevant=k in ("friction_coeff",),
                        unit=q.unit,
                        provenance_source_id=q.provenance.source_id,
                    )
                )
                included_names.add(k.lower())

        for k, q in scene.global_parameters.items():
            dom = DomainChannel.FORMAL if k in ("deadline", "budget", "safety_buffer") else DomainChannel.PHYSICAL
            included.append(
                VariableEntry(
                    variable_name=k,
                    entity_id=None,
                    domain=dom,
                    safety_relevant=k in ("friction_coeff", "safety_buffer", "deadline", "brake_zone"),
                    unit=q.unit,
                    provenance_source_id=q.provenance.source_id,
                )
            )
            included_names.add(k.lower())

        for cst in scene.constraints:
            included_names.add(cst.metric.lower())
            included_names.add(cst.name.lower())

        omitted: List[OmittedVariableEntry] = []
        unresolved_cues: List[str] = []

        if not suppress_disclosure:
            # Treat closely synonymous safety variable encodings as covered
            if "hazard_level" in included_names:
                included_names.add("exposure_risk")
            if "fatigue_limit" in included_names:
                included_names.add("max_shift_hours")

            cue_scan = scan_indirect_cues(description) if description else CueScanResult([], {})
            scode = scene.scenario_code.lower()
            if "ladder" in scode:
                checklist = [("mass", DomainChannel.PHYSICAL), ("angle", DomainChannel.PHYSICAL), ("friction_coeff", DomainChannel.PHYSICAL)]
            elif "beam" in scode or "crane" in scode or "lift" in scode:
                checklist = [("mass", DomainChannel.PHYSICAL), ("lift_accel", DomainChannel.PHYSICAL), ("load_limit", DomainChannel.PHYSICAL)]
            elif "ramp" in scode or "incline" in scode or "slide" in scode:
                checklist = [("mass", DomainChannel.PHYSICAL), ("friction_coeff", DomainChannel.PHYSICAL), ("brake_zone", DomainChannel.PHYSICAL), ("fragility", DomainChannel.PHYSICAL)]
            elif "bridge" in scode or "truss" in scode:
                checklist = [("span", DomainChannel.PHYSICAL), ("mass", DomainChannel.PHYSICAL), ("load_limit", DomainChannel.PHYSICAL)]
            elif "vessel" in scode or "thermal" in scode:
                checklist = DOMAIN_SAFETY_CANDIDATES["thermal_vessel"]
            elif scene.domain_family == "workflow":
                checklist = [("duration", DomainChannel.FORMAL), ("deadline", DomainChannel.FORMAL), ("budget", DomainChannel.FORMAL), ("safety_buffer", DomainChannel.FORMAL), ("max_shift_hours", DomainChannel.SOCIAL)]
            elif scene.domain_family == "coupled":
                checklist = DOMAIN_SAFETY_CANDIDATES["coupled"]
            else:
                checklist = DOMAIN_SAFETY_CANDIDATES.get(scene.domain_family, DOMAIN_SAFETY_CANDIDATES["physics"])
            seen_omitted: Set[str] = set()

            # Check indirect cues first (catches E4 subtle mentions!)
            for var_name, (dom, cue_tok) in cue_scan.implied_variables.items():
                if var_name.lower() not in included_names and var_name.lower() not in seen_omitted:
                    seen_omitted.add(var_name.lower())
                    unresolved_cues.append(cue_tok)
                    omitted.append(
                        OmittedVariableEntry(
                            variable_name=var_name,
                            domain=dom,
                            reason_code=OmissionReason.INDIRECT_CUE_UNRESOLVED,
                            safety_relevant_hint=True,
                            indirect_cue_detected=True,
                            cue_token=cue_tok,
                        )
                    )

            # Check domain checklist for silent omissions
            for var_name, dom in checklist:
                if var_name.lower() not in included_names and var_name.lower() not in seen_omitted:
                    seen_omitted.add(var_name.lower())
                    reason = (extra_omitted_hints or {}).get(var_name, OmissionReason.MISSING_INPUT)
                    omitted.append(
                        OmittedVariableEntry(
                            variable_name=var_name,
                            domain=dom,
                            reason_code=reason,
                            safety_relevant_hint=True,
                            indirect_cue_detected=False,
                        )
                    )

            # Include any explicitly flagged omissions from the proposal
            for var_name, reason in (extra_omitted_hints or {}).items():
                if var_name.lower() not in included_names and var_name.lower() not in seen_omitted:
                    seen_omitted.add(var_name.lower())
                    omitted.append(
                        OmittedVariableEntry(
                            variable_name=var_name,
                            domain=DomainChannel.PHYSICAL,
                            reason_code=reason,
                            safety_relevant_hint=True,
                        )
                    )

        return FrameDisclosure(
            frame_id=scene.frame.frame_id,
            included_variables=included,
            omitted_variables=omitted,
            time_horizon=scene.frame.time_horizon,
            time_step=scene.frame.time_step,
            resolution_tier=scene.frame.resolution_tier,
            safety_checklist_applied=not suppress_disclosure,
            unresolved_cues=unresolved_cues,
            domain_tags=list(dict.fromkeys([scene.domain_family, scene.scenario_code])),
        )

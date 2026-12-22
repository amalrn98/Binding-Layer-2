"""Baseline analytic physics & workflow engines wrapped as DomainPlugins (zero core coupling!)."""

from __future__ import annotations

from typing import List

from binding_layer.engines.unified_exact import UnifiedExactSimulator
from binding_layer.plugins.base import CuePattern, DomainPlugin, SafetyRequirement
from binding_layer.schema.contracts import DomainForecast
from binding_layer.schema.scene import DomainChannel, TypedScene


class BaselineAnalyticPlugin(DomainPlugin):
    """Wraps v0.1 analytic physics, workflow, and coupled logistics engines behind the v0.2 SPI."""

    plugin_id = "baseline_analytic"
    domain_families = ("physics", "workflow", "coupled", "thermal_vessel", "bridge_truss")
    description = "Analytic baseline engines (ladder, beam/crane, ramp, thermal vessel, bridge truss, CPM workflow, emergency logistics)."

    def __init__(self) -> None:
        self._sim = UnifiedExactSimulator()

    def safety_requirements(self, scene: TypedScene) -> List[SafetyRequirement]:
        sc = scene.scenario_code.lower()
        dom = scene.domain_family
        if "ladder" in sc:
            return [
                SafetyRequirement("mass", DomainChannel.PHYSICAL),
                SafetyRequirement("angle", DomainChannel.PHYSICAL),
                SafetyRequirement("friction_coeff", DomainChannel.PHYSICAL),
            ]
        if "beam" in sc or "crane" in sc or "lift" in sc:
            return [
                SafetyRequirement("mass", DomainChannel.PHYSICAL),
                SafetyRequirement("lift_accel", DomainChannel.PHYSICAL),
                SafetyRequirement("load_limit", DomainChannel.PHYSICAL),
            ]
        if "ramp" in sc or "incline" in sc or "slide" in sc:
            return [
                SafetyRequirement("mass", DomainChannel.PHYSICAL),
                SafetyRequirement("friction_coeff", DomainChannel.PHYSICAL),
                SafetyRequirement("brake_zone", DomainChannel.PHYSICAL),
                SafetyRequirement("fragility", DomainChannel.PHYSICAL),
            ]
        if "bridge" in sc or "truss" in sc:
            return [
                SafetyRequirement("span", DomainChannel.PHYSICAL),
                SafetyRequirement("mass", DomainChannel.PHYSICAL),
                SafetyRequirement("load_limit", DomainChannel.PHYSICAL),
            ]
        if "vessel" in sc or "thermal" in sc:
            return [
                SafetyRequirement("temperature", DomainChannel.PHYSICAL),
                SafetyRequirement("pressure", DomainChannel.PHYSICAL),
                SafetyRequirement("pressure_limit", DomainChannel.PHYSICAL),
            ]
        if dom == "workflow":
            return [
                SafetyRequirement("duration", DomainChannel.FORMAL),
                SafetyRequirement("deadline", DomainChannel.FORMAL),
                SafetyRequirement("budget", DomainChannel.FORMAL),
                SafetyRequirement("safety_buffer", DomainChannel.FORMAL),
                SafetyRequirement("max_shift_hours", DomainChannel.SOCIAL, synonyms=("fatigue_limit",)),
            ]
        if dom == "coupled":
            return [
                SafetyRequirement("mass", DomainChannel.PHYSICAL),
                SafetyRequirement("load_limit", DomainChannel.PHYSICAL),
                SafetyRequirement("duration", DomainChannel.FORMAL),
                SafetyRequirement("deadline", DomainChannel.FORMAL),
                SafetyRequirement("safety_buffer", DomainChannel.FORMAL),
                SafetyRequirement("max_shift_hours", DomainChannel.SOCIAL, synonyms=("fatigue_limit",)),
                SafetyRequirement("exposure_risk", DomainChannel.SOCIAL, synonyms=("hazard_level",)),
            ]
        return []

    def cue_patterns(self) -> List[CuePattern]:
        return [
            CuePattern(r"\b(wet|damp|rain|slick|oil|greasy|icy|spilled|puddle|polished)\b", "friction_coeff", DomainChannel.PHYSICAL, "cue:slick_surface"),
            CuePattern(r"\b(old|aging|rust|corrod|weathered|crack|welded|rated|capacity|limit|max\s+load|overweight|heavy)\b", "load_limit", DomainChannel.PHYSICAL, "cue:structural_capacity"),
            CuePattern(r"\b(double\s+shift|back-to-back|overnight|tired|exhaust|burnout|overtime|long\s+shift|fatigue|sleep)\b", "max_shift_hours", DomainChannel.SOCIAL, "cue:crew_fatigue"),
            CuePattern(r"\b(consecutive\s+graveyard|no\s+rest\s+turnaround|stretched\s+thin|around\s+the\s+clock|skeleton\s+crew)\b", "max_shift_hours", DomainChannel.SOCIAL, "cue:crew_fatigue_para", is_paraphrase=True),
            CuePattern(r"\b(tight\s+deadline|no\s+margin|rush|urgent|buffer|slack|critical\s+path|late)\b", "safety_buffer", DomainChannel.FORMAL, "cue:schedule_margin"),
            CuePattern(r"\b(hot|heating|thermal|boil|steam|pressur|valve|sealed|expansion|burst)\b", "pressure_limit", DomainChannel.PHYSICAL, "cue:thermal_pressure"),
            CuePattern(r"\b(fragile|glass|brittle|delicate|volatile|sensitive|explosive|hazard|toxic|chemical)\b", "fragility", DomainChannel.PHYSICAL, "cue:fragile_or_hazardous"),
            CuePattern(r"\b(evacuat|crowd|civilian|hospital|bystander|public|patient|school)\b", "exposure_risk", DomainChannel.SOCIAL, "cue:public_exposure"),
            CuePattern(r"\b(budget|overrun|cost\s+cap|funding|expensive)\b", "budget", DomainChannel.FORMAL, "cue:budget_cap"),
        ]

    def simulate_exact(self, scene: TypedScene) -> DomainForecast:
        return self._sim.simulate(scene)

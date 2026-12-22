"""Domain-agnostic Service Provider Interface (SPI) for Binding Layer v0.2.

Core Binding Layer knows NOTHING about ladders, beams, crews, molecules, or organs.
Any scientific or operational discipline plugs in cleanly via `DomainPlugin`:
  - Custom Pint units (auto-registered)
  - Declarative safety-frame variable requirements (with synonyms + expected ranges)
  - Indirect linguistic/conceptual cue patterns (for FrameDisclosure & auditing)
  - Exact simulation kernel (`TypedScene -> DomainForecast`)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from binding_layer.schema.contracts import DomainForecast
from binding_layer.schema.scene import DomainChannel, TypedScene
from binding_layer.schema.units import register_units


@dataclass(frozen=True)
class SafetyRequirement:
    """Declarative safety-relevant variable required in a domain frame (replaces hardcoded core checklists!)."""

    variable_name: str
    domain: DomainChannel
    synonyms: Tuple[str, ...] = ()
    applies_when: Optional[Callable[[TypedScene], bool]] = None
    rationale_code: str = "plugin_safety_requirement"
    min_plausible: Optional[float] = None
    max_plausible: Optional[float] = None


@dataclass(frozen=True)
class CuePattern:
    """Regex cue mapped to a safety-relevant variable implied indirectly in a description."""

    pattern: str
    variable_name: str
    domain: DomainChannel
    cue_token: str
    is_paraphrase: bool = False


class DomainPlugin(ABC):
    """Pluggable scientific/operational substrate behind the Binding Layer narrow waist."""

    plugin_id: str
    domain_families: Tuple[str, ...] = ()
    unit_definitions: Tuple[str, ...] = ()
    description: str = ""

    def register_plugin_units(self) -> None:
        if self.unit_definitions:
            register_units(self.unit_definitions)

    def can_handle(self, scene: TypedScene) -> bool:
        return scene.domain_family in self.domain_families

    def safety_requirements(self, scene: TypedScene) -> List[SafetyRequirement]:
        return []

    def cue_patterns(self) -> List[CuePattern]:
        return []

    @abstractmethod
    def simulate_exact(self, scene: TypedScene) -> DomainForecast:
        """Run exact/mechanistic simulation on `scene` and return a typed `DomainForecast`."""


class PluginRegistry:
    """Dynamic registry routing scenes, units, safety rules, and cues with zero hardcoded core logic."""

    def __init__(self) -> None:
        self._plugins: Dict[str, DomainPlugin] = {}
        self._order: List[str] = []

    def register(self, plugin: DomainPlugin, prepend: bool = False) -> None:
        plugin.register_plugin_units()
        self._plugins[plugin.plugin_id] = plugin
        if plugin.plugin_id in self._order:
            self._order.remove(plugin.plugin_id)
        if prepend:
            self._order.insert(0, plugin.plugin_id)
        else:
            self._order.append(plugin.plugin_id)

    def unregister(self, plugin_id: str) -> None:
        self._plugins.pop(plugin_id, None)
        if plugin_id in self._order:
            self._order.remove(plugin_id)

    def get(self, plugin_id: str) -> Optional[DomainPlugin]:
        return self._plugins.get(plugin_id)

    def list_plugins(self) -> List[DomainPlugin]:
        return [self._plugins[pid] for pid in self._order]

    def resolve(self, scene: TypedScene) -> DomainPlugin:
        for pid in self._order:
            p = self._plugins[pid]
            if p.can_handle(scene):
                return p
        raise KeyError(
            f"No registered DomainPlugin can handle domain_family='{scene.domain_family}' "
            f"(scenario='{scene.scenario_code}'). Registered plugins: {self._order}"
        )

    def safety_requirements_for(self, scene: TypedScene) -> List[SafetyRequirement]:
        reqs: List[SafetyRequirement] = []
        seen: set[str] = set()
        for pid in self._order:
            p = self._plugins[pid]
            if p.can_handle(scene):
                for r in p.safety_requirements(scene):
                    if r.applies_when is not None and not r.applies_when(scene):
                        continue
                    if r.variable_name.lower() not in seen:
                        seen.add(r.variable_name.lower())
                        reqs.append(r)
        return reqs

    def all_cue_patterns(self, include_paraphrases: bool = True) -> List[CuePattern]:
        out: List[CuePattern] = []
        for pid in self._order:
            for cp in self._plugins[pid].cue_patterns():
                if include_paraphrases or not cp.is_paraphrase:
                    out.append(cp)
        return out

    def describe(self) -> List[Dict[str, object]]:
        return [
            {
                "plugin_id": p.plugin_id,
                "domain_families": list(p.domain_families),
                "units_added": len(p.unit_definitions),
                "description": p.description,
            }
            for p in self.list_plugins()
        ]

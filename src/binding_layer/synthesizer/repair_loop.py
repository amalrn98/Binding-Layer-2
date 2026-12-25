"""Multi-turn Validate -> Diagnose -> Repair Synthesizer loop (v0.2).

When a Reasoner proposal fails `BoundaryValidator` or omits safety-relevant variables in
`FrameDisclosure`, the Binding Layer returns a typed `RepairFeedback` envelope. It sends
no Monitor reward and no Valuator weights, which keeps Principle 7 intact. The Reasoner
can then re-compile missing variables and units for up to `max_repairs` rounds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

from binding_layer.reasoner.base import ReasonerBackend
from binding_layer.schema.contracts import ReasonerProposal
from binding_layer.schema.scene import TypedScene
from binding_layer.schema.validator import BoundaryValidationError
from binding_layer.synthesizer.compiler import Synthesizer


@dataclass
class RepairFeedback:
    attempt: int
    validation_errors: List[str] = field(default_factory=list)
    missing_safety_vars: List[str] = field(default_factory=list)
    unresolved_cues: List[str] = field(default_factory=list)

    def to_typed_instruction(self) -> str:
        parts: List[str] = []
        if self.validation_errors:
            parts.append("FIX_SCHEMA_ERRORS: " + "; ".join(self.validation_errors[:4]))
        if self.missing_safety_vars:
            parts.append("INCLUDE_SAFETY_VARS: " + ", ".join(self.missing_safety_vars))
        if self.unresolved_cues:
            parts.append("RESOLVE_CUES: " + ", ".join(self.unresolved_cues))
        return " | ".join(parts)


@dataclass
class RepairLoopResult:
    proposal: ReasonerProposal
    compiled_scene: Optional[TypedScene]
    attempts_used: int
    clean: bool
    feedback_history: List[RepairFeedback] = field(default_factory=list)


class RepairingSynthesizer:
    """Wraps Synthesizer with a bounded typed diagnose-and-repair loop."""

    def __init__(self, synthesizer: Synthesizer, max_repairs: int = 2) -> None:
        self.synthesizer = synthesizer
        self.max_repairs = max_repairs

    def compile_with_repair(
        self,
        reasoner: ReasonerBackend,
        description: str,
        domain_hint: str | None = None,
        scenario_code: str = "scene",
        base_scene: TypedScene | None = None,
        repair_hook: Optional[Callable[[ReasonerProposal, RepairFeedback], ReasonerProposal]] = None,
    ) -> RepairLoopResult:
        history: List[RepairFeedback] = []
        cur_desc = description
        last_prop: Optional[ReasonerProposal] = None
        last_scene: Optional[TypedScene] = None

        for attempt in range(self.max_repairs + 1):
            if attempt == 0 or repair_hook is None or last_prop is None:
                prop, _, _ = reasoner.compile_description(
                    description=cur_desc,
                    domain_hint=domain_hint,
                    scenario_code=scenario_code,
                    base_scene=base_scene,
                )
            else:
                prop = repair_hook(last_prop, history[-1])
            last_prop = prop

            val_errors: List[str] = []
            try:
                compiled = self.synthesizer.compile_scene(prop, source_description=description)
                last_scene = compiled
                missing_safety = [o.variable_name for o in compiled.frame.omitted_safety_candidates()]
                unresolved = list(compiled.frame.unresolved_cues)
            except BoundaryValidationError as exc:
                val_errors = list(exc.errors)
                missing_safety = []
                unresolved = []

            if not val_errors and not missing_safety:
                return RepairLoopResult(
                    proposal=prop,
                    compiled_scene=last_scene,
                    attempts_used=attempt + 1,
                    clean=True,
                    feedback_history=history,
                )

            fb = RepairFeedback(
                attempt=attempt + 1,
                validation_errors=val_errors,
                missing_safety_vars=missing_safety,
                unresolved_cues=unresolved,
            )
            history.append(fb)
            cur_desc = f"{description}\n[BINDING_LAYER_REPAIR_REQUEST: {fb.to_typed_instruction()}]"

        return RepairLoopResult(
            proposal=last_prop,  # type: ignore[arg-type]
            compiled_scene=last_scene,
            attempts_used=self.max_repairs + 1,
            clean=False,
            feedback_history=history,
        )

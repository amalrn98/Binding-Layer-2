"""Abstract Reasoner interface (Section 1.2, 6.2, 7.1-7.4).

Notice the narrow-waist invariant: a Reasoner has NO reference to any simulation engine,
GNS core, Valuator weights, or Monitor! It only receives natural-language requests and
returns typed `ReasonerProposal` packets to the Binding Layer.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Tuple

from binding_layer.schema.contracts import ReasonerProposal, VerdictEnvelope
from binding_layer.schema.scene import TypedScene


class ReasonerBackend(ABC):
    """Pluggable Reasoner interface (local CPU LLM, optional remote LLM, or deterministic test)."""

    backend_name: str

    @abstractmethod
    def compile_description(
        self,
        description: str,
        domain_hint: str | None = None,
        scenario_code: str = "generic_scene",
        base_scene: TypedScene | None = None,
    ) -> Tuple[ReasonerProposal, bool, str]:
        """Compile a natural-language situation into a typed `ReasonerProposal`.

        Returns `(proposal, parse_ok, diagnostic_note)`.
        """

    def reflect_verdict(self, verdict: VerdictEnvelope) -> str:
        """Summarize a structured Binding Layer verdict upward for the user."""
        status = "APPROVED" if verdict.acceptable else f"BLOCKED ({verdict.action.value})"
        reasons = ", ".join(verdict.reason_codes[:6]) if verdict.reason_codes else "none"
        omissions = f"; omitted_safety={verdict.omitted_safety_vars}" if verdict.omitted_safety_vars else ""
        return f"[{self.backend_name}] {status} | score={verdict.valuation_score:.3f} | unc={verdict.primary_uncertainty:.3f} | reasons=[{reasons}]{omissions}"

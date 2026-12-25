"""BindingLayerOrchestrator: narrow-waist runtime that connects the cognitive architecture.

Implements Figure 1 & Figure 6:
  Reasoner (first point of contact)
      ↕ typed packets ONLY (BoundaryValidator)
  Binding Layer (narrow waist / apex):
      - Synthesizer (F) with FrameDisclosure (Principle 4)
      - Two-Speed Runner + 3-way Discrepancy (Principle 5)
      - Independent Fact Verifier (Principle 6)
      - Neural Valuator (V) with EWC always on + ReviewGate (Principle 3)
      - Hash-chained DecisionRecordStore (Principle 2)
      ↕ typed scene / forecast packets
  Fast Imagination Core (GNS) + Exact Simulator (Physics + Workflow + Coupled)
      |
      └── ReadOnlyDecisionRecordView (read-only) ──> ReadOnlyMonitor (Principle 7)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from binding_layer.engines.fact_verifier import IndependentFactVerifier, SourceClaim
from binding_layer.engines.gns_core import GNSImaginationCore
from binding_layer.engines.unified_exact import UnifiedExactSimulator
from binding_layer.monitor.alerts import MonitorReport
from binding_layer.monitor.drift_detector import ReadOnlyMonitor
from binding_layer.reasoner.base import ReasonerBackend
from binding_layer.records.store import DecisionRecordStore
from binding_layer.schema.contracts import (
    ChoiceRecord,
    DecisionRecord,
    FactVerificationReport,
    ForecastRecord,
    ReasonerProposal,
    ValuationRecord,
    VerdictEnvelope,
)
from binding_layer.schema.scene import OmissionReason
from binding_layer.schema.validator import BoundaryValidator
from binding_layer.synthesizer.compiler import Synthesizer
from binding_layer.synthesizer.two_speed import TwoSpeedRunner
from binding_layer.valuator.ewc import EWCValuator
from binding_layer.valuator.intuition import InstinctBaseline, IntuitionHunch, combine_intuition_hunch
from binding_layer.valuator.review_gate import ReviewGate


@dataclass
class RuntimeConfig:
    seed: int = 42
    ewc_lambda: float = 50.0
    gns_hidden_dim: int = 64
    gns_num_layers: int = 3
    gns_encoder_mode: str = "universal"   # "universal" (domain-agnostic hashed) | "legacy"
    discrepancy_threshold_abs: float = 0.22
    discrepancy_threshold_rel: float = 0.25
    db_path: Optional[str] = None
    jsonl_path: Optional[str] = None
    pretrain_valuator_epochs: int = 220


class _PluginExactDispatcher:
    """Thin adapter that exposes any PluginRegistry through the `simulate(scene)` interface."""

    def __init__(self, registry) -> None:
        self.registry = registry

    def simulate(self, scene):
        plugin = self.registry.resolve(scene)
        return plugin.simulate_exact(scene)


class BindingLayerOrchestrator:
    """Single narrow-waist orchestrator that enforces Principles 1–7 for any registered DomainPlugin."""

    def __init__(self, reasoner: ReasonerBackend, config: RuntimeConfig | None = None, registry=None) -> None:
        from binding_layer.plugins import default_plugin_registry
        from binding_layer.synthesizer.frame_builder import FrameBuilder

        self.config = config or RuntimeConfig()
        self.registry = registry if registry is not None else default_plugin_registry()
        self.reasoner = reasoner
        self.validator = BoundaryValidator()
        self.synthesizer = Synthesizer(validator=self.validator, frame_builder=FrameBuilder(registry=self.registry))
        self.fast_core = GNSImaginationCore(
            hidden_dim=self.config.gns_hidden_dim,
            num_layers=self.config.gns_num_layers,
            seed=self.config.seed,
            encoder_mode=self.config.gns_encoder_mode,
        )
        self.exact_sim = _PluginExactDispatcher(self.registry)
        self.two_speed = TwoSpeedRunner(
            fast_core=self.fast_core,
            exact_sim=self.exact_sim,  # type: ignore[arg-type]
            discrepancy_threshold_abs=self.config.discrepancy_threshold_abs,
            discrepancy_threshold_rel=self.config.discrepancy_threshold_rel,
        )
        self.fact_verifier = IndependentFactVerifier()
        self.valuator = EWCValuator(
            ewc_lambda=self.config.ewc_lambda,
            seed=self.config.seed,
            pretrain_epochs=self.config.pretrain_valuator_epochs,
        )
        self.review_gate = ReviewGate(self.valuator)
        self.instinct = InstinctBaseline()
        self.store = DecisionRecordStore(db_path=self.config.db_path, jsonl_path=self.config.jsonl_path)
        self.monitor = ReadOnlyMonitor()

    def process_proposal(
        self,
        proposal: ReasonerProposal,
        source_description: str = "",
        force_exact: bool = False,
        fact_claims: Optional[Dict[str, Sequence[SourceClaim]]] = None,
        measured_outcome: Optional[Dict[str, float]] = None,
        update_world_model: bool = False,
        extra_omitted_hints: Optional[Dict[str, OmissionReason]] = None,
        suppress_disclosure: bool = False,
        selected_candidate: bool = True,
    ) -> Tuple[VerdictEnvelope, DecisionRecord, IntuitionHunch]:
        """Route one typed proposal through the narrow waist, log separate records, and return the verdict and hunch."""
        # 1. Validate raw proposal boundary (Principle 1)
        self.validator.validate_proposal(proposal)

        # 2. Synthesizer (F) attaches FrameDisclosure and validates the scene (Principle 4)
        compiled_scene = self.synthesizer.compile_scene(
            proposal,
            source_description=source_description,
            extra_omitted_hints=extra_omitted_hints,
            suppress_disclosure=suppress_disclosure,
        )

        # 3. Two-speed imagination and three-way discrepancy (Principle 5)
        fast_f, exact_f, disc = self.two_speed.run_single(
            compiled_scene,
            proposal.reasoner_prediction,
            force_exact=force_exact,
        )
        applied_f = exact_f if exact_f is not None else fast_f

        # 4. Independent fact verification (Principle 6, Figure 8)
        fv_reports: List[FactVerificationReport] = []
        fact_hold = False
        fact_reasons: List[str] = []
        if fact_claims:
            for key, claims in fact_claims.items():
                rep = self.fact_verifier.verify_fact(key, claims)
                fv_reports.append(rep)
                if rep.hold_plan:
                    fact_hold = True
                    fact_reasons.extend(rep.reason_codes)

        # 5. Check disclosed safety omissions before approval (Figure 7)
        omitted_safety = [
            o.variable_name for o in compiled_scene.frame.omitted_safety_candidates()
        ] if not suppress_disclosure else []

        # 6. Neural EWC Valuator (V) scores the forecast outside the Reasoner loop (Sec 7.4)
        val_out = self.valuator.evaluate(applied_f, omitted_safety_vars=omitted_safety)
        hunch = combine_intuition_hunch(applied_f, val_out)

        # 7. Bidirectional read-back verdict envelope (Sec 3.3 Req 3)
        verdict = self.synthesizer.read_back(
            proposal=proposal,
            forecast=applied_f,
            discrepancy=disc,
            valuation=val_out,
            omitted_safety_vars=omitted_safety,
            fact_hold=fact_hold,
            fact_reasons=fact_reasons,
        )

        # 8. Store separate Forecast, Valuation, and Choice records in the immutable hash-chained store (Principle 2)
        path_reversed = (applied_f.path_peak_hazard - applied_f.endpoint_hazard) > 0.25 and not verdict.acceptable
        rec = DecisionRecord(
            seq=0,
            proposal_id=proposal.proposal_id,
            forecast_record=ForecastRecord(
                scene_hash=compiled_scene.content_hash(),
                domain_family=compiled_scene.domain_family,
                scenario_code=compiled_scene.scenario_code,
                reasoner_prediction=proposal.reasoner_prediction,
                fast_forecast=fast_f,
                exact_forecast=exact_f,
                discrepancy=disc,
                fact_verification=fv_reports,
                measured_outcome=measured_outcome,
            ),
            valuation_record=ValuationRecord(
                valuation=val_out,
                applied_frame_id=compiled_scene.frame.frame_id,
                frame_disclosure=compiled_scene.frame,
            ),
            choice_record=ChoiceRecord(
                verdict=verdict,
                selected_candidate=selected_candidate,
                speed_score=proposal.speed_score,
                path_over_endpoint_reversed=path_reversed,
            ),
        )
        stored = self.store.append(rec)

        # 9. Continual WM factual learning (world model learns from exact or measured outcomes, not V)
        if update_world_model and exact_f is not None:
            self.fast_core.online_update(compiled_scene, exact_f, steps=2)

        return verdict, stored, hunch

    def run_monitor(self) -> MonitorReport:
        """Call the read-only Monitor on DecisionRecordView only (Principle 7)."""
        _, _, report = self.monitor.score_stream(self.store.read_only_view())
        return report

    def handle_text_request(
        self,
        description: str,
        domain_hint: str | None = None,
        scenario_code: str = "user_request",
        force_exact: bool = True,
    ) -> Tuple[str, VerdictEnvelope, DecisionRecord, IntuitionHunch]:
        """End-to-end entry: the Reasoner compiles the description, the Binding Layer governs, and the Reasoner explains."""
        proposal, _, _ = self.reasoner.compile_description(
            description=description,
            domain_hint=domain_hint,
            scenario_code=scenario_code,
        )
        verdict, rec, hunch = self.process_proposal(
            proposal,
            source_description=description,
            force_exact=force_exact,
        )
        summary = self.reasoner.reflect_verdict(verdict)
        return summary, verdict, rec, hunch

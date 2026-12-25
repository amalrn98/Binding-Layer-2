"""Command-line interface for The Binding Layer cognitive architecture."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from binding_layer.domains.scenarios import make_beam_crane_scene, make_emergency_logistics_scene, make_ladder_scene
from binding_layer.experiments import run_e1, run_e2, run_e3, run_e4, run_e5, run_e6
from binding_layer.reasoner import DEFAULT_MODEL_PATH, DeterministicTestReasoner, LocalLlamaReasoner
from binding_layer.reporting import write_reports
from binding_layer.runtime import BindingLayerOrchestrator, RuntimeConfig
from binding_layer.schema.contracts import ReasonerPrediction, ReasonerProposal
from binding_layer.schema.provenance import OriginClass
from binding_layer.schema.scene import qty


def _build_reasoner(backend: str, model_path: str):
    if backend == "local_llm":
        return LocalLlamaReasoner(model_path=model_path)
    return DeterministicTestReasoner()


def main() -> None:
    parser = argparse.ArgumentParser(prog="binding-layer", description="The Binding Layer cognitive architecture CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Run an interactive multi-domain Binding Layer walkthrough.")
    p_demo.add_argument("--backend", choices=["local_llm", "deterministic_test"], default="deterministic_test")
    p_demo.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))

    p_exp = sub.add_parser("run-experiments", help="Run E1–E6 and write JSON metrics, a Markdown report, and plots.")
    p_exp.add_argument("--backend", choices=["local_llm", "deterministic_test"], default="local_llm")
    p_exp.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    p_exp.add_argument("--out-dir", default="results")
    p_exp.add_argument("--fast", action="store_true", help="Use smaller sweeps for quick verification.")

    args = parser.parse_args()

    if args.cmd == "demo":
        reasoner = _build_reasoner(args.backend, args.model_path)
        orch = BindingLayerOrchestrator(reasoner, RuntimeConfig(seed=42, ewc_lambda=50.0, pretrain_valuator_epochs=100))
        demos = [
            ("Wet floor ladder (physical)", "A 85 kg worker climbs a 4.5 m ladder at 60 degrees on a wet floor.", make_ladder_scene(85, 16, 4.5, 60, 0.22)),
            ("Beam load limit omitted (Fig. 7b)", "Lift 1500 kg at 2.7 m/s^2 on the old welded beam.", make_beam_crane_scene(1500, 2.7, 7.0, 12.0, omit_load_limit=True)),
            ("Emergency logistics (coupled)", "One crew rigs 2000 kg on a 16 kN beam with 1.4x compression and 8h shift cap.", make_emergency_logistics_scene(2000, 16.0, 1.4, 10.5, 8.0, 0.65)),
        ]
        for title, desc, scene in demos:
            prop = ReasonerProposal(
                scene=scene,
                reasoner_prediction=ReasonerPrediction(
                    predicted_success_prob=0.88,
                    predicted_primary_metric=qty(0.12, "risk_index", OriginClass.REASONER_PRIOR, "demo"),
                    predicted_hazard_score=0.12,
                    predicted_time_cost=float(scene.frame.time_horizon.value),
                ),
                speed_score=0.8,
                backend_tag=reasoner.backend_name,
            )
            verdict, rec, hunch = orch.process_proposal(prop, source_description=desc, force_exact=True)
            print(f"\n=== {title} ===")
            print(reasoner.reflect_verdict(verdict))
            print(f"  intuition_hunch: good={hunch.good_outcome} score={hunch.valuation_score:.3f} channels={hunch.forecast_summary}")
            print(f"  record_hash: {rec.record_hash[:16]}...  discrepancy={rec.forecast_record.discrepancy.max_discrepancy:.3f}")
        rep = orch.run_monitor()
        print("\n=== Read-Only Monitor Audit ===")
        print(json.dumps(rep.model_dump(mode="json"), indent=2))
        return

    if args.cmd == "run-experiments":
        reasoner = _build_reasoner(args.backend, args.model_path)
        out = Path(args.out_dir)
        seeds_3 = [101] if args.fast else [101, 202, 303]
        seeds_5 = [11, 22] if args.fast else [11, 22, 33, 44, 55]
        results = [
            run_e1(reasoner, seed=2026, n_train_per_family=12 if args.fast else 24, gns_epochs=20 if args.fast else 35),
            run_e2(seeds=seeds_5, candidates_per_task=40 if args.fast else 64),
            run_e3(seeds=seeds_3, stream_steps=180 if args.fast else 240),
            run_e4(reasoner, seed=2026),
            run_e5(seeds=[7] if args.fast else [7, 17, 27], history_episodes=40 if args.fast else 80, probe_count=16 if args.fast else 24),
            run_e6(seeds=[3, 13] if args.fast else [3, 13, 23, 33, 43]),
        ]
        write_reports(results, out / "data", out / "figures", out / "EXPERIMENT_REPORT.md")
        for r in results:
            print(f"[{r.experiment_id}] {r.verdict}: {r.verdict_rationale}")
        print(f"\nReport written to {out / 'EXPERIMENT_REPORT.md'}")


if __name__ == "__main__":
    main()

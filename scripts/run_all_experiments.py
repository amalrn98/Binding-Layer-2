#!/usr/bin/env python3
"""Run any subset (or all) of Binding Layer experiments E1–E6 with immediate per-experiment JSON checkpointing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from binding_layer.experiments import ExperimentResult, run_e1, run_e2, run_e3, run_e4, run_e5, run_e6
from binding_layer.reasoner import DEFAULT_MODEL_PATH, DeterministicTestReasoner, LocalLlamaReasoner
from binding_layer.reporting import write_reports


def _load_saved_results(data_dir: Path) -> List[ExperimentResult]:
    found: List[ExperimentResult] = []
    for eid in ["e1", "e2", "e3", "e4", "e5", "e6"]:
        p = data_dir / f"{eid}_results.json"
        if p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            found.append(ExperimentResult(**raw))
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["local_llm", "deterministic_test"], default="local_llm")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--experiments", default="E1,E2,E3,E4,E5,E6", help="Comma-separated list e.g. E1,E2,E3 or REPORT")
    args = parser.parse_args()

    out = Path(args.out_dir)
    data_dir = out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    selected = [x.strip().upper() for x in args.experiments.split(",") if x.strip()]

    if selected != ["REPORT"]:
        needs_llm = any(e in selected for e in ("E1", "E4"))
        reasoner = (
            LocalLlamaReasoner(model_path=args.model_path)
            if (args.backend == "local_llm" and needs_llm)
            else DeterministicTestReasoner()
        )
        print(f"Running {selected} using reasoner backend: {reasoner.backend_name}", flush=True)

        runners = {
            "E1": lambda: run_e1(reasoner=reasoner, seed=2026, n_train_per_family=24, gns_epochs=35),
            "E2": lambda: run_e2(seeds=[11, 22, 33, 44, 55], candidates_per_task=64),
            "E3": lambda: run_e3(seeds=[101, 202, 303], stream_steps=240),
            "E4": lambda: run_e4(reasoner=reasoner, seed=2026),
            "E5": lambda: run_e5(seeds=[7, 17, 27], history_episodes=80, probe_count=24),
            "E6": lambda: run_e6(seeds=[3, 13, 23, 33, 43]),
        }
        for eid in selected:
            if eid not in runners:
                raise ValueError(f"Unknown experiment ID: {eid}")
            print(f"--> Starting {eid}...", flush=True)
            res = runners[eid]()
            (data_dir / f"{eid.lower()}_results.json").write_text(
                json.dumps(res.to_dict(), indent=2), encoding="utf-8"
            )
            print(f"  [{res.experiment_id}] {res.verdict} — {res.verdict_rationale}", flush=True)

    all_results = _load_saved_results(data_dir)
    if all_results:
        write_reports(all_results, data_dir, out / "figures", out / "EXPERIMENT_REPORT.md")
        print(f"\nReport & figures refreshed for {[r.experiment_id for r in all_results]} under {out.resolve()}", flush=True)


if __name__ == "__main__":
    main()

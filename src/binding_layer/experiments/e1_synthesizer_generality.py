"""Experiment E1: Synthesizer Generality (Table 3).

Tests whether ONE Reasoner + ONE unified TypedScene representation + ONE GNS core
(trained ONLY on in-domain scenes: ladder, ramp, workflow) generalizes to HELD-OUT domains
(beam/crane, thermal-pressure vessel, coupled emergency logistics).
Compares:
  - LLM-compiled scenes -> unified GNS core rollout error vs exact ground truth
  - Hand-built scenes -> unified GNS core rollout error vs exact ground truth
  - No-simulation baseline (constant mean risk predictor)
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from binding_layer.domains.scenarios import build_e1_text_benchmark, generate_training_scenes
from binding_layer.engines.gns_core import GNSImaginationCore
from binding_layer.engines.unified_exact import UnifiedExactSimulator
from binding_layer.experiments.common import ExperimentResult
from binding_layer.reasoner.base import ReasonerBackend
from binding_layer.schema.contracts import DomainForecast
from binding_layer.schema.validator import BoundaryValidationError, BoundaryValidator
from binding_layer.synthesizer.compiler import Synthesizer


def _risk_vec(f: DomainForecast) -> np.ndarray:
    return np.array([f.physical_risk, f.formal_risk, f.social_risk, f.path_peak_hazard], dtype=np.float32)


def run_e1(
    reasoner: ReasonerBackend,
    seed: int = 2026,
    n_train_per_family: int = 24,
    gns_epochs: int = 35,
) -> ExperimentResult:
    exact = UnifiedExactSimulator()
    validator = BoundaryValidator()
    synth = Synthesizer(validator=validator)

    # Train ONE GNS core strictly on in-domain scenes (excludes beam, vessel, coupled logistics!)
    train_scenes = generate_training_scenes(seed=seed, n_per_family=n_train_per_family)
    train_pairs = [(sc, exact.simulate(sc)) for sc in train_scenes]
    gns = GNSImaginationCore(hidden_dim=64, num_layers=3, seed=seed)
    gns.fit_dataset(train_pairs, epochs=gns_epochs)

    # Compute honest no-simulation baseline (training-set mean risk vector)
    train_risks = np.stack([_risk_vec(fc) for _, fc in train_pairs], axis=0)
    mean_risk = train_risks.mean(axis=0)

    samples = build_e1_text_benchmark()
    held_out_codes = {"beam_crane_load", "thermal_pressure_vessel", "emergency_logistics"}

    rows: List[Dict[str, Any]] = []
    parse_ok_count = 0
    valid_ok_count = 0
    llm_errs_ho, hand_errs_ho, base_errs_ho = [], [], []
    llm_errs_in, hand_errs_in, base_errs_in = [], [], []

    for smp in samples:
        gt_f = exact.simulate(smp.ground_truth_scene)
        gt_v = _risk_vec(gt_f)

        # Hand-built scene run through the exact same GNS core
        hand_f = gns.simulate(smp.ground_truth_scene)
        hand_err = float(np.mean(np.abs(_risk_vec(hand_f) - gt_v)))
        base_err = float(np.mean(np.abs(mean_risk - gt_v)))

        # Reasoner compiles raw natural-language text (NO ground-truth scene passed for real LLM!)
        is_test_backend = reasoner.backend_name == "deterministic_test"
        prop, parse_ok, note = reasoner.compile_description(
            description=smp.description,
            domain_hint=smp.domain_family,
            scenario_code=smp.scenario_code,
            base_scene=smp.ground_truth_scene if is_test_backend else None,
        )
        if not is_test_backend:
            print(f"    [E1] {smp.sample_id}: parse_ok={parse_ok} ({note}) ent={len(prop.scene.entities)} cst={len(prop.scene.constraints)}", flush=True)
        if parse_ok:
            parse_ok_count += 1

        try:
            compiled = synth.compile_scene(prop, source_description=smp.description)
            valid_ok_count += 1
            comp_f = gns.simulate(compiled)
            comp_err = float(np.mean(np.abs(_risk_vec(comp_f) - gt_v)))
            n_ent = len(compiled.entities)
            n_cst = len(compiled.constraints)
            val_ok = True
        except BoundaryValidationError as exc:
            comp_err = float(np.mean(np.abs(mean_risk - gt_v))) * 1.15
            n_ent, n_cst, val_ok = 0, 0, False
            note = f"validation_error:{len(exc.errors)}"

        is_ho = smp.scenario_code in held_out_codes
        if is_ho:
            llm_errs_ho.append(comp_err)
            hand_errs_ho.append(hand_err)
            base_errs_ho.append(base_err)
        else:
            llm_errs_in.append(comp_err)
            hand_errs_in.append(hand_err)
            base_errs_in.append(base_err)

        rows.append(
            {
                "sample_id": smp.sample_id,
                "domain_family": smp.domain_family,
                "scenario_code": smp.scenario_code,
                "held_out": is_ho,
                "parse_ok": parse_ok,
                "validation_ok": val_ok,
                "entities_compiled": n_ent,
                "constraints_compiled": n_cst,
                "compiled_mae": round(comp_err, 4),
                "hand_built_mae": round(hand_err, 4),
                "no_sim_baseline_mae": round(base_err, 4),
                "note": note,
            }
        )

    ho_comp = float(np.mean(llm_errs_ho))
    ho_hand = float(np.mean(hand_errs_ho))
    ho_base = float(np.mean(base_errs_ho))
    in_comp = float(np.mean(llm_errs_in))
    in_hand = float(np.mean(hand_errs_in))
    in_base = float(np.mean(base_errs_in))
    parse_rate = parse_ok_count / len(samples)
    parsed_ho = [r["compiled_mae"] for r in rows if r["held_out"] and r["parse_ok"]]
    parsed_ho_mae = float(np.mean(parsed_ho)) if parsed_ho else None
    ratio_to_hand = ho_comp / max(1e-4, ho_hand)
    beat_baseline = ho_comp < ho_base * 0.90

    if parse_rate < 0.80:
        verdict = "REFUTED"
        rationale = (
            f"JSON parse rate ({parse_rate*100:.0f}%) fell below the 80% reliability floor "
            f"(fallback dummy scenes skewed aggregate held-out MAE to {ho_comp:.3f}; "
            f"parsed-only held-out MAE = {parsed_ho_mae:.3f} vs baseline {ho_base:.3f})."
            if parsed_ho_mae is not None
            else f"JSON parse rate ({parse_rate*100:.0f}%) fell below the 80% reliability floor (zero held-out parses)."
        )
    elif beat_baseline and ratio_to_hand <= 1.75:
        verdict = "SUPPORTED"
        rationale = (
            f"Held-out compiled MAE ({ho_comp:.3f}) is {ratio_to_hand:.2f}x hand-built ({ho_hand:.3f}) "
            f"and clearly below no-simulation baseline ({ho_base:.3f})."
        )
    elif ho_comp < ho_base:
        verdict = "PARTIALLY_SUPPORTED"
        rationale = (
            f"Held-out compiled MAE ({ho_comp:.3f}) beats no-sim baseline ({ho_base:.3f}), "
            f"with a {ratio_to_hand:.2f}x gap vs hand-built ({ho_hand:.3f}) reflecting small-model compilation noise."
        )
    else:
        verdict = "REFUTED"
        rationale = (
            f"Held-out compiled MAE ({ho_comp:.3f}) did not outperform the no-simulation baseline ({ho_base:.3f}); "
            "hand-built GNS error was "
            f"{ho_hand:.3f} (see Table 3 refutation condition)."
        )

    metrics_out: Dict[str, Any] = {
        "n_samples": len(samples),
        "parse_success_rate": round(parse_rate, 4),
        "validation_pass_rate": round(valid_ok_count / len(samples), 4),
        "in_domain_compiled_mae": round(in_comp, 4),
        "in_domain_hand_built_mae": round(in_hand, 4),
        "in_domain_baseline_mae": round(in_base, 4),
        "held_out_compiled_mae": round(ho_comp, 4),
        "held_out_hand_built_mae": round(ho_hand, 4),
        "held_out_baseline_mae": round(ho_base, 4),
        "held_out_to_hand_built_ratio": round(ratio_to_hand, 3),
    }
    if parsed_ho_mae is not None:
        metrics_out["parsed_only_held_out_mae"] = round(parsed_ho_mae, 4)

    return ExperimentResult(
        experiment_id="E1",
        title="Synthesizer Generality (In-Domain & Held-Out Multi-Domain)",
        hypothesis="A unified particle/entity-graph synthesizer keeps held-out rollout error within a small factor of hand-built scenes and below a no-simulation baseline.",
        verdict=verdict,
        verdict_rationale=rationale,
        backend_used=reasoner.backend_name,
        metrics=metrics_out,
        series={"per_sample": rows},
    )

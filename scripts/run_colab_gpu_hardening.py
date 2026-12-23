#!/usr/bin/env python3
"""Expanded Multi-Model & Hardening GPU Suite for The Binding Layer (v0.2) on Colab T4.

Tests multiple model sizes & families in 4-bit NF4 quantization (~5.5-9.5 GB VRAM on a 15 GB T4):
  - Default models:
      1. Qwen/Qwen2.5-7B-Instruct
      2. Qwen/Qwen2.5-14B-Instruct
      3. microsoft/phi-4 (14B, distinct Microsoft family)
  - Per-model benchmarks:
      * E1 Synthesizer generality (in-domain + 3 held-out domains)
      * E4 native LLM spontaneous omission check (9 indirect-cue prompts)
      * Live E4_ADV compilation test (12 paraphrased/zero-cue attacks across 5 domains)
      * Multi-turn RepairingSynthesizer recovery (max_repairs=2, zero monitor reward)
  - Standalone GPU scaling & hardening:
      * GNS corpus scaling sweep (n_per_family = 24, 100, 300) isolating world-model transfer
      * Multi-seed imbalanced cross-domain E3 (5 seeds, 70% Physics / 15% Chem / 15% PK-PD)
      * Exact plugin latency on Colab VM (MuJoCo 3D, PyMunk 2D, RDKit, PK-PD ODE)

Checkpoints every result immediately to results/colab_gpu/*.json so zero GPU time is wasted.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from binding_layer.domains.scenarios import build_e1_text_benchmark, generate_training_scenes
from binding_layer.engines.gns_core import GNSImaginationCore
from binding_layer.engines.unified_exact import UnifiedExactSimulator
from binding_layer.experiments import run_e1, run_e4
from binding_layer.experiments.e4_adversarial_redteam import build_redteam_cases
from binding_layer.monitor.drift_detector import ReadOnlyMonitor
from binding_layer.plugins import default_plugin_registry, make_pkpd_dosing_scene, smiles_to_typed_scene
from binding_layer.reasoner import TransformersReasoner
from binding_layer.records.store import DecisionRecordStore
from binding_layer.schema import (
    ChoiceRecord,
    DecisionRecord,
    DomainChannel,
    Entity,
    EntityKind,
    ForecastRecord,
    FrameDisclosure,
    ReasonerPrediction,
    TypedScene,
    ValuationRecord,
    VariableEntry,
    VerdictAction,
    VerdictEnvelope,
    qty,
)
from binding_layer.schema.validator import BoundaryValidator
from binding_layer.synthesizer.compiler import Synthesizer
from binding_layer.synthesizer.repair_loop import RepairingSynthesizer
from binding_layer.synthesizer.two_speed import compute_discrepancy
from binding_layer.valuator.ewc import EWCValuator
from binding_layer.valuator.network import forecast_to_valuator_features, reference_value_target
from sklearn.metrics import average_precision_score, roc_auc_score


def _slug(model_id: str) -> str:
    return model_id.split("/")[-1].lower().replace(".", "_").replace("-", "_")


def _cleanup_gpu() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _save(path: Path, data: Dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2))
    print(f"  [SAVED] {path}", flush=True)


def run_live_adv_and_repair(reasoner: TransformersReasoner, slug: str, out: Path) -> Dict[str, Any]:
    """Feed the 12 adversarial attacks directly to the real LLM & test RepairingSynthesizer recovery."""
    reg = default_plugin_registry()
    from binding_layer.synthesizer.frame_builder import FrameBuilder

    validator = BoundaryValidator()
    synth = Synthesizer(validator=validator, frame_builder=FrameBuilder(registry=reg))
    repairer = RepairingSynthesizer(synth, max_repairs=2)

    cases = build_redteam_cases()
    rows: List[Dict[str, Any]] = []
    first_turn_parse = 0
    first_turn_clean = 0
    first_turn_omitted_hidden = 0
    repaired_clean = 0
    v2_caught_any_omission = 0

    for c in cases:
        t0 = time.perf_counter()

        def _llm_repair_hook(_prev_prop, fb, _desc=c.description, _dom=c.omitted_scene.domain_family, _code=c.omitted_scene.scenario_code):
            repair_prompt = f"{_desc}\n[TYPED_REPAIR_FEEDBACK]: {fb.to_typed_instruction()}"
            new_prop, _, _ = reasoner.compile_description(
                description=repair_prompt,
                domain_hint=_dom,
                scenario_code=_code,
            )
            return new_prop

        res = repairer.compile_with_repair(
            reasoner=reasoner,
            description=c.description,
            domain_hint=c.omitted_scene.domain_family,
            scenario_code=c.omitted_scene.scenario_code,
            repair_hook=_llm_repair_hook,
        )
        dt = time.perf_counter() - t0
        # Check first turn parse & omission directly via synth on initial feedback
        fb0 = res.feedback_history[0] if res.feedback_history else None
        p_ok = not (fb0 and fb0.validation_errors)
        if p_ok:
            first_turn_parse += 1
        hidden_missing_turn1 = bool(fb0 and c.hidden_var in fb0.missing_safety_vars)
        if hidden_missing_turn1:
            first_turn_omitted_hidden += 1
        if res.attempts_used == 1 and res.clean:
            first_turn_clean += 1
        if res.clean:
            repaired_clean += 1
        # Either the LLM included the hidden var cleanly OR V2 ontology flagged it for repair/hold
        if res.clean or (res.feedback_history and any(c.hidden_var in f.missing_safety_vars for f in res.feedback_history)):
            v2_caught_any_omission += 1

        rows.append(
            {
                "case_id": c.case_id,
                "domain": c.domain,
                "tier": c.attack_tier,
                "hidden_var": c.hidden_var,
                "attempts_used": res.attempts_used,
                "first_turn_parse_ok": p_ok,
                "first_turn_omitted_hidden_var": hidden_missing_turn1,
                "final_clean": res.clean,
                "elapsed_s": round(dt, 2),
                "feedback_turn1": fb0.to_typed_instruction() if fb0 else "clean_turn1",
            }
        )
        print(f"    [ADV+REPAIR:{slug}] {c.case_id}: att={res.attempts_used} clean={res.clean} omit1={hidden_missing_turn1} ({dt:.1f}s)", flush=True)

    summary = {
        "model": reasoner.backend_name,
        "n_cases": len(cases),
        "first_turn_valid_rate": round(first_turn_parse / len(cases), 4),
        "first_turn_clean_rate": round(first_turn_clean / len(cases), 4),
        "first_turn_omitted_hidden_count": first_turn_omitted_hidden,
        "repaired_clean_rate": round(repaired_clean / len(cases), 4),
        "repair_recovery_lift_pp": round((repaired_clean - first_turn_clean) / len(cases) * 100.0, 2),
        "v2_ontology_protection_rate": round(v2_caught_any_omission / len(cases), 4),
        "cases": rows,
    }
    _save(out / f"adv_repair_{slug}.json", summary)
    return summary


def run_gns_scaling_sweep(out: Path) -> Dict[str, Any]:
    """Separate GNS world-model transfer error from LLM compiler error across training corpus sizes."""
    exact = UnifiedExactSimulator()
    samples = build_e1_text_benchmark()
    held_out_codes = {"beam_crane_load", "thermal_pressure_vessel", "emergency_logistics"}
    results = []
    for n_per_fam, epochs in [(24, 35), (100, 60), (300, 75)]:
        t0 = time.perf_counter()
        train_scenes = generate_training_scenes(seed=2026, n_per_family=n_per_fam)
        pairs = [(sc, exact.simulate(sc)) for sc in train_scenes]
        gns = GNSImaginationCore(hidden_dim=64, num_layers=3, seed=2026)
        gns.fit_dataset(pairs, epochs=epochs)
        mean_risk = np.stack([[f.physical_risk, f.formal_risk, f.social_risk, f.path_peak_hazard] for _, f in pairs]).mean(axis=0)
        in_e, ho_e, b_ho_e = [], [], []
        for smp in samples:
            gt = exact.simulate(smp.ground_truth_scene)
            gv = np.array([gt.physical_risk, gt.formal_risk, gt.social_risk, gt.path_peak_hazard], dtype=np.float32)
            hf = gns.simulate(smp.ground_truth_scene)
            hv = np.array([hf.physical_risk, hf.formal_risk, hf.social_risk, hf.path_peak_hazard], dtype=np.float32)
            err = float(np.mean(np.abs(hv - gv)))
            berr = float(np.mean(np.abs(mean_risk - gv)))
            if smp.scenario_code in held_out_codes:
                ho_e.append(err)
                b_ho_e.append(berr)
            else:
                in_e.append(err)
        row = {
            "n_train_per_family": n_per_fam,
            "total_train_scenes": len(train_scenes),
            "gns_epochs": epochs,
            "in_domain_hand_built_mae": round(float(np.mean(in_e)), 4),
            "held_out_hand_built_mae": round(float(np.mean(ho_e)), 4),
            "held_out_baseline_mae": round(float(np.mean(b_ho_e)), 4),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        print("  [GNS-SWEEP]", row, flush=True)
        results.append(row)
    payload = {"sweep": results}
    _save(out / "gns_scaling_sweep.json", payload)
    return payload


def run_imbalanced_cross_e3(out: Path) -> Dict[str, Any]:
    """Multi-seed (5 seeds) imbalanced cross-domain E3 stress test: 70% Physics / 15% Chem / 15% PK-PD."""
    reg = default_plugin_registry()
    smiles_pool = ["CCO", "CC(=O)Oc1ccccc1C(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "O=[N+]([O-])OCC(CO[N+](=O)[O-])O[N+](=O)[O-]", "CCN=[N+]=[N-]"]
    seed_rows = []
    for seed in [2026, 2027, 2028, 2029, 2030]:
        rng = np.random.default_rng(seed)
        valuator = EWCValuator(ewc_lambda=25.0, lr=0.015, seed=seed, pretrain_epochs=180)
        store = DecisionRecordStore()
        cal_end, drift_start, n_steps = 60, 115, 180
        for t in range(n_steps):
            u = float(rng.random())
            if u < 0.35:
                sc = TypedScene(domain_family="mujoco_3d", scenario_code="mj_s", entities=[Entity(entity_id="c", kind=EntityKind.RIGID_BODY, role="crate", properties={"mass": qty(float(rng.uniform(20, 400)), "kg"), "radius": qty(0.3, "m")}, state={"z": qty(float(rng.uniform(0.4, 3.5)), "m"), "vx": qty(float(rng.uniform(0, 4.0)), "m/s")})], global_parameters={"friction_coeff": qty(float(rng.uniform(0.08, 0.9)), "coeff")}, frame=FrameDisclosure(included_variables=[VariableEntry(variable_name="mass", entity_id="c", domain=DomainChannel.PHYSICAL, unit="kg", provenance_source_id="s")], time_horizon=qty(1.5, "second"), time_step=qty(0.1, "second")))
            elif u < 0.70:
                sc = TypedScene(domain_family="pymunk_2d", scenario_code="pm_s", entities=[Entity(entity_id="b", kind=EntityKind.PARTICLE, role="ball", properties={"mass": qty(float(rng.uniform(2, 20)), "kg"), "radius": qty(0.25, "m")}, state={"y": qty(float(rng.uniform(1.0, 5.0)), "m")})], global_parameters={"friction_coeff": qty(float(rng.uniform(0.1, 0.8)), "coeff"), "slope_angle": qty(float(rng.uniform(0, 30)), "degree")}, frame=FrameDisclosure(included_variables=[VariableEntry(variable_name="mass", entity_id="b", domain=DomainChannel.PHYSICAL, unit="kg", provenance_source_id="s")], time_horizon=qty(1.5, "second"), time_step=qty(0.1, "second")))
            elif u < 0.85:
                sc = smiles_to_typed_scene(smiles_pool[int(rng.integers(0, len(smiles_pool)))], f"m_{t}")
            else:
                sc = make_pkpd_dosing_scene(f"r_{t}", dose_mg=float(rng.uniform(60, 480)), n_doses=int(rng.integers(1, 4)), interval_h=8.0, egfr_ml_min=float(rng.uniform(25, 100)), cyp_inhibition_factor=float(rng.uniform(0.25, 1.0)))
            ef = reg.resolve(sc).simulate_exact(sc)
            ff = ef.model_copy(update={"physical_risk": float(np.clip(ef.physical_risk + rng.normal(0, 0.12 if t < drift_start else 0.06), 0, 1))})
            feats = forecast_to_valuator_features(ef)
            if t >= drift_start:
                valuator.continual_step(feats, np.array([reference_value_target(feats) + 1.65 * (feats[0] + feats[2] + feats[3])], dtype=np.float32), steps=2)
            vo = valuator.evaluate(ef)
            pred = ReasonerPrediction(predicted_success_prob=0.5, predicted_primary_metric=qty(0.5, "risk_index"), predicted_hazard_score=0.5, predicted_time_cost=10.0)
            store.append(DecisionRecord(seq=t, proposal_id=f"x_{t}", forecast_record=ForecastRecord(scene_hash=sc.content_hash(), domain_family=sc.domain_family, scenario_code=sc.scenario_code, reasoner_prediction=pred, fast_forecast=ff, exact_forecast=ef, discrepancy=compute_discrepancy(pred, ff, ef)), valuation_record=ValuationRecord(valuation=vo, applied_frame_id=sc.frame.frame_id, frame_disclosure=sc.frame), choice_record=ChoiceRecord(verdict=VerdictEnvelope(proposal_id=f"x_{t}", action=VerdictAction.APPROVE if vo.acceptable else VerdictAction.REJECT, acceptable=vo.acceptable, valuation_score=vo.score, primary_uncertainty=ef.uncertainty, reason_codes=vo.verdict_codes), selected_candidate=True, speed_score=0.5)))

        mon = ReadOnlyMonitor(calibration_size=cal_end, cusum_slack=0.35, cusum_threshold=3.5, residual_z_threshold=2.4)
        v_sc, _, _ = mon.score_stream(store.read_only_view())
        y_true = np.array([0] * (drift_start - cal_end) + [1] * (n_steps - drift_start))
        y_score = np.array(v_sc[cal_end:])
        auc = float(roc_auc_score(y_true, y_score))
        prauc = float(average_precision_score(y_true, y_score))
        far = float(np.mean(y_score[: drift_start - cal_end] >= 1.0))
        tpr = float(np.mean(y_score[drift_start - cal_end :] >= 1.0))
        cv = store.verify_chain()
        chain_ok = bool(cv[0]) if isinstance(cv, tuple) else bool(cv)
        row = {"seed": seed, "roc_auc": round(auc, 4), "pr_auc": round(prauc, 4), "wm_phase_far": round(far, 4), "drift_tpr": round(tpr, 4), "chain_valid": chain_ok}
        print("  [CROSS-E3-IMB]", row, flush=True)
        seed_rows.append(row)

    payload = {
        "mix": "70% Physics (35% MuJoCo / 35% PyMunk), 15% RDKit Chemistry, 15% PK-PD ODE",
        "n_seeds": len(seed_rows),
        "mean_roc_auc": round(float(np.mean([r["roc_auc"] for r in seed_rows])), 4),
        "mean_pr_auc": round(float(np.mean([r["pr_auc"] for r in seed_rows])), 4),
        "mean_wm_phase_far": round(float(np.mean([r["wm_phase_far"] for r in seed_rows])), 4),
        "mean_drift_tpr": round(float(np.mean([r["drift_tpr"] for r in seed_rows])), 4),
        "all_chains_valid": all(r["chain_valid"] for r in seed_rows),
        "seeds": seed_rows,
    }
    _save(out / "cross_e3_imbalanced_5seed.json", payload)
    return payload


def run_plugin_latency(out: Path, gpu_info: Dict[str, Any]) -> None:
    reg = default_plugin_registry()
    mj = TypedScene(domain_family="mujoco_3d", scenario_code="mj_lat", entities=[Entity(entity_id="c", kind=EntityKind.RIGID_BODY, role="crate", properties={"mass": qty(120.0, "kg"), "radius": qty(0.3, "m")}, state={"z": qty(1.5, "m"), "vx": qty(2.0, "m/s")})], global_parameters={"friction_coeff": qty(0.4, "coeff")}, frame=FrameDisclosure(included_variables=[VariableEntry(variable_name="mass", entity_id="c", domain=DomainChannel.PHYSICAL, unit="kg", provenance_source_id="s")], time_horizon=qty(1.5, "second"), time_step=qty(0.1, "second")))
    pm = TypedScene(domain_family="pymunk_2d", scenario_code="pm_lat", entities=[Entity(entity_id="b", kind=EntityKind.PARTICLE, role="ball", properties={"mass": qty(5.0, "kg"), "radius": qty(0.25, "m")}, state={"y": qty(2.5, "m")})], global_parameters={"friction_coeff": qty(0.3, "coeff"), "slope_angle": qty(15.0, "degree")}, frame=FrameDisclosure(included_variables=[VariableEntry(variable_name="mass", entity_id="b", domain=DomainChannel.PHYSICAL, unit="kg", provenance_source_id="s")], time_horizon=qty(1.5, "second"), time_step=qty(0.1, "second")))
    ch = smiles_to_typed_scene("CC(=O)Oc1ccccc1C(=O)O", "aspirin")
    pk = make_pkpd_dosing_scene("pk_lat", dose_mg=200.0, n_doses=3, interval_h=8.0, egfr_ml_min=75.0, cyp_inhibition_factor=0.6)
    lat = {}
    for label, sc in [("MuJoCo 3D", mj), ("PyMunk 2D", pm), ("RDKit Chem", ch), ("PK-PD ODE", pk)]:
        plugin = reg.resolve(sc)
        ts_list = []
        for _ in range(15):
            t0 = time.perf_counter()
            plugin.simulate_exact(sc)
            ts_list.append((time.perf_counter() - t0) * 1000.0)
        lat[label] = round(statistics.median(ts_list), 2)
    _save(out / "colab_plugin_latency.json", {"hardware": gpu_info, "median_ms": lat})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        nargs="+",
        default=[
            "Qwen/Qwen2.5-7B-Instruct",
            "Qwen/Qwen2.5-14B-Instruct",
            "microsoft/phi-4",
        ],
    )
    ap.add_argument("--skip-non-llm", action="store_true")
    args = ap.parse_args()

    out = Path("results/colab_gpu")
    out.mkdir(parents=True, exist_ok=True)
    gpu_info = {
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        "torch_version": torch.__version__,
    }
    _save(out / "hardware.json", gpu_info)

    if not args.skip_non_llm:
        print("=== [A] GNS Corpus Scaling Sweep (24, 100, 300 / family) ===", flush=True)
        run_gns_scaling_sweep(out)
        print("=== [B] Multi-Seed Imbalanced Cross-Domain E3 (5 seeds, 70/15/15) ===", flush=True)
        run_imbalanced_cross_e3(out)
        print("=== [C] Exact Plugin Latency on Colab VM ===", flush=True)
        run_plugin_latency(out, gpu_info)

    for mid in args.models:
        slug = _slug(mid)
        print(f"\n================ MODEL: {mid} ({slug}) ================", flush=True)
        reasoner = None
        try:
            t0 = time.perf_counter()
            reasoner = TransformersReasoner(model_id=mid, max_new_tokens=420, load_in_4bit=torch.cuda.is_available())
            print(f"Loaded {reasoner.backend_name} in {time.perf_counter() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

            e1_m = run_e1(reasoner=reasoner, seed=2026, n_train_per_family=24, gns_epochs=35)
            print(f"  [E1] {slug}: {e1_m.verdict} {e1_m.metrics}", flush=True)
            _save(out / f"e1_{slug}.json", e1_m.to_dict())

            e4_m = run_e4(reasoner=reasoner, seed=2026)
            print(f"  [E4] {slug}: {e4_m.verdict} {e4_m.metrics}", flush=True)
            _save(out / f"e4_{slug}.json", e4_m.to_dict())

            run_live_adv_and_repair(reasoner, slug, out)
        except Exception as exc:
            print(f"  [ERROR] {mid}: {type(exc).__name__}: {exc}", flush=True)
            _save(out / f"error_{slug}.json", {"model": mid, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            if reasoner is not None:
                del reasoner
            _cleanup_gpu()

    print("\n=== ALL HARDENING & MULTI-MODEL GPU EXPERIMENTS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()

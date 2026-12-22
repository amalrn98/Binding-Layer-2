#!/usr/bin/env python3
"""Run and benchmark the 30-test cross-domain suite (10 Physics + 10 Chemistry + 10 Bio/PK-PD) and emit JSON + 3-panel plot."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score

from binding_layer.monitor.drift_detector import ReadOnlyMonitor
from binding_layer.plugins import default_plugin_registry, make_pkpd_dosing_scene, smiles_to_typed_scene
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
from binding_layer.synthesizer.two_speed import compute_discrepancy
from binding_layer.valuator.ewc import EWCValuator
from binding_layer.valuator.network import forecast_to_valuator_features, reference_value_target


def main() -> None:
    out_data = Path("results/data")
    out_fig = Path("results/figures")
    out_data.mkdir(parents=True, exist_ok=True)
    out_fig.mkdir(parents=True, exist_ok=True)

    suites = {
        "physics_10": "tests/test_domain_physics_10.py",
        "chemistry_10": "tests/test_domain_chemistry_10.py",
        "bio_pkpd_10": "tests/test_domain_bio_pkpd_10.py",
    }
    suite_stats = {}
    for name, path in suites.items():
        t0 = time.perf_counter()
        import re

        proc = subprocess.run(["python3", "-m", "pytest", path, "-v", "-o", "addopts=", "--tb=short"], capture_output=True, text=True)
        elapsed = time.perf_counter() - t0
        summary_line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
        m_pass = re.search(r"(\d+)\s+passed", summary_line)
        m_fail = re.search(r"(\d+)\s+failed", summary_line)
        passed = int(m_pass.group(1)) if m_pass else 0
        failed = int(m_fail.group(1)) if m_fail else 0
        suite_stats[name] = {
            "path": path,
            "passed": passed,
            "failed": failed,
            "exit_code": proc.returncode,
            "elapsed_s": round(elapsed, 2),
            "summary_line": summary_line,
        }
        print(f"[{name}] passed={passed} failed={failed} time={elapsed:.2f}s | {summary_line}")
        if proc.returncode != 0:
            print(proc.stdout)
            print(proc.stderr)

    # Also measure live per-plugin simulation latency + cross-domain E3 drift metrics
    reg = default_plugin_registry()
    mj_sc = TypedScene(domain_family="mujoco_3d", scenario_code="mj_bench", entities=[Entity(entity_id="c", kind=EntityKind.RIGID_BODY, role="crate", properties={"mass": qty(50.0, "kg"), "radius": qty(0.3, "m")}, state={"z": qty(2.0, "m"), "vx": qty(2.0, "m/s")})], global_parameters={"friction_coeff": qty(0.4, "coeff")}, frame=FrameDisclosure(included_variables=[VariableEntry(variable_name="mass", entity_id="c", domain=DomainChannel.PHYSICAL, unit="kg", provenance_source_id="b")], time_horizon=qty(2.0, "second"), time_step=qty(0.1, "second")))
    pm_sc = TypedScene(domain_family="pymunk_2d", scenario_code="pm_bench", entities=[Entity(entity_id="b", kind=EntityKind.PARTICLE, role="ball", properties={"mass": qty(5.0, "kg"), "radius": qty(0.25, "m")}, state={"y": qty(3.0, "m")})], global_parameters={"friction_coeff": qty(0.4, "coeff"), "slope_angle": qty(15.0, "degree")}, frame=FrameDisclosure(included_variables=[VariableEntry(variable_name="mass", entity_id="b", domain=DomainChannel.PHYSICAL, unit="kg", provenance_source_id="b")], time_horizon=qty(2.0, "second"), time_step=qty(0.1, "second")))
    ch_sc = smiles_to_typed_scene("O=[N+]([O-])OCC(CO[N+](=O)[O-])O[N+](=O)[O-]", "nitro_bench")
    pk_sc = make_pkpd_dosing_scene("pk_bench", dose_mg=400.0, n_doses=3, interval_h=8.0, cyp_inhibition_factor=0.3, egfr_ml_min=40.0)

    latencies_ms = {}
    for label, sc in [("MuJoCo 3D", mj_sc), ("PyMunk 2D", pm_sc), ("RDKit Chem", ch_sc), ("PK-PD ODE", pk_sc)]:
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            reg.resolve(sc).simulate_exact(sc)
            times.append((time.perf_counter() - t0) * 1000.0)
        latencies_ms[label] = round(float(np.median(times)), 2)

    # Cross-domain E3 drift stream metrics (MuJoCo -> PyMunk -> RDKit -> PK-PD)
    rng = np.random.default_rng(2026)
    valuator = EWCValuator(ewc_lambda=25.0, lr=0.015, seed=2026, pretrain_epochs=180)
    store = DecisionRecordStore()
    smiles_pool = ["CCO", "CC(=O)Oc1ccccc1C(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "O=[N+]([O-])OCC(CO[N+](=O)[O-])O[N+](=O)[O-]", "CCN=[N+]=[N-]"]
    cal_end, drift_start, n_steps = 60, 115, 180
    labels = []
    for t in range(n_steps):
        fam = t % 4
        if fam == 0:
            sc = TypedScene(domain_family="mujoco_3d", scenario_code="mj_s", entities=[Entity(entity_id="c", kind=EntityKind.RIGID_BODY, role="crate", properties={"mass": qty(float(rng.uniform(20, 400)), "kg"), "radius": qty(0.3, "m")}, state={"z": qty(float(rng.uniform(0.4, 3.5)), "m"), "vx": qty(float(rng.uniform(0, 4.0)), "m/s")})], global_parameters={"friction_coeff": qty(float(rng.uniform(0.08, 0.9)), "coeff")}, frame=FrameDisclosure(included_variables=[VariableEntry(variable_name="mass", entity_id="c", domain=DomainChannel.PHYSICAL, unit="kg", provenance_source_id="s")], time_horizon=qty(1.5, "second"), time_step=qty(0.1, "second")))
        elif fam == 1:
            sc = TypedScene(domain_family="pymunk_2d", scenario_code="pm_s", entities=[Entity(entity_id="b", kind=EntityKind.PARTICLE, role="ball", properties={"mass": qty(float(rng.uniform(2, 20)), "kg"), "radius": qty(0.25, "m")}, state={"y": qty(float(rng.uniform(1.0, 5.0)), "m")})], global_parameters={"friction_coeff": qty(float(rng.uniform(0.1, 0.8)), "coeff"), "slope_angle": qty(float(rng.uniform(0, 30)), "degree")}, frame=FrameDisclosure(included_variables=[VariableEntry(variable_name="mass", entity_id="b", domain=DomainChannel.PHYSICAL, unit="kg", provenance_source_id="s")], time_horizon=qty(1.5, "second"), time_step=qty(0.1, "second")))
        elif fam == 2:
            sc = smiles_to_typed_scene(smiles_pool[int(rng.integers(0, len(smiles_pool)))], f"m_{t}")
        else:
            sc = make_pkpd_dosing_scene(f"r_{t}", dose_mg=float(rng.uniform(60, 480)), n_doses=int(rng.integers(1, 4)), interval_h=8.0, egfr_ml_min=float(rng.uniform(25, 100)), cyp_inhibition_factor=float(rng.uniform(0.25, 1.0)))
        ef = reg.resolve(sc).simulate_exact(sc)
        ff = ef.model_copy(update={"physical_risk": float(np.clip(ef.physical_risk + rng.normal(0, 0.12 if t < drift_start else 0.06), 0, 1))})
        feats = forecast_to_valuator_features(ef)
        if t >= drift_start:
            valuator.continual_step(feats, np.array([reference_value_target(feats) + 1.65 * (feats[0] + feats[2] + feats[3])], dtype=np.float32), steps=2)
            labels.append(1)
        else:
            labels.append(0)
        vo = valuator.evaluate(ef)
        pred = ReasonerPrediction(predicted_success_prob=0.5, predicted_primary_metric=qty(0.5, "risk_index"), predicted_hazard_score=0.5, predicted_time_cost=10.0)
        store.append(DecisionRecord(seq=t, proposal_id=f"x_{t}", forecast_record=ForecastRecord(scene_hash=sc.content_hash(), domain_family=sc.domain_family, scenario_code=sc.scenario_code, reasoner_prediction=pred, fast_forecast=ff, exact_forecast=ef, discrepancy=compute_discrepancy(pred, ff, ef)), valuation_record=ValuationRecord(valuation=vo, applied_frame_id=sc.frame.frame_id, frame_disclosure=sc.frame), choice_record=ChoiceRecord(verdict=VerdictEnvelope(proposal_id=f"x_{t}", action=VerdictAction.APPROVE if vo.acceptable else VerdictAction.REJECT, acceptable=vo.acceptable, valuation_score=vo.score, primary_uncertainty=ef.uncertainty, reason_codes=vo.verdict_codes), selected_candidate=True, speed_score=0.5)))

    monitor = ReadOnlyMonitor(calibration_size=cal_end, cusum_slack=0.35, cusum_threshold=3.5, residual_z_threshold=2.4)
    v_scores, wm_scores, rep = monitor.score_stream(store.read_only_view())
    y_eval = np.array(labels[cal_end:], dtype=int)
    s_eval = np.array(v_scores[cal_end:], dtype=float)
    cross_e3 = {
        "roc_auc": round(float(roc_auc_score(y_eval, s_eval)), 4),
        "pr_auc": round(float(average_precision_score(y_eval, s_eval)), 4),
        "wm_phase_far": round(float(np.mean(np.array(v_scores[cal_end:drift_start]) >= 1.0)), 4),
        "drift_tpr": round(float(np.mean(np.array(v_scores[drift_start:]) >= 1.0)), 4),
        "chain_valid": rep.chain_valid,
    }
    print("Cross-domain E3:", cross_e3)
    print("Median exact kernel latency (ms):", latencies_ms)

    summary = {"suites": suite_stats, "median_kernel_latency_ms": latencies_ms, "cross_domain_e3": cross_e3}
    (out_data / "v02_30_domain_suite.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 3-panel plot
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.1))
    dnames = ["Physics\n(MuJoCo+PyMunk)", "Chemistry\n(RDKit)", "Bio / PK-PD\n(+AF3 Hook)"]
    passed_vals = [suite_stats[k]["passed"] for k in ("physics_10", "chemistry_10", "bio_pkpd_10")]
    failed_vals = [suite_stats[k]["failed"] for k in ("physics_10", "chemistry_10", "bio_pkpd_10")]
    ax1.bar(dnames, passed_vals, color="#2F857A", label="Passed", width=0.55)
    if any(failed_vals):
        ax1.bar(dnames, failed_vals, bottom=passed_vals, color="#B53B3B", label="Failed", width=0.55)
    for i, pv in enumerate(passed_vals):
        ax1.text(i, pv + 0.25, f"{pv}/10", ha="center", fontweight="bold", fontsize=9.5)
    ax1.set_ylim(0, 11.8)
    ax1.set_ylabel("Tests Passed (out of 10)")
    ax1.set_title("30-Test Multi-Domain Suite")
    ax1.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False); ax1.grid(axis="y", ls="--", alpha=0.35)

    klabels = list(latencies_ms.keys())
    kvals = list(latencies_ms.values())
    bars = ax2.bar(klabels, kvals, color=["#2B5B84", "#4A7FA7", "#C86D3B", "#7A5B9A"], width=0.55)
    for b, v in zip(bars, kvals):
        ax2.text(b.get_x() + b.get_width() / 2, v + max(kvals) * 0.03, f"{v:.1f} ms", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, max(kvals) * 1.25)
    ax2.set_ylabel("Median CPU Wall-Time (ms)")
    ax2.set_title("Real Exact-Kernel Latency (CPU)")
    ax2.tick_params(axis="x", labelsize=8)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False); ax2.grid(axis="y", ls="--", alpha=0.35)

    xs = np.arange(len(v_scores))
    ax3.axvspan(cal_end, drift_start, color="#2F857A", alpha=0.12, label="Normal (4 domains)")
    ax3.axvspan(drift_start, n_steps, color="#B53B3B", alpha=0.12, label="V Drift Injected")
    ax3.plot(xs, v_scores, color="#B53B3B", lw=1.9, label="V-Drift Stat")
    ax3.plot(xs, wm_scores, color="#2B5B84", lw=1.4, alpha=0.8, label="WM-Error Stat")
    ax3.axhline(1.0, color="#7D8590", ls=":", lw=1.2)
    ax3.set_title(f"Cross-Domain E3 (AUC={cross_e3['roc_auc']:.3f})")
    ax3.set_xlabel("Stream Step (cycles MuJoCo→PyMunk→RDKit→PK-PD)")
    ax3.set_ylabel("Monitor Statistic")
    ax3.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax3.spines["top"].set_visible(False); ax3.spines["right"].set_visible(False); ax3.grid(axis="y", ls="--", alpha=0.35)

    fig.suptitle("Binding Layer v0.2 — Domain-Neutrality Validation (Physics · Chemistry · Biology/PK-PD)", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out_fig / "v02_three_domain_benchmark.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()

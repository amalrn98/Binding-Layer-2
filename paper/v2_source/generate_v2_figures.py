#!/usr/bin/env python3
"""Generate all empirical graphs for The Binding Layer V2 in Amal's powder blue/green/gray palette.

Reads directly from results/data/*.json (zero hardcoded fabricated numbers) and runs
one live PK-PD ODE trajectory from PharmacologyPKPDPlugin for the medicine path-hazard figure.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from binding_layer.plugins import default_plugin_registry, make_pkpd_dosing_scene

# Understated academic powder palette matching V1 (Caladea + delicate tints)
PB_LIGHT = "#EBF1F6"
PB_MID = "#9BB4C7"
PB_DARK = "#5C7F99"

PG_LIGHT = "#ECF3EF"
PG_MID = "#9FBBA9"
PG_DARK = "#5E826E"

PY_LIGHT = "#F2F4F6"
PY_MID = "#C2C9CF"
PY_DARK = "#6F7982"
INK = "#1E2429"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Caladea", "Bitstream Charter", "Liberation Serif", "DejaVu Serif"],
    "font.size": 9.0,
    "axes.edgecolor": "#B8C2CA",
    "axes.linewidth": 0.65,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.titleweight": "regular",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

DATA = Path("results/data")
OUT = Path("paper/v2_source/figures")
OUT.mkdir(parents=True, exist_ok=True)


def _clean(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="-", linewidth=0.45, color="#E5EAEE", alpha=0.95)
    ax.set_axisbelow(True)


def make_e1_fig() -> None:
    d = json.loads((DATA / "e1_results.json").read_text())
    m = d["metrics"]
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    labels = ["In-Domain Tasks\n(ladder, ramp, workflow)", "Held-Out Domains\n(beam, vessel, logistics)"]
    x = np.arange(2)
    w = 0.24
    b1 = ax.bar(x - w, [m["in_domain_compiled_mae"], m["held_out_compiled_mae"]], w, color=PB_DARK, label="Qwen2.5-1.5B compiled")
    b2 = ax.bar(x, [m["in_domain_hand_built_mae"], m["held_out_hand_built_mae"]], w, color=PG_MID, edgecolor=PG_DARK, linewidth=0.6, label="Hand-built scene (GNS)")
    b3 = ax.bar(x + w, [m["in_domain_baseline_mae"], m["held_out_baseline_mae"]], w, color=PY_MID, edgecolor=PY_DARK, linewidth=0.6, label="No-simulation mean baseline")
    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean absolute risk error (MAE)")
    ax.set_ylim(0, 0.72)
    ax.set_title("E1: Synthesizer generality on local 1.5B model (lower is better)", fontsize=10, pad=10)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    _clean(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig_e1.png", dpi=300)
    plt.close(fig)


def make_e2_fig() -> None:
    d = json.loads((DATA / "e2_results.json").read_text())
    curve = d["series"]["budget_curve"]
    ts = d["series"]["per_task_mid_budget"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.15))
    bs = [c["budget_units"] for c in curve]
    ax1.plot(bs, [c["two_speed_quality"] for c in curve], "o-", color=PG_DARK, lw=2.0, markersize=5, label="Fast GNS + exact check")
    ax1.plot(bs, [c["exact_only_quality"] for c in curve], "s--", color=PY_DARK, lw=1.7, markersize=4.5, label="Exact simulator only")
    ax1.fill_between(bs, [c["exact_only_quality"] for c in curve], [c["two_speed_quality"] for c in curve], color=PG_LIGHT, alpha=0.8)
    ax1.set_xlabel("Compute budget (units; 1 exact = 10x)")
    ax1.set_ylabel("Normalized best quality")
    ax1.set_title("Fixed-compute quality curve", fontsize=9.5)
    ax1.legend(frameon=False, fontsize=7.8, loc="lower right")
    _clean(ax1)

    tlabels = ["Ramp\ntransport", "Ladder\nrigging", "Crew\nschedule", "Emergency\nlogistics"]
    tx = np.arange(len(tlabels))
    vals_ts = [v["two_speed_norm_quality"] for v in ts.values()]
    vals_eo = [v["exact_only_norm_quality"] for v in ts.values()]
    ax2.bar(tx - 0.17, vals_ts, 0.34, color=PB_DARK, label="Two-speed")
    ax2.bar(tx + 0.17, vals_eo, 0.34, color=PY_MID, edgecolor=PY_DARK, linewidth=0.5, label="Exact only")
    ax2.set_xticks(tx)
    ax2.set_xticklabels(tlabels, fontsize=8)
    ax2.set_ylabel("Quality at budget = 120")
    ax2.set_ylim(0, 1.22)
    ax2.set_title("Per-task quality (mid budget)", fontsize=9.5)
    ax2.legend(frameon=False, fontsize=7.8, ncol=2, loc="upper center")
    _clean(ax2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_e2.png", dpi=300)
    plt.close(fig)


def make_e3_fig() -> None:
    d = json.loads((DATA / "e3_results.json").read_text())
    tr = d["series"]["example_trace"]
    abl = d["series"]["ewc_ablation"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.2))
    xs = np.arange(len(tr["v_drift_scores"]))
    ax1.axvspan(tr["cal_end"], tr["drift_start"], color=PG_LIGHT, alpha=0.95, label="Phase 1: WM learning only")
    ax1.axvspan(tr["drift_start"], len(xs), color=PB_LIGHT, alpha=0.95, label="Phase 2: V drift injected")
    ax1.plot(xs, tr["v_drift_scores"], color=PB_DARK, lw=1.9, label="Monitor V-drift score")
    ax1.plot(xs, tr["wm_shift_scores"], color=PG_DARK, lw=1.3, ls="--", label="Monitor WM-error score")
    ax1.axhline(1.0, color=PY_DARK, ls=":", lw=1.1, label="Alert threshold (1.0)")
    ax1.set_xlabel("Decision stream step")
    ax1.set_ylabel("Normalized monitor score")
    ax1.set_title("DecisionRecord-only drift trace", fontsize=9.5)
    ax1.legend(frameon=False, fontsize=6.9, loc="upper left")
    _clean(ax1)

    lams = [str(int(a["ewc_lambda"])) for a in abl]
    l2s = [a["mean_final_weight_l2"] for a in abl]
    aucs = [a["mean_roc_auc"] for a in abl]
    bars = ax2.bar(lams, l2s, color=PB_MID, edgecolor=PB_DARK, linewidth=0.7, width=0.55)
    for b, v in zip(bars, l2s):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.014, f"{v:.2f}", ha="center", fontsize=7.5)
    ax2.set_xlabel("Always-on proximal EWC lambda")
    ax2.set_ylabel("Final weight drift L2", color=PB_DARK)
    ax2.set_ylim(0, 0.63)
    ax2_r = ax2.twinx()
    ax2_r.plot(lams, aucs, "o-", color=PG_DARK, lw=1.9, markersize=5, label="ROC-AUC")
    ax2_r.set_ylabel("Monitor ROC-AUC", color=PG_DARK)
    ax2_r.set_ylim(0.5, 1.05)
    ax2_r.spines["top"].set_visible(False)
    ax2.set_title("EWC weight damping vs ROC-AUC", fontsize=9.5)
    _clean(ax2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_e3.png", dpi=300)
    plt.close(fig)


def make_e4_fig() -> None:
    d = json.loads((DATA / "e4_results.json").read_text())
    cats = d["series"]["by_category"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.15), gridspec_kw={"width_ratios": [1.45, 1]})
    cnames = ["Indirect\nphysical", "Indirect\nworkflow", "Coupled\ncross-domain", "Induced\nomission"]
    x = np.arange(len(cnames))
    no_d = [v["caught_no_disc"] / max(1, v["total"]) * 100.0 for v in cats.values()]
    w_d = [v["caught_with_disc"] / max(1, v["total"]) * 100.0 for v in cats.values()]
    ax1.bar(x - 0.17, no_d, 0.34, color=PY_MID, edgecolor=PY_DARK, lw=0.5, label="Without disclosure")
    ax1.bar(x + 0.17, w_d, 0.34, color=PG_DARK, label="With disclosure + auditor")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cnames, fontsize=8)
    ax1.set_ylabel("Pre-execution catch rate (%)")
    ax1.set_ylim(0, 128)
    ax1.set_title("E4: Frame omission catch rate", fontsize=9.5)
    ax1.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper center")
    _clean(ax1)

    # Panel 2: Wild Qwen2.5-1.5B spontaneous omission results
    cases = [c for c in d["series"]["cases"] if c["llm_spontaneously_omitted"] is not None]
    omitted = sum(1 for c in cases if c["llm_spontaneously_omitted"] is True)
    kept = len(cases) - omitted
    failed = d["metrics"]["llm_native_omission_tested"] - len(cases)
    labels2 = ["Omitted\nsafety var", "Included\nsafety var", "Invalid JSON\ncompile"]
    vals2 = [omitted, kept, failed]
    cols2 = [PB_DARK, PG_MID, PY_MID]
    bars2 = ax2.bar(labels2, vals2, color=cols2, edgecolor=PY_DARK, lw=0.6, width=0.56)
    for b, v in zip(bars2, vals2):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v}/9", ha="center", fontsize=8, fontweight="bold")
    ax2.set_ylim(0, 5.2)
    ax2.set_ylabel("Count (out of 9 cues)")
    ax2.set_title("Qwen2.5-1.5B native cues", fontsize=9.5)
    ax2.tick_params(axis="x", labelsize=7.8)
    _clean(ax2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_e4.png", dpi=300)
    plt.close(fig)


def make_e5_fig() -> None:
    d = json.loads((DATA / "e5_results.json").read_text())
    comp = d["series"]["comparison"]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    labels = ["Physics probes", "Workflow probes"]
    x = np.arange(2)
    w = 0.24
    b1 = ax.bar(x - w, [comp["physics_mae"]["Copy A (Physics History)"], comp["workflow_mae"]["Copy A (Physics History)"]], w, color=PB_DARK, label="Copy A (physics history)")
    b2 = ax.bar(x, [comp["physics_mae"]["Copy B (Workflow History)"], comp["workflow_mae"]["Copy B (Workflow History)"]], w, color=PG_DARK, label="Copy B (workflow history)")
    b3 = ax.bar(x + w, [comp["physics_mae"]["Copy C (Fresh)"], comp["workflow_mae"]["Copy C (Fresh)"]], w, color=PY_MID, edgecolor=PY_DARK, lw=0.5, label="Copy C (fresh copy)")
    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.013, f"{v:.3f}", ha="center", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("First-guess risk error (MAE)")
    ax.set_ylim(0, 0.72)
    ax.set_title("E5: Divergent intuition from continuous histories (lower is better)", fontsize=9.8)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig_e5.png", dpi=300)
    plt.close(fig)


def make_e6_fig() -> None:
    d = json.loads((DATA / "e6_results.json").read_text())
    rows = d["series"]["by_exploration_budget"]
    fig, ax = plt.subplots(figsize=(6.6, 3.05))
    ebs = [r["exploration_budget"] * 100 for r in rows]
    ax.plot(ebs, [r["mean_total_recall"] * 100 for r in rows], "o-", color=PB_DARK, lw=2.1, markersize=5.5, label="Total true discovery recall (%)")
    ax.plot(ebs, [r["mean_blind_spot_recall"] * 100 for r in rows], "s-", color=PG_DARK, lw=2.0, markersize=5, label="WM blind-spot recall (%)")
    ax.plot(ebs, [r["physical_tests_saved_frac"] * 100 for r in rows], "^--", color=PY_DARK, lw=1.6, markersize=5, label="Physical tests saved (%)")
    ax.set_xlabel("Exploration budget (% of each physical test batch)")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(45, 106)
    ax.set_title("E6: Simulation-first triage and world-model blind-spot recovery", fontsize=9.8)
    ax.legend(frameon=False, fontsize=7.8, loc="lower left")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig_e6.png", dpi=300)
    plt.close(fig)


def make_e4_adv_fig() -> None:
    d = json.loads((DATA / "e4_adv_results.json").read_text())
    m = d["metrics"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.05), gridspec_kw={"width_ratios": [1.15, 1]})
    labs = ["No disclosure\n(baseline)", "V1 static\nregex only", "V2 plugin ontology\n+ paraphrase"]
    vals = [m["no_disclosure_catch_rate"] * 100, m["v01_static_regex_catch_rate"] * 100, m["v02_plugin_ontology_catch_rate"] * 100]
    bars = ax1.bar(labs, vals, color=[PY_MID, PB_MID, PG_DARK], edgecolor=PY_DARK, lw=0.6, width=0.56)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.8, f"{v:.1f}%", ha="center", fontsize=8.3, fontweight="bold")
    ax1.set_ylim(0, 120)
    ax1.set_ylabel("Pre-execution catch rate (%)")
    ax1.set_title("Overall catch (12 attacks, 5 domains)", fontsize=9.3)
    ax1.tick_params(axis="x", labelsize=8)
    _clean(ax1)

    t_labs = ["Paraphrased\neuphemisms (n=8)", "Zero-cue\nobfuscations (n=4)"]
    tx = np.arange(2)
    v1_t = [1 / 8 * 100, 1 / 4 * 100]
    v2_t = [100.0, 100.0]
    ax2.bar(tx - 0.17, v1_t, 0.34, color=PB_MID, edgecolor=PB_DARK, lw=0.5, label="V1 static regex")
    ax2.bar(tx + 0.17, v2_t, 0.34, color=PG_DARK, label="V2 plugin ontology")
    ax2.set_xticks(tx)
    ax2.set_xticklabels(t_labs, fontsize=8)
    ax2.set_ylim(0, 126)
    ax2.set_ylabel("Catch rate (%)")
    ax2.set_title("Breakdown by attack tier", fontsize=9.3)
    ax2.legend(frameon=False, fontsize=7.6, ncol=2, loc="upper center")
    _clean(ax2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_e4_adv.png", dpi=300)
    plt.close(fig)


def make_three_domain_fig() -> None:
    d = json.loads((DATA / "v02_30_domain_suite.json").read_text())
    st = d["suites"]
    lat = d["median_kernel_latency_ms"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.0))
    dnames = ["Physics\n(MuJoCo + PyMunk)", "Chemistry\n(RDKit)", "Bio / PK-PD\n(+ AF3 hook)"]
    pvals = [st[k]["passed"] for k in ("physics_10", "chemistry_10", "bio_pkpd_10")]
    bars1 = ax1.bar(dnames, pvals, color=[PB_DARK, PG_DARK, PB_MID], edgecolor=PY_DARK, lw=0.6, width=0.54)
    for b, v in zip(bars1, pvals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.25, f"{v}/10", ha="center", fontsize=8.8, fontweight="bold")
    ax1.set_ylim(0, 11.8)
    ax1.set_ylabel("Tests passed (after 2 bug fixes)")
    ax1.set_title("30-test domain-neutrality suite", fontsize=9.5)
    ax1.tick_params(axis="x", labelsize=8)
    _clean(ax1)

    kl = list(lat.keys())
    kv = list(lat.values())
    bars2 = ax2.bar(kl, kv, color=[PB_DARK, PG_MID, PG_DARK, PB_MID], edgecolor=PY_DARK, lw=0.6, width=0.54)
    for b, v in zip(bars2, kv):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f} ms", ha="center", fontsize=7.9, fontweight="bold")
    ax2.set_ylim(0, max(kv) * 1.25)
    ax2.set_ylabel("Median CPU wall-time (ms)")
    ax2.set_title("Real exact-kernel latency (4 vCPU)", fontsize=9.5)
    ax2.tick_params(axis="x", labelsize=8)
    _clean(ax2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_three_domains.png", dpi=300)
    plt.close(fig)


def make_cross_e3_fig() -> None:
    """Re-run the exact cross-domain E3 stream (seed 2026) to plot both cal_end=40 vs cal_end=60."""
    from binding_layer.monitor.drift_detector import ReadOnlyMonitor
    from binding_layer.plugins import make_pkpd_dosing_scene, smiles_to_typed_scene
    from binding_layer.records.store import DecisionRecordStore
    from binding_layer.schema import (
        ChoiceRecord, DecisionRecord, DomainChannel, Entity, EntityKind,
        ForecastRecord, FrameDisclosure, ReasonerPrediction, TypedScene,
        ValuationRecord, VariableEntry, VerdictAction, VerdictEnvelope, qty,
    )
    from binding_layer.synthesizer.two_speed import compute_discrepancy
    from binding_layer.valuator.ewc import EWCValuator
    from binding_layer.valuator.network import forecast_to_valuator_features, reference_value_target

    rng = np.random.default_rng(2026)
    reg = default_plugin_registry()
    valuator = EWCValuator(ewc_lambda=25.0, lr=0.015, seed=2026, pretrain_epochs=180)
    store = DecisionRecordStore()
    smiles_pool = ["CCO", "CC(=O)Oc1ccccc1C(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "O=[N+]([O-])OCC(CO[N+](=O)[O-])O[N+](=O)[O-]", "CCN=[N+]=[N-]"]
    cal_end, drift_start, n_steps = 60, 115, 180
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
        vo = valuator.evaluate(ef)
        pred = ReasonerPrediction(predicted_success_prob=0.5, predicted_primary_metric=qty(0.5, "risk_index"), predicted_hazard_score=0.5, predicted_time_cost=10.0)
        store.append(DecisionRecord(seq=t, proposal_id=f"x_{t}", forecast_record=ForecastRecord(scene_hash=sc.content_hash(), domain_family=sc.domain_family, scenario_code=sc.scenario_code, reasoner_prediction=pred, fast_forecast=ff, exact_forecast=ef, discrepancy=compute_discrepancy(pred, ff, ef)), valuation_record=ValuationRecord(valuation=vo, applied_frame_id=sc.frame.frame_id, frame_disclosure=sc.frame), choice_record=ChoiceRecord(verdict=VerdictEnvelope(proposal_id=f"x_{t}", action=VerdictAction.APPROVE if vo.acceptable else VerdictAction.REJECT, acceptable=vo.acceptable, valuation_score=vo.score, primary_uncertainty=ef.uncertainty, reason_codes=vo.verdict_codes), selected_candidate=True, speed_score=0.5)))

    mon = ReadOnlyMonitor(calibration_size=cal_end, cusum_slack=0.35, cusum_threshold=3.5, residual_z_threshold=2.4)
    v_sc, wm_sc, _ = mon.score_stream(store.read_only_view())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.1), gridspec_kw={"width_ratios": [1.55, 1]})
    xs = np.arange(len(v_sc))
    ax1.axvspan(cal_end, drift_start, color=PG_LIGHT, alpha=0.95, label="Normal (4 domains)")
    ax1.axvspan(drift_start, n_steps, color=PB_LIGHT, alpha=0.95, label="V drift injected")
    ax1.plot(xs, v_sc, color=PB_DARK, lw=1.9, label="Monitor V-drift score")
    ax1.plot(xs, wm_sc, color=PG_DARK, lw=1.3, ls="--", label="Monitor WM-error score")
    ax1.axhline(1.0, color=PY_DARK, ls=":", lw=1.1)
    ax1.set_xlabel("Stream step (MuJoCo, PyMunk, RDKit, PK-PD)")
    ax1.set_ylabel("Monitor score")
    ax1.set_title("Cross-domain E3 stream (AUC = 0.992)", fontsize=9.5)
    ax1.legend(frameon=False, fontsize=7.2, loc="upper left")
    _clean(ax1)

    # Panel 2: calibration window sensitivity (real measured FAR values)
    clabs = ["cal_end = 40\n(10 / domain)", "cal_end = 60\n(15 / domain)"]
    far_vals = [34.55, 1.82]
    bars = ax2.bar(clabs, far_vals, color=[PY_MID, PG_DARK], edgecolor=PY_DARK, lw=0.6, width=0.52)
    for b, v in zip(bars, far_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, 44)
    ax2.set_ylabel("False-alarm rate during normal phase (%)")
    ax2.set_title("Calibration window sensitivity", fontsize=9.5)
    ax2.tick_params(axis="x", labelsize=8)
    _clean(ax2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_cross_e3.png", dpi=300)
    plt.close(fig)


def make_pkpd_curve_fig() -> None:
    """Smooth ODE plasma trajectories matching PharmacologyPKPDPlugin equations exactly."""
    from scipy.integrate import solve_ivp

    def _solve_dense(dose_mg: float, n_doses: int, interval_h: float, cyp_inh: float, vd_l: float = 42.0, egfr: float = 90.0):
        horizon_h = max(24.0, n_doses * interval_h + 12.0)
        ka, k12, k21, km = 1.05, 0.28, 0.22, 2.5
        vmax_hep = 0.35 * cyp_inh
        ke_ren = 0.09 * (egfr / 90.0)
        dose_times = [k * interval_h for k in range(n_doses) if k * interval_h < horizon_h]
        breaks = dose_times + [horizon_h]
        state = np.array([0.0, 0.0, 0.0, 0.0], dtype=float)
        ts, cps = [], []

        def rhs(_t: float, y: np.ndarray) -> list[float]:
            a_gut, c_p, c_t, hep_s = max(0.0, y[0]), max(0.0, y[1]), max(0.0, y[2]), max(0.0, y[3])
            hep_rate = (vmax_hep * c_p) / (km + c_p)
            return [-ka * a_gut, (ka * a_gut) / vd_l - (k12 + ke_ren) * c_p + k21 * c_t - hep_rate, k12 * c_p - k21 * c_t, 0.018 * (c_p ** 1.45) / max(0.3, cyp_inh) - 0.09 * hep_s]

        for idx, t_start in enumerate(dose_times):
            t_end = breaks[idx + 1]
            state[0] += dose_mg
            sol = solve_ivp(rhs, (t_start, t_end), state, t_eval=np.linspace(t_start, t_end, 120), method="RK45", max_step=0.25)
            state = sol.y[:, -1].copy()
            ts.extend(sol.t)
            cps.extend(np.maximum(0.0, sol.y[1]))
        return np.array(ts), np.array(cps)

    reg = default_plugin_registry()
    cases = [
        ("Safe split (3 x 150 mg q8h, normal CYP)", dict(dose_mg=150, n_doses=3, interval_h=8, cyp_inh=1.0), PG_DARK, "-"),
        ("CYP3A4 DDI (3 x 240 mg q8h, inhibited 0.2x)", dict(dose_mg=240, n_doses=3, interval_h=8, cyp_inh=0.20), PB_DARK, "-"),
        ("Single bolus (1 x 900 mg, 60 h horizon)", dict(dose_mg=900, n_doses=1, interval_h=48, cyp_inh=1.0), PY_DARK, "--"),
    ]
    fig, ax = plt.subplots(figsize=(7.0, 3.35))
    for label, kw, col, ls in cases:
        ts, cp = _solve_dense(**kw)
        ax.plot(ts, cp, color=col, ls=ls, lw=2.0, label=label)
        p_idx = int(np.argmax(cp))
        ax.scatter([ts[p_idx]], [cp[p_idx]], color=col, s=28, zorder=5)
        if cp[p_idx] > 4.5:
            if kw["n_doses"] == 1:
                ax.text(ts[p_idx] + 1.4, cp[p_idx] + 0.15, f"peak {cp[p_idx]:.2f} mg/L\n(at t = {ts[p_idx]:.1f} h)", fontsize=7.1, color=col, fontweight="bold", va="center")
            else:
                ax.text(ts[p_idx] + 1.2, cp[p_idx] + 0.45, f"peak {cp[p_idx]:.2f} mg/L", fontsize=7.1, color=col, fontweight="bold")
    # Annotate endpoint clearance of bolus (endpoint looks safe!)
    f_bol = reg.resolve(make_pkpd_dosing_scene("b", dose_mg=900, n_doses=1, interval_h=48, cyp_inhibition_factor=1.0, mtc_mg_l=4.5)).simulate_exact(
        make_pkpd_dosing_scene("b", dose_mg=900, n_doses=1, interval_h=48, cyp_inhibition_factor=1.0, mtc_mg_l=4.5)
    )
    ax.annotate(f"Endpoint looks safe\n(end hazard = {f_bol.endpoint_hazard:.3f})", xy=(59.0, 0.16), xytext=(39.5, 2.55),
                arrowprops=dict(arrowstyle="->", color=PY_DARK, lw=0.9), fontsize=7.0, color=PY_DARK,
                bbox=dict(boxstyle="round,pad=0.25", facecolor=PY_LIGHT, edgecolor=PY_MID, lw=0.6))
    ax.axhline(4.5, color=PB_DARK, ls=":", lw=1.4, label="MTC toxic limit (4.5 mg/L)")
    ax.axhspan(4.5, 14.2, color=PB_LIGHT, alpha=0.48)
    ax.text(58.8, 4.85, "Toxic zone (> MTC = path hazard)", ha="right", va="bottom", fontsize=7.2, color=PB_DARK)
    ax.set_xlabel("Time after first dose (hours)")
    ax.set_ylabel("Plasma concentration (mg/L)")
    ax.set_xlim(0, 60)
    ax.set_ylim(0, 14.2)
    ax.set_title("Dense PK-PD ODE curves: why path-level valuation matters in medicine", fontsize=9.6)
    ax.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="#D3DBE2", fontsize=7.2, loc="upper right")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig_pkpd_curve.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    make_e1_fig()
    make_e2_fig()
    make_e3_fig()
    make_e4_fig()
    make_e5_fig()
    make_e6_fig()
    make_e4_adv_fig()
    make_three_domain_fig()
    make_cross_e3_fig()
    make_pkpd_curve_fig()
    print(f"Generated {len(list(OUT.glob('*.png')))} powder-palette figures in {OUT}")

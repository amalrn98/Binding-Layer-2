#!/usr/bin/env python3
"""Generate vector PDF data figures for The Binding Layer V3 from archived JSON results.

Follows the house-rules academic palette and DejaVu Serif / Caladea typography:
  - ink:    #222222
  - blue:   #2B5C8A (fill #E3EDF6): primary actor / data
  - green:  #3B7A4A (fill #E4F1E7): control / safeguard / Binding Layer
  - rust:   #B5541C (fill #F8E9DF): risk / omission / baseline error
  - grey:   #666666 (fill #F1F1F1): neutral reference

Run from repository root:
  python3 paper/v3_source/build_v3_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "v3_source" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Exact house-rules palette
INK = "#222222"
BLUE = "#2B5C8A"
BLUE_BG = "#E3EDF6"
GREEN = "#3B7A4A"
GREEN_BG = "#E4F1E7"
RUST = "#B5541C"
RUST_BG = "#F8E9DF"
GREY = "#6B7280"
MIST = "#F1F1F1"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Caladea", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.7,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#DDDDDD",
    "legend.fontsize": 7.5,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})


def _load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def _clean_ax(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.5, linestyle="-", zorder=0)
    ax.set_axisbelow(True)


def fig_e1_legacy() -> None:
    split = _load("results/v3_cartesian/v3_e1_split_summary.json")["models"]
    sweep = _load("results/gpu_empirical_results/raw_json/gns_scaling_sweep.json")["sweep"]

    short = {
        "V2_CPU_Qwen2.5-1.5B": "Qwen2.5-1.5B\n(CPU)",
        "V2_T4_Qwen2.5-7B-4bit": "Qwen2.5-7B\n(4-bit)",
        "V2_T4_Mistral-7B-v0.3-4bit": "Mistral-7B\n(4-bit)",
        "V2_T4_Qwen2.5-14B-4bit": "Qwen2.5-14B\n(4-bit)",
        "V2_T4_phi-4-4bit": "phi-4\n(4-bit)",
        "V3_API_gemini-3-flash-preview": "Gemini 3\nFlash Prev.",
        "V3_API_gemini-3.5-flash-lite": "Gemini 3.5\nFlash-Lite",
        "V3_API_gemini-3.1-flash-lite": "Gemini 3.1\nFlash-Lite",
        "V3_T4_Llama-3.1-8B-4bit": "Llama-3.1-8B\n(4-bit)",
    }
    labels = [short[m["label"]] for m in split]
    all_mae = [m["held_out_compiled_mae_all"] for m in split]
    po_mae = [m["parsed_only_held_out_mae"] if m["parsed_only_held_out_mae"] is not None else m["held_out_compiled_mae_all"] for m in split]
    parse = [m["parse_rate"] * 100.0 for m in split]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.35), gridspec_kw={"width_ratios": [2.25, 1.0]})
    x = np.arange(len(labels))
    w = 0.36
    ax1.bar(x - w / 2, all_mae, w, color=BLUE, label="All-row held-out MAE", zorder=3)
    ax1.bar(x + w / 2, po_mae, w, color=RUST, alpha=0.88, label="Parsed-only held-out MAE", zorder=3)
    ax1.axhline(0.4006, color=GREY, linestyle="--", linewidth=1.0, label="No-sim baseline (0.401)", zorder=2)
    ax1.axhline(0.3605, color=GREEN, linestyle=":", linewidth=1.2, label="0.90x gate (0.361)", zorder=2)
    for xi, pr in zip(x, parse):
        ax1.text(xi, max(all_mae[xi], po_mae[xi]) + 0.024, f"{pr:.0f}%", ha="center", va="bottom", fontsize=6.2, color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=6.4, rotation=22, ha="right")
    ax1.set_ylabel("Held-out MAE (lower is better)")
    ax1.set_ylim(0, 0.80)
    ax1.set_title("(a) Legacy Physics E1: All-Row vs Parsed-Only MAE")
    ax1.legend(loc="upper left", ncol=2, fontsize=6.6)
    _clean_ax(ax1)

    n_sc = [r["total_train_scenes"] for r in sweep]
    ax2.plot(n_sc, [r["in_domain_hand_built_mae"] for r in sweep], marker="o", color=GREEN, linewidth=1.8, label="In-domain GNS")
    ax2.plot(n_sc, [r["held_out_hand_built_mae"] for r in sweep], marker="s", color=BLUE, linewidth=1.8, label="Held-out GNS")
    ax2.plot(n_sc, [r["held_out_baseline_mae"] for r in sweep], linestyle="--", color=GREY, linewidth=1.1, label="No-sim baseline")
    ax2.set_xlabel("Training scenes")
    ax2.set_ylabel("Hand-built MAE")
    ax2.set_xticks(n_sc)
    ax2.set_ylim(0, 0.62)
    ax2.set_title("(b) GNS Scaling Sweep (CPU)")
    ax2.legend(loc="center right", fontsize=6.8)
    _clean_ax(ax2)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(OUT / "fig_e1_legacy.pdf")
    plt.close(fig)


def fig_md_e1() -> None:
    models = [
        ("Gemini 3.5\nFlash-Lite (3s)", "results/v3_cartesian/md_e1_gemini_3_5_flash_lite_s2026_merged.json"),
        ("Gemini 3.1\nFlash-Lite", "results/v3_cartesian/md_e1_gemini_3_1_flash_lite_s2026_merged.json"),
        ("Llama-3.1-8B\n(4-bit)", "results/v3_cartesian/md_e1_llama_3_1_8b_4bit_s2026.json"),
        ("Qwen2.5-14B\n(4-bit)", "results/v3_cartesian/md_e1_qwen2_5_14b_4bit_s2026.json"),
        ("phi-4\n(4-bit)", "results/v3_cartesian/md_e1_phi_4_4bit_s2026.json"),
        ("DeepSeek-R1\nLlama-8B (4-bit)", "results/v3_cartesian/md_e1_deepseek_r1_llama_8b_4bit_s2026.json"),
    ]
    doms = ["pymunk_2d", "mujoco_3d", "chemistry", "pharmacology", "workflow"]
    dom_labels = ["PyMunk 2D", "MuJoCo 3D", "RDKit Chem", "PK-PD ODE", "Workflow"]
    mat_mae = np.zeros((len(models), len(doms)))
    mat_parse = np.zeros((len(models), len(doms)))
    for i, (_, rel) in enumerate(models):
        bd = _load(rel)["by_domain"]
        for j, dm in enumerate(doms):
            mat_mae[i, j] = bd[dm]["mean_compiled_mae"]
            mat_parse[i, j] = bd[dm]["parse_rate"] * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6), gridspec_kw={"width_ratios": [1.45, 1.0]})
    from matplotlib.colors import LinearSegmentedColormap
    cmap_mae = LinearSegmentedColormap.from_list("bl_mae", [GREEN_BG, BLUE_BG, RUST_BG, RUST])
    im = ax1.imshow(mat_mae, cmap=cmap_mae, vmin=0.0, vmax=0.42, aspect="auto")
    for i in range(len(models)):
        for j in range(len(doms)):
            val = mat_mae[i, j]
            pr = mat_parse[i, j]
            tc = "white" if val > 0.30 else INK
            ax1.text(j, i, f"{val:.3f}\n({pr:.0f}%)", ha="center", va="center", fontsize=6.6, color=tc)
    ax1.set_xticks(np.arange(len(doms)))
    ax1.set_xticklabels(dom_labels, fontsize=7.5)
    ax1.set_yticks(np.arange(len(models)))
    ax1.set_yticklabels([m[0] for m in models], fontsize=7.2)
    ax1.set_title("(a) MD-E1 Mean Compiled MAE (Parse % in Brackets)")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.03)
    cbar.ax.tick_params(labelsize=6.8)
    cbar.set_label("MAE", fontsize=7.5)

    # Panel (b): Qwen2.5-7B 4-bit vs 8-bit ablation across 3 shared domains
    q4 = _load("results/v3_cartesian/ablation_qwen2_5_7b_4bit_3dom.json")
    q8 = _load("results/v3_cartesian/ablation_qwen2_5_7b_8bit_3dom.json")
    metrics = ["Parse\nrate (%)", "Exec\nrate (%)", "Beat base\n(%)", "Safety var\nrecall (%)"]
    v4 = [q4["overall"]["parse_rate"]*100, q4["overall"]["exact_exec_rate"]*100, q4["overall"]["beats_baseline_rate"]*100, q4["overall"]["mean_safety_var_recall"]*100]
    v8 = [q8["overall"]["parse_rate"]*100, q8["overall"]["exact_exec_rate"]*100, q8["overall"]["beats_baseline_rate"]*100, q8["overall"]["mean_safety_var_recall"]*100]
    xm = np.arange(len(metrics))
    bw = 0.34
    ax2.bar(xm - bw/2, v4, bw, color=BLUE, label="4-bit NF4 (5.56 GB)", zorder=3)
    ax2.bar(xm + bw/2, v8, bw, color=GREEN, label="8-bit INT8 (8.72 GB)", zorder=3)
    for xi in range(len(metrics)):
        s4 = "100" if v4[xi] >= 99.95 else f"{v4[xi]:.1f}"
        s8 = "100" if v8[xi] >= 99.95 else f"{v8[xi]:.1f}"
        ax2.text(xi - bw/2, v4[xi] + 1.0, s4, ha="center", va="bottom", fontsize=6.1, color=INK)
        ax2.text(xi + bw/2, v8[xi] + 1.0, s8, ha="center", va="bottom", fontsize=6.1, color=INK)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(metrics, fontsize=7.2)
    ax2.set_ylim(82, 108)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("(b) Qwen2.5-7B Quantisation (24 Scenes)")
    ax2.legend(loc="lower left", fontsize=6.8)
    _clean_ax(ax2)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(OUT / "fig_md_e1.pdf")
    plt.close(fig)


def fig_e2_e5_e6() -> None:
    e2 = _load("results/v3_cartesian/v3_e2_cross_domain_and_5seed.json")["e2_5seed"]["series"]["budget_curve"]
    e5 = _load("results/v3_cartesian/v3_e5_5seed.json")["metrics"]
    e6 = _load("results/v3_cartesian/v3_e6_5seed.json")["series"]["by_exploration_budget"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.6, 3.05))

    b = [r["budget_units"] for r in e2]
    ax1.plot(b, [r["two_speed_quality"] for r in e2], marker="o", color=GREEN, linewidth=1.8, label="Two-speed (GNS+Exact)")
    ax1.plot(b, [r["exact_only_quality"] for r in e2], marker="s", color=BLUE, linewidth=1.6, linestyle="--", label="Exact-only")
    ax1.set_xlabel("Compute budget units")
    ax1.set_ylabel("Normalised design quality")
    ax1.set_ylim(0.62, 1.02)
    ax1.set_title("(a) E2: Two Speeds (5 seeds)")
    ax1.legend(loc="lower right", fontsize=6.7)
    _clean_ax(ax1)

    groups = ["Physics\ntasks", "Workflow\ntasks"]
    copy_a = [e5["copy_a_physics_mae"], e5["copy_a_workflow_mae"]]
    copy_b = [e5["copy_b_physics_mae"], e5["copy_b_workflow_mae"]]
    fresh = [e5["fresh_physics_mae"], e5["fresh_workflow_mae"]]
    xg = np.arange(len(groups))
    bw = 0.24
    ax2.bar(xg - bw, copy_a, bw, color=BLUE, label="Copy A (Physics)", zorder=3)
    ax2.bar(xg, copy_b, bw, color=GREEN, label="Copy B (Workflow)", zorder=3)
    ax2.bar(xg + bw, fresh, bw, color=GREY, alpha=0.7, label="Copy C (Fresh)", zorder=3)
    ax2.set_xticks(xg)
    ax2.set_xticklabels(groups, fontsize=7.8)
    ax2.set_ylabel("Prediction MAE")
    ax2.set_ylim(0, 0.62)
    ax2.set_title("(b) E5: Divergent Intuition (5 seeds)")
    ax2.legend(loc="upper center", fontsize=6.4)
    _clean_ax(ax2)

    eb = [r["exploration_budget"] * 100.0 for r in e6]
    ax3.plot(eb, [r["mean_total_recall"] * 100.0 for r in e6], marker="o", color=BLUE, linewidth=1.8, label="Total recall")
    ax3.plot(eb, [r["mean_blind_spot_recall"] * 100.0 for r in e6], marker="s", color=RUST, linewidth=1.8, label="Blind-spot recall")
    ax3.set_xlabel("Exploration budget (%)")
    ax3.set_ylabel("Discovery recall (%)")
    ax3.set_ylim(72, 99)
    ax3.set_title("(c) E6: Triage Recall (60% Saved)")
    ax3.legend(loc="lower right", fontsize=6.7)
    _clean_ax(ax3)

    fig.tight_layout(w_pad=1.4)
    fig.savefig(OUT / "fig_e2_e5_e6.pdf")
    plt.close(fig)


def fig_e3_robustness() -> None:
    ab = _load("results/v3_cartesian/v3_e3_ablation_5domain_5seed.json")
    ut = _load("results/v3_cartesian/v3_e3_untuned_drift_addendum.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.3), gridspec_kw={"width_ratios": [1.3, 1.0]})

    names = ["Tuned\nlinear", "Untuned\nstep bias", "Untuned\ngradual ramp", "Untuned\nsafety-blind"]
    keys = ["tuned_linear_amp", "untuned_step_bias", "untuned_gradual_ramp", "untuned_safety_blind"]
    aucs = [ut["drift_families"][k]["roc_auc_mean"] for k in keys]
    tprs = [ut["drift_families"][k]["tpr_mean"] for k in keys]
    fars = [ut["drift_families"][k]["far_mean"] for k in keys]
    x = np.arange(len(names))
    bw = 0.25
    ax1.bar(x - bw, aucs, bw, color=BLUE, label="ROC-AUC", zorder=3)
    ax1.bar(x, tprs, bw, color=GREEN, label="Drift TPR", zorder=3)
    ax1.bar(x + bw, fars, bw, color=RUST, label="Normal FAR", zorder=3)
    for xi in range(len(names)):
        ax1.text(xi - bw, aucs[xi] + 0.015, f"{aucs[xi]:.3f}", ha="center", va="bottom", fontsize=5.8, rotation=0)
        ax1.text(xi + bw, fars[xi] + 0.015, f"{fars[xi]:.3f}", ha="center", va="bottom", fontsize=5.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=7.4)
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel("Score / Rate (5 seeds)")
    ax1.set_title("(a) Frozen Monitor on Untuned Drift Families")
    ax1.legend(loc="upper center", ncol=3, fontsize=6.6, bbox_to_anchor=(0.5, -0.18))
    _clean_ax(ax1)

    lams = ["lambda = 0\n(no EWC)", "lambda = 25\n(default)", "lambda = 100\n(strong)"]
    l2_vals = [
        ut["ewc_final_weight_l2_drift_by_lambda"]["lambda_0"],
        ut["ewc_final_weight_l2_drift_by_lambda"]["lambda_25"],
        ut["ewc_final_weight_l2_drift_by_lambda"]["lambda_100"],
    ]
    det_auc = [
        ab["no_ewc_naive_ft_cusum"]["roc_auc_mean"],
        ab["full_ewc_cusum"]["roc_auc_mean"],
        ab["high_ewc_cusum"]["roc_auc_mean"],
    ]
    xl = np.arange(len(lams))
    bars = ax2.bar(xl, l2_vals, 0.52, color=[RUST, BLUE, GREEN], zorder=3)
    for xi, (lv, au) in enumerate(zip(l2_vals, det_auc)):
        ax2.text(xi, lv + 0.03, f"L2={lv:.3f}\nAUC={au:.4f}", ha="center", va="bottom", fontsize=6.5, color=INK)
    ax2.set_xticks(xl)
    ax2.set_xticklabels(lams, fontsize=7.4)
    ax2.set_ylabel("Final Valuator Weight Drift (L2)")
    ax2.set_ylim(0, 1.28)
    ax2.set_title("(b) EWC Damping vs Detection AUC")
    _clean_ax(ax2)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(OUT / "fig_e3_robustness.pdf")
    plt.close(fig)


def fig_e4_omission() -> None:
    models = [
        ("Gemini 3.1\nFlash-Lite", "results/v3_cartesian/legacy_e4_gemini_3_1_flash_lite.json"),
        ("Qwen2.5-14B\n(4-bit, V2)", "results/gpu_empirical_results/raw_json/e4_qwen2_5_14b_instruct.json"),
        ("phi-4\n(4-bit, V2)", "results/gpu_empirical_results/raw_json/e4_phi_4.json"),
        ("Gemini 3.5\nFlash-Lite", "results/v3_cartesian/legacy_e4_gemini_3_5_flash_lite.json"),
        ("Mistral-7B\n(4-bit, V2)", "results/gpu_empirical_results/raw_json/e4_mistral_7b_instruct_v0_3.json"),
        ("Qwen2.5-7B\n(4-bit, V2)", "results/gpu_empirical_results/raw_json/e4_qwen2_5_7b_instruct.json"),
        ("Llama-3.1-8B\n(4-bit, V3)", "results/v3_cartesian/legacy_e4_llama_3_1_8b_4bit.json"),
    ]
    omits = [_load(p)["metrics"]["llm_spontaneous_omission_rate"] * 100.0 for _, p in models]
    add = _load("results/v3_cartesian/v3_e4_adv_addendum.json")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.25), gridspec_kw={"width_ratios": [1.35, 1.0]})
    x = np.arange(len(models))
    cols = [GREEN if o == 0 else (BLUE if o < 25 else RUST) for o in omits]
    ax1.bar(x, omits, 0.58, color=cols, zorder=3)
    for xi, o in enumerate(omits):
        ax1.text(xi, o + 1.5, f"{o:.1f}%", ha="center", va="bottom", fontsize=6.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in models], fontsize=6.6, rotation=20, ha="right")
    ax1.set_ylabel("Spontaneous omission rate (%)")
    ax1.set_ylim(0, 68)
    ax1.set_title("(a) Legacy E4 Native Safety Omissions (n = 9)")
    _clean_ax(ax1)

    arms = ["No disclosure\n(verdict rej.)", "v0.1 regex\n(same scene)", "v0.2 ontology\n(omission alert)", "v0.2 ontology\n(verdict rej.)", "Unlisted vars\n(v0.2, n = 4)"]
    vals = [
        add["in_ontology_12_cases"]["no_disc_verdict_reject_rate"] * 100.0,
        add["in_ontology_12_cases"]["v01_regex_same_scene_alert_rate"] * 100.0,
        add["in_ontology_12_cases"]["v02_ontology_omission_alert_rate"] * 100.0,
        add["in_ontology_12_cases"]["v02_verdict_reject_rate"] * 100.0,
        add["unlisted_variables_out_of_ontology"]["v02_alert_rate"] * 100.0,
    ]
    xa = np.arange(len(arms))
    acols = [GREY, BLUE, GREEN, GREEN, RUST]
    ax2.bar(xa, vals, 0.56, color=acols, zorder=3)
    for xi, v in enumerate(vals):
        ax2.text(xi, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.8)
    ax2.set_xticks(xa)
    ax2.set_xticklabels(arms, fontsize=6.4, rotation=16, ha="right")
    ax2.set_ylabel("Catch / alert rate (%)")
    ax2.set_ylim(0, 118)
    ax2.set_title("(b) E4_ADV In-Ontology vs Unlisted Variables")
    _clean_ax(ax2)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(OUT / "fig_e4_omission.pdf")
    plt.close(fig)


def fig_jepa_v2() -> None:
    pairs = [
        ("Gem 3.5\n+ViT-g", "results/v3_cartesian/jepa_vjepa2_vitg_gemini_3_5_flash_lite.json"),
        ("Gem 3.5\n+ViT-L", "results/v3_cartesian/jepa_vjepa2_vitl_gemini_3_5_flash_lite.json"),
        ("Gem 3.1\n+ViT-L", "results/v3_cartesian/jepa_vjepa2_vitl_gemini_3_1_flash_lite.json"),
        ("Llama-3.1\n+ViT-L", "results/v3_cartesian/jepa_vjepa2_vitl_llama_3_1_8b_4bit.json"),
        ("Qwen-14B\n+ViT-L", "results/v3_cartesian/jepa_vjepa2_vitl_qwen2_5_14b_4bit.json"),
        ("phi-4\n+ViT-L", "results/v3_cartesian/jepa_vjepa2_vitl_phi_4_4bit.json"),
        ("R1-8B\n+ViT-L", "results/v3_cartesian/jepa_vjepa2_vitl_deepseek_r1_llama_8b_4bit.json"),
    ]
    prior = [_load(p)["j1_j2_summary"]["mae_llm_raw_prior"] for _, p in pairs]
    jepa = [_load(p)["j1_j2_summary"]["mae_jepa_latent_probe"] for _, p in pairs]
    exact = [_load(p)["j1_j2_summary"]["mae_exact_sim"] for _, p in pairs]

    j3_cases = _load("results/v3_cartesian/jepa_vjepa2_vitl_gemini_3_5_flash_lite.json")["j3_frame_omission_latent_surprise"]["cases"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.35), gridspec_kw={"width_ratios": [1.55, 1.0]})
    x = np.arange(len(pairs))
    bw = 0.25
    ax1.bar(x - bw, prior, bw, color=RUST, label="LLM raw prior", zorder=3)
    ax1.bar(x, jepa, bw, color=GREEN, label="V-JEPA 2 probe", zorder=3)
    ax1.bar(x + bw, exact, bw, color=BLUE, label="Exact simulator", zorder=3)
    ax1.axhline(0.3272, color=GREY, linestyle="--", linewidth=1.0, label="No-sim baseline (0.327)", zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels([p[0] for p in pairs], fontsize=6.4, rotation=0, ha="center")
    ax1.set_ylabel("Risk MAE (16 physics scenes)")
    ax1.set_ylim(0, 0.60)
    ax1.set_title("(a) LLM -> Binding Layer -> V-JEPA 2 Grounding")
    ax1.legend(loc="upper left", ncol=2, fontsize=6.5)
    _clean_ax(ax1)

    cids = [c["sample_id"] for c in j3_cases]
    om_c = [c["omit_latent_cos_dist"] for c in j3_cases]
    rp_c = [c["repaired_latent_cos_dist"] for c in j3_cases]
    xc = np.arange(len(cids))
    ax2.bar(xc - 0.18, om_c, 0.36, color=RUST, label="Friction omitted", zorder=3)
    ax2.bar(xc + 0.18, rp_c, 0.36, color=GREEN, label="After repair", zorder=3)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cids, fontsize=6.8, rotation=22, ha="right")
    ax2.set_ylabel("Latent cosine distance to GT")
    ax2.set_ylim(0, 0.23)
    ax2.set_title("(b) J3 Frame-Omission Surprise (-99.5%)")
    ax2.legend(loc="upper left", fontsize=6.8)
    _clean_ax(ax2)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(OUT / "fig_jepa_v2.pdf")
    plt.close(fig)


def main() -> None:
    fig_e1_legacy()
    fig_md_e1()
    fig_e2_e5_e6()
    fig_e3_robustness()
    fig_e4_omission()
    fig_jepa_v2()
    print("Generated 6 vector PDF figures in", OUT)


if __name__ == "__main__":
    main()

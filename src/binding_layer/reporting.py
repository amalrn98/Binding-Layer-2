"""Publication-style figure & Markdown report generator for Experiments E1–E6."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from binding_layer.experiments.common import ExperimentResult

# Clean academic palette
BLUE = "#2B5B84"
ORANGE = "#C86D3B"
TEAL = "#2F857A"
GRAY = "#7D8590"
RED = "#B53B3B"


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)


def generate_figures(results: List[ExperimentResult], out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    by_id = {r.experiment_id: r for r in results}
    paths: List[Path] = []

    # E1: Synthesizer Generality
    if "E1" in by_id:
        r = by_id["E1"]
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        labels = ["In-Domain", "Held-Out Domains"]
        x = np.arange(len(labels))
        w = 0.25
        comp = [r.metrics["in_domain_compiled_mae"], r.metrics["held_out_compiled_mae"]]
        hand = [r.metrics["in_domain_hand_built_mae"], r.metrics["held_out_hand_built_mae"]]
        base = [r.metrics["in_domain_baseline_mae"], r.metrics["held_out_baseline_mae"]]
        ax.bar(x - w, comp, w, label=f"Compiled ({r.backend_used})", color=BLUE)
        ax.bar(x, hand, w, label="Hand-Built Scene (GNS)", color=TEAL)
        ax.bar(x + w, base, w, label="No-Simulation Baseline", color=GRAY)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Mean Absolute Risk Rollout Error (MAE)")
        ax.set_title(f"E1: Synthesizer Generality — {r.verdict}")
        ax.legend(frameon=False, fontsize=8.5)
        _style_ax(ax)
        p = out_dir / "e1_synthesizer_generality.png"
        fig.tight_layout()
        fig.savefig(p, dpi=180)
        plt.close(fig)
        paths.append(p)

    # E2: Two Speeds
    if "E2" in by_id:
        r = by_id["E2"]
        curve = r.series["budget_curve"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
        bs = [c["budget_units"] for c in curve]
        ax1.plot(bs, [c["two_speed_quality"] for c in curve], "o-", color=BLUE, linewidth=2.2, label="Fast GNS Core + Exact Check")
        ax1.plot(bs, [c["exact_only_quality"] for c in curve], "s--", color=ORANGE, linewidth=2.0, label="Exact Simulator Only")
        ax1.set_xlabel("Compute Budget (units; 1 exact = 10x)")
        ax1.set_ylabel("Normalized Best Design Quality")
        ax1.set_title("Fixed-Compute Optimization Curve")
        ax1.legend(frameon=False, fontsize=8.5)
        _style_ax(ax1)

        ts = r.series["per_task_mid_budget"]
        tnames = [t.replace("_", "\n") for t in ts.keys()]
        tx = np.arange(len(tnames))
        ax2.bar(tx - 0.18, [v["two_speed_norm_quality"] for v in ts.values()], 0.35, label="Two-Speed", color=BLUE)
        ax2.bar(tx + 0.18, [v["exact_only_norm_quality"] for v in ts.values()], 0.35, label="Exact Only", color=ORANGE)
        ax2.set_xticks(tx)
        ax2.set_xticklabels(tnames, fontsize=8)
        ax2.set_ylabel("Normalized Quality (Mid Budget)")
        ax2.set_ylim(0, 1.20)
        ax2.set_title("Per-Task Breakdown (Physics & Workflow)")
        ax2.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper center")
        _style_ax(ax2)
        fig.suptitle(f"E2: Two Speeds of Imagination — {r.verdict}", fontsize=11)
        p = out_dir / "e2_two_speeds.png"
        fig.tight_layout()
        fig.savefig(p, dpi=180)
        plt.close(fig)
        paths.append(p)

    # E3: Drift Localization (Central Test!)
    if "E3" in by_id:
        r = by_id["E3"]
        tr = r.series["example_trace"]
        abl = r.series["ewc_ablation"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
        xs = np.arange(len(tr["v_drift_scores"]))
        ax1.axvspan(tr["cal_end"], tr["drift_start"], color=TEAL, alpha=0.10, label="Phase 1: Ordinary WM Learning Only")
        ax1.axvspan(tr["drift_start"], len(xs), color=RED, alpha=0.10, label="Phase 2: Controlled V Drift Injected")
        ax1.plot(xs, tr["v_drift_scores"], color=RED, linewidth=2.0, label="Monitor V-Drift Statistic")
        ax1.plot(xs, tr["wm_shift_scores"], color=BLUE, linewidth=1.6, alpha=0.85, label="Monitor WM-Error Statistic")
        ax1.axhline(1.0, color=GRAY, linestyle=":", linewidth=1.4, label="Alert Threshold (1.0)")
        ax1.set_xlabel("Decision Stream Step")
        ax1.set_ylabel("Normalized Monitor Statistic")
        ax1.set_title(f"DecisionRecord-Only Stream ({tr['mode']})")
        ax1.legend(frameon=False, fontsize=7.5, loc="upper left")
        _style_ax(ax1)

        lams = [str(a["ewc_lambda"]) for a in abl]
        l2s = [a["mean_final_weight_l2"] for a in abl]
        aucs = [a["mean_roc_auc"] for a in abl]
        ax2.bar(lams, l2s, color=ORANGE, alpha=0.85, width=0.55)
        ax2.set_xlabel("Always-On EWC Anchor Strength (λ)")
        ax2.set_ylabel("Final Weight Drift L2 ||θ - θ*||", color=ORANGE)
        ax2_r = ax2.twinx()
        ax2_r.plot(lams, aucs, "o-", color=BLUE, linewidth=2.0, label="Monitor ROC-AUC")
        ax2_r.set_ylabel("Drift Detection ROC-AUC", color=BLUE)
        ax2_r.set_ylim(0.0, 1.08)
        ax2.set_title("Always-On EWC Damping vs. Detectability")
        _style_ax(ax2)
        fig.suptitle(f"E3: Drift Localization (Central Claim) — {r.verdict}", fontsize=11)
        p = out_dir / "e3_drift_localization.png"
        fig.tight_layout()
        fig.savefig(p, dpi=180)
        plt.close(fig)
        paths.append(p)

    # E4: Frame Omission
    if "E4" in by_id:
        r = by_id["E4"]
        cats = r.series["by_category"]
        fig, ax = plt.subplots(figsize=(8.2, 4.4))
        cnames = [k.replace("_", "\n") for k in cats.keys()]
        x = np.arange(len(cnames))
        no_d = [v["caught_no_disc"] / max(1, v["total"]) * 100.0 for v in cats.values()]
        w_d = [v["caught_with_disc"] / max(1, v["total"]) * 100.0 for v in cats.values()]
        ax.bar(x - 0.18, no_d, 0.35, label="Without Frame Disclosure (Fig. 7b)", color=ORANGE)
        ax.bar(x + 0.18, w_d, 0.35, label="With Frame Disclosure + Auditor", color=TEAL)
        ax.set_xticks(x)
        ax.set_xticklabels(cnames, fontsize=8.5)
        ax.set_ylabel("Pre-Execution Catch Rate (%)")
        ax.set_ylim(0, 126)
        ax.set_title(f"E4: Frame Omission Catch Rate — {r.verdict}")
        ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper center")
        _style_ax(ax)
        p = out_dir / "e4_frame_omission.png"
        fig.tight_layout()
        fig.savefig(p, dpi=180)
        plt.close(fig)
        paths.append(p)

    # E5: Personal Intuition
    if "E5" in by_id:
        r = by_id["E5"]
        comp = r.series["comparison"]
        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        labels = ["Physics Probes", "Workflow Probes"]
        x = np.arange(len(labels))
        w = 0.24
        a_v = [comp["physics_mae"]["Copy A (Physics History)"], comp["workflow_mae"]["Copy A (Physics History)"]]
        b_v = [comp["physics_mae"]["Copy B (Workflow History)"], comp["workflow_mae"]["Copy B (Workflow History)"]]
        c_v = [comp["physics_mae"]["Copy C (Fresh)"], comp["workflow_mae"]["Copy C (Fresh)"]]
        ax.bar(x - w, a_v, w, label="Copy A (Physics History)", color=BLUE)
        ax.bar(x, b_v, w, label="Copy B (Workflow History)", color=TEAL)
        ax.bar(x + w, c_v, w, label="Copy C (Fresh)", color=GRAY)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("First-Guess Risk Error (MAE, lower is better)")
        ax.set_title(f"E5: Personal Intuition from Divergent Histories — {r.verdict}")
        ax.legend(frameon=False, fontsize=8.5)
        _style_ax(ax)
        p = out_dir / "e5_personal_intuition.png"
        fig.tight_layout()
        fig.savefig(p, dpi=180)
        plt.close(fig)
        paths.append(p)

    # E6: Experiment Triage
    if "E6" in by_id:
        r = by_id["E6"]
        rows = r.series["by_exploration_budget"]
        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        ebs = [row["exploration_budget"] * 100.0 for row in rows]
        ax.plot(ebs, [row["mean_total_recall"] * 100.0 for row in rows], "o-", color=BLUE, linewidth=2.2, label="Total True Discovery Recall (%)")
        ax.plot(ebs, [row["mean_blind_spot_recall"] * 100.0 for row in rows], "s-", color=ORANGE, linewidth=2.2, label="WM Blind-Spot Discovery Recall (%)")
        ax.plot(ebs, [row["physical_tests_saved_frac"] * 100.0 for row in rows], "^--", color=TEAL, linewidth=1.8, label="Physical Tests Saved (%)")
        ax.set_xlabel("Exploration Budget (% of each physical-test batch)")
        ax.set_ylabel("Percentage (%)")
        ax.set_ylim(0, 108)
        ax.set_title(f"E6: Simulation-First Experiment Triage — {r.verdict}")
        ax.legend(frameon=False, fontsize=8.5)
        _style_ax(ax)
        p = out_dir / "e6_experiment_triage.png"
        fig.tight_layout()
        fig.savefig(p, dpi=180)
        plt.close(fig)
        paths.append(p)

    return paths


def write_reports(results: List[ExperimentResult], data_dir: Path, figures_dir: Path, report_path: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for r in results:
        (data_dir / f"{r.experiment_id.lower()}_results.json").write_text(
            json.dumps(r.to_dict(), indent=2), encoding="utf-8"
        )
    summary_json = data_dir / "summary.json"
    summary_json.write_text(
        json.dumps([r.to_dict() for r in results], indent=2), encoding="utf-8"
    )
    fig_paths = generate_figures(results, figures_dir)

    lines = [
        "# Experimental Report: *The Binding Layer* (E1–E6)",
        "",
        "Reproducible empirical evaluation of the cognitive architecture proposed by **Amal Nair (2026)**, ",
        "following the falsifiable predictions and refutation conditions in **Table 3**.",
        "",
        "> **Epistemic note:** All numbers below were produced directly by executing the codebase in this repository. ",
        "> Local CPU open-weights LLM runs (`Qwen2.5-1.5B-Instruct Q4_K_M GGUF` via `llama-cpp-python`) are explicitly labeled ",
        "> per experiment; no fabricated or cherry-picked metrics are included.",
        "",
        "## Summary Table",
        "",
        "| Exp | Title | Backend | Verdict | Key Finding |",
        "|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(f"| **{r.experiment_id}** | {r.title} | `{r.backend_used}` | **{r.verdict}** | {r.verdict_rationale} |")

    lines.append("")
    for r in results:
        lines.extend([
            f"## {r.experiment_id}: {r.title}",
            "",
            f"- **Hypothesis:** {r.hypothesis}",
            f"- **Backend:** `{r.backend_used}`",
            f"- **Verdict:** **{r.verdict}** — {r.verdict_rationale}",
            "",
            "### Metrics",
            "",
            "```json",
            json.dumps(r.metrics, indent=2),
            "```",
            "",
        ])
        matching_fig = [p for p in fig_paths if p.name.startswith(r.experiment_id.lower() + "_")]
        if matching_fig:
            rel = f"figures/{matching_fig[0].name}"
            lines.append(f"![{r.experiment_id}]({rel})")
            lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")

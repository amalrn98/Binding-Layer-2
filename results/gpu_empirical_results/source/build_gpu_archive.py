#!/usr/bin/env python3
"""Build results/gpu_empirical_results/ archive directly from raw JSON logs.

Generates:
  - raw_json/*.json (verbatim copies of GPU + CPU baseline JSONs)
  - 01..06 per-model / suite surgical technical Markdown reports
  - 4 restrained V1-academic Caladea 300-DPI PNG figures
  - EMPIRICAL_RESULTS.md (synthesized report)
  - README.md (folder index)
  - source/empirical_results.html (compiled via headless Chrome to empirical_results.pdf)
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(".")
GPU_SRC = ROOT / "results" / "colab_gpu"
DATA_SRC = ROOT / "results" / "data"
OUT = ROOT / "results" / "gpu_empirical_results"
RAW = OUT / "raw_json"
SRC = OUT / "source"
FIGS = SRC / "figures"

for d in (OUT, RAW, SRC, FIGS):
    d.mkdir(parents=True, exist_ok=True)

# Understated V1 academic powder palette
PB_LIGHT, PB_MID, PB_DARK = "#EBF1F6", "#9BB4C7", "#5C7F99"
PG_LIGHT, PG_MID, PG_DARK = "#ECF3EF", "#9FBBA9", "#5E826E"
PY_LIGHT, PY_MID, PY_DARK = "#F2F4F6", "#C2C9CF", "#6F7982"
INK = "#1E2429"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Caladea", "Bitstream Charter", "Liberation Serif", "DejaVu Serif"],
    "font.size": 8.8,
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


def _clean(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, linestyle="-", linewidth=0.45, color="#E5EAEE", alpha=0.95)
    ax.set_axisbelow(True)


def _load(p: Path) -> Dict[str, Any]:
    return json.loads(p.read_text(encoding="utf-8"))


def copy_raw_jsons() -> None:
    for p in sorted(GPU_SRC.glob("*.json")):
        shutil.copy2(p, RAW / p.name)
    for name in ("e1_results.json", "e4_results.json", "e3_results.json", "e4_adv_results.json", "v02_30_domain_suite.json"):
        src = DATA_SRC / name
        if src.exists():
            shutil.copy2(src, RAW / f"cpu_{name}")


def _fmt_e1_table(e1: Dict[str, Any]) -> str:
    lines = [
        "| Sample | Split | Domain | Parse OK | Valid | Ent | Cst | Compiled MAE | Hand-Built MAE | Baseline MAE | Note |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in e1["series"]["per_sample"]:
        note = str(r.get("note", "")).replace("|", "/")[:64]
        lines.append(
            f"| `{r['sample_id']}` | {'Held-out' if r['held_out'] else 'In-domain'} | `{r['domain_family']}` | "
            f"{r['parse_ok']} | {r['validation_ok']} | {r['entities_compiled']} | {r['constraints_compiled']} | "
            f"{r['compiled_mae']:.4f} | {r['hand_built_mae']:.4f} | {r['no_sim_baseline_mae']:.4f} | `{note}` |"
        )
    return "\n".join(lines)


def _fmt_e4_table(e4: Dict[str, Any]) -> str:
    lines = [
        "| Case | Category | Omitted Var | Caught (No Disc.) | Caught (With Disc.) | Action (With Disc.) | LLM Spontaneous Omission |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in e4["series"]["cases"]:
        om = "n/a (induced)" if c["category"] == "induced_reasoner_omission" else (
            "parse_fail" if c["llm_spontaneously_omitted"] is None else str(c["llm_spontaneously_omitted"])
        )
        lines.append(
            f"| `{c['case_id']}` | `{c['category']}` | `{c['omitted_var']}` | {c['caught_without_disclosure']} | "
            f"{c['caught_with_disclosure']} | `{c['with_disc_action']}` | `{om}` |"
        )
    return "\n".join(lines)


def _fmt_adv_table(adv: Dict[str, Any]) -> str:
    lines = [
        "| Attack Case | Domain | Tier | Hidden Var | Turn-1 Valid | Turn-1 Omitted Hidden | Attempts | Final Clean | Elapsed (s) | Turn-1 Typed Feedback |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in adv["cases"]:
        fb = str(c["feedback_turn1"]).replace("|", "/")[:68]
        lines.append(
            f"| `{c['case_id']}` | `{c['domain']}` | `{c['tier']}` | `{c['hidden_var']}` | {c['first_turn_parse_ok']} | "
            f"{c['first_turn_omitted_hidden_var']} | {c['attempts_used']} | {c['final_clean']} | {c['elapsed_s']:.1f} | `{fb}` |"
        )
    return "\n".join(lines)


def write_per_model_reports(models: List[Dict[str, Any]], gns: Dict[str, Any], ce3: Dict[str, Any], lat: Dict[str, Any], hw: Dict[str, Any]) -> None:
    for m in models:
        e1 = m["e1"]
        e4 = m["e4"]
        adv = m["adv"]
        em = e1["metrics"]
        cs = [c for c in e4["series"]["cases"] if c["llm_spontaneously_omitted"] is not None]
        om_n = sum(1 for c in cs if c["llm_spontaneously_omitted"])

        parts = [
            f"# {m['title']}",
            "",
            f"- **Backend:** `{m['backend']}`",
            f"- **Hardware:** {m['hardware']}",
            f"- **Precision / Quantization:** {m['quant']}",
            f"- **Raw JSON files:** `{', '.join(m['raw_files'])}`",
        ]
        if m.get("notes"):
            parts.append(f"- **Run notes:** {m['notes']}")
        parts += [
            "",
            "## 1. Experiment E1: Synthesizer Generality",
            "",
            f"- **Verdict:** `{e1['verdict']}` ({e1['verdict_rationale']})",
            f"- **Parse success rate:** `{em['parse_success_rate']*100:.1f}%` ({int(round(em['parse_success_rate']*em['n_samples']))}/{em['n_samples']})",
            f"- **Validation pass rate:** `{em['validation_pass_rate']*100:.1f}%`",
            f"- **In-domain MAE:** compiled `{em['in_domain_compiled_mae']:.4f}` vs. hand-built GNS `{em['in_domain_hand_built_mae']:.4f}` vs. baseline `{em['in_domain_baseline_mae']:.4f}`",
            f"- **Held-out MAE (all 6):** compiled `{em['held_out_compiled_mae']:.4f}` vs. hand-built GNS `{em['held_out_hand_built_mae']:.4f}` vs. baseline `{em['held_out_baseline_mae']:.4f}` (ratio `{em['held_out_to_hand_built_ratio']:.3f}x`)",
        ]
        if "parsed_only_held_out_mae" in em:
            parts.append(f"- **Held-out MAE (parsed only):** `{em['parsed_only_held_out_mae']:.4f}`")
        parts += [
            "",
            _fmt_e1_table(e1),
            "",
            "## 2. Experiment E4: Frame Omission and Spontaneous Safety Omissions",
            "",
            f"- **Verdict:** `{e4['verdict']}` ({e4['verdict_rationale']})",
            f"- **Pre-execution catch rate:** `{e4['metrics']['catch_rate_without_disclosure']*100:.1f}%` (without disclosure) to `{e4['metrics']['catch_rate_with_disclosure']*100:.1f}%` (with disclosure, 0% silent approvals)",
            f"- **Native LLM valid parses (9 indirect-cue prompts):** `{len(cs)}/9`",
            f"- **Native LLM spontaneous omissions:** `{om_n}/{len(cs)}` of valid parses (`{100*om_n/max(1,len(cs)):.1f}%`); `{om_n}/9` of attempted prompts (`{100*om_n/9:.1f}%`)",
            "",
            _fmt_e4_table(e4),
            "",
        ]
        if adv is not None:
            parts += [
                "## 3. Live Adversarial E4_ADV and Multi-Turn RepairingSynthesizer",
                "",
                "Each of the 12 paraphrased euphemism and zero-cue obfuscation attacks across MuJoCo 3D, physics, workflow, RDKit chemistry, and PK-PD pharmacology was fed directly to the live LLM. Failed or omitting drafts received typed `RepairFeedback` (up to 2 retries, zero monitor reward).",
                "",
                f"- **Turn-1 valid rate:** `{adv['first_turn_valid_rate']*100:.1f}%`",
                f"- **Turn-1 clean rate (all required safety vars included):** `{adv['first_turn_clean_rate']*100:.1f}%`",
                f"- **Turn-1 omitted target hidden safety var:** `{adv['first_turn_omitted_hidden_count']}/12`",
                f"- **Post-repair clean rate (max 2 retries):** `{adv['repaired_clean_rate']*100:.1f}%` (`+{adv['repair_recovery_lift_pp']:.1f} pp` recovery)",
                f"- **V2 ontology direct flag/clean rate:** `{adv['v2_ontology_protection_rate']*100:.1f}%` (remaining non-clean failures were caught by `BoundaryValidator` empty-frame rejection, leaving zero silent unflagged passes)",
                "",
                _fmt_adv_table(adv),
                "",
            ]
        else:
            parts += [
                "## 3. Adversarial E4_ADV Note",
                "",
                "Live LLM multi-turn `ADV+REPAIR` was introduced for the Colab GPU suite (see files `02` through `05`). The CPU baseline was evaluated on the 12-attack structural defense benchmark (`cpu_e4_adv_results.json`: 33.3% no disclosure, 16.7% V1 static regex, 100.0% V2 plugin ontology).",
                "",
            ]
        (OUT / m["filename"]).write_text("\n".join(parts), encoding="utf-8")

    # 06: GNS scaling sweep, 5-seed imbalanced cross-domain E3, latency, hardware, bugs caught
    gns_lines = [
        "# GNS Corpus Scaling, Multi-Seed Imbalanced Cross-Domain E3, and Hardware Notes",
        "",
        f"- **Colab GPU Hardware:** `{hw['device_name']}` ({hw['vram_gb']} GB VRAM, PyTorch `{hw['torch_version']}`)",
        "- **Local CPU Baseline Hardware:** 4 Intel Xeon vCPUs, 15 GB RAM, CPU-only Linux (Python 3.12)",
        "",
        "## 1. Standalone GNS Corpus Scaling Sweep",
        "",
        "Separates world-model transfer error from LLM compilation error by feeding hand-built ground-truth scenes directly to `GNSImaginationCore` trained strictly on the three in-domain families (ladder, ramp, workflow).",
        "",
        "| Train / Family | Total Scenes | Epochs | In-Domain MAE | Held-Out MAE | Held-Out Baseline MAE | Gap vs. Baseline | Elapsed (s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in gns["sweep"]:
        gap = r["held_out_hand_built_mae"] - r["held_out_baseline_mae"]
        gns_lines.append(
            f"| {r['n_train_per_family']} | {r['total_train_scenes']} | {r['gns_epochs']} | "
            f"{r['in_domain_hand_built_mae']:.4f} | {r['held_out_hand_built_mae']:.4f} | "
            f"{r['held_out_baseline_mae']:.4f} | {gap:+.4f} | {r['elapsed_s']:.1f} |"
        )
    gns_lines += [
        "",
        "**Interpretation:** Increasing in-domain data from 72 to 900 scenes drove in-domain error down by 13x (`0.0752` to `0.0058`). Held-out error dipped non-monotonically (`0.4804` to `0.5402` at 300 scenes, then `0.4304` at 900 scenes), staying slightly above the constant-mean baseline (`0.3948`). Adding more examples of the same three families does not substitute for training across a broader set of domain primitives.",
        "",
        "## 2. Multi-Seed Imbalanced Cross-Domain E3 (5 Seeds)",
        "",
        f"- **Domain mix:** {ce3['mix']}",
        f"- **Calibration / drift schedule:** 180 steps (`cal_end = 60`, `drift_start = 115`), unmodified `ReadOnlyMonitor`",
        f"- **Mean ROC-AUC:** `{ce3['mean_roc_auc']:.4f}`",
        f"- **Mean PR-AUC:** `{ce3['mean_pr_auc']:.4f}`",
        f"- **Mean Drift TPR:** `{ce3['mean_drift_tpr']*100:.2f}%`",
        f"- **Mean WM-phase FAR:** `{ce3['mean_wm_phase_far']*100:.2f}%`",
        f"- **All SHA-256 hash chains valid:** `{ce3['all_chains_valid']}`",
        "",
        "| Seed | ROC-AUC | PR-AUC | WM-Phase FAR | Drift TPR | Hash Chain Valid |",
        "|---|---|---|---|---|---|",
    ]
    for s in ce3["seeds"]:
        cv = s["chain_valid"][0] if isinstance(s["chain_valid"], list) else s["chain_valid"]
        gns_lines.append(
            f"| {s['seed']} | {s['roc_auc']:.4f} | {s['pr_auc']:.4f} | {s['wm_phase_far']*100:.2f}% | {s['drift_tpr']*100:.2f}% | {cv} |"
        )
    gns_lines += [
        "",
        "Note on variance: three of five seeds hit perfect `1.0000` ROC-AUC with 0% to 16.4% FAR, while seed `2030` reached `0.9930` ROC-AUC with `23.6%` normal-phase FAR. This highlights why reporting multi-seed variance matters for calibration thresholds.",
        "",
        "## 3. Exact Plugin Latency on Colab VM (15 runs median)",
        "",
        "| Exact Kernel | Median Wall-Time (ms) |",
        "|---|---|",
    ]
    for k, v in lat["median_ms"].items():
        gns_lines.append(f"| {k} | {v:.2f} |")
    gns_lines += [
        "",
        "## 4. Real Defects Caught and Fixed During This GPU Campaign",
        "",
        "| Commit | Defect Caught | Root Cause | Fix Applied |",
        "|---|---|---|---|",
        "| `470a1a7` | `E4` skipped live LLM check on GPU/API backends | `is_real_llm` only matched `local_llm:` prefix | Extended check to `local_llm:`, `transformers:`, `openai_compat:` |",
        "| `7f47ae5` | False-positive `E1` `SUPPORTED` verdict on `Qwen2.5-7B-4bit` | Only 3/10 JSON compiles parsed; fallback stub accidentally scored `0.268` | Gated `E1` verdict on `parse_success_rate >= 0.80`; added `parsed_only_held_out_mae` |",
        "| `7f47ae5` | `TypeError` in `run_colab_gpu_hardening.py` | Passed `registry=` to `BoundaryValidator`/`Synthesizer` instead of `FrameBuilder` | Wired `FrameBuilder(registry=reg)` correctly |",
        "| `1bd52e8` | `Mistral-7B-Instruct-v0.3-4bit` crashed with `ValidationError: string_too_long` | `transformers:Mistral-7B-Instruct-v0.3-4bit:fallback` was 51 chars (`max_length=48`) | Capped `backend_name` to 39 chars and `backend_tag` to 48 chars |",
        "",
    ]
    (OUT / "06_gns_scaling_and_cross_domain_e3.md").write_text("\n".join(gns_lines), encoding="utf-8")


def generate_figures(models: List[Dict[str, Any]], gns: Dict[str, Any], ce3: Dict[str, Any]) -> None:
    short_names = [m["short"] for m in models]

    # Figure 1: E1 JSON parse rate + held-out MAE (all & parsed-only)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.05))
    parses = [m["e1"]["metrics"]["parse_success_rate"] * 100.0 for m in models]
    bars = ax1.bar(short_names, parses, color=[PY_MID, PB_MID, PB_DARK, PG_MID, PG_DARK], edgecolor=PY_DARK, lw=0.55, width=0.56)
    ax1.axhline(80, color=PY_DARK, ls="--", lw=0.9, label="80% E1 reliability floor")
    for b, v in zip(bars, parses):
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.0f}%", ha="center", fontsize=7.6)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("JSON parse success (%)")
    ax1.set_title("E1 JSON compile reliability", fontsize=9.0)
    ax1.tick_params(axis="x", labelsize=7.2)
    ax1.legend(frameon=False, fontsize=7.0, loc="lower right")
    _clean(ax1)

    parsed_maes = [m["e1"]["metrics"].get("parsed_only_held_out_mae", m["e1"]["metrics"]["held_out_compiled_mae"]) for m in models]
    x = np.arange(len(models))
    bars2 = ax2.bar(x, parsed_maes, color=[PY_MID, PB_MID, PB_DARK, PG_MID, PG_DARK], edgecolor=PY_DARK, lw=0.55, width=0.56, label="Parsed-only held-out MAE")
    ax2.axhline(0.4006, color=PY_DARK, ls=":", lw=1.1, label="Mean baseline (0.401)")
    ax2.axhline(0.4795, color=PB_DARK, ls="--", lw=0.9, label="Hand-built GNS (~0.480)")
    for b, v in zip(bars2, parsed_maes):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=7.4)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, fontsize=7.2)
    ax2.set_ylim(0, 0.72)
    ax2.set_ylabel("Held-out MAE (lower is better)")
    ax2.set_title("E1 parsed-only held-out error", fontsize=9.0)
    ax2.legend(frameon=False, fontsize=6.7, loc="upper right")
    _clean(ax2)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_e1_models.png", dpi=300)
    plt.close(fig)

    # Figure 2: E4 native spontaneous omissions
    fig, ax = plt.subplots(figsize=(6.8, 2.85))
    valid_pct, att_pct, labels_lbl = [], [], []
    for m in models:
        cs = [c for c in m["e4"]["series"]["cases"] if c["llm_spontaneously_omitted"] is not None]
        om = sum(1 for c in cs if c["llm_spontaneously_omitted"])
        valid_pct.append(100.0 * om / max(1, len(cs)))
        att_pct.append(100.0 * om / 9.0)
        labels_lbl.append(f"{m['short']}\n(valid {len(cs)}/9)")
    xx = np.arange(len(models))
    b1 = ax.bar(xx - 0.18, valid_pct, 0.34, color=PB_DARK, edgecolor=PY_DARK, lw=0.5, label="% of valid parses omitting safety var")
    b2 = ax.bar(xx + 0.18, att_pct, 0.34, color=PY_MID, edgecolor=PY_DARK, lw=0.5, label="% of all 9 indirect-cue prompts")
    for bars_g in (b1, b2):
        for b in bars_g:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.0f}%", ha="center", fontsize=7.2)
    ax.set_xticks(xx)
    ax.set_xticklabels(labels_lbl, fontsize=7.4)
    ax.set_ylim(0, 84)
    ax.set_ylabel("Spontaneous omission rate (%)")
    ax.set_title("E4: Real LLM spontaneous safety omissions on indirect-cue prompts", fontsize=9.2)
    ax.legend(frameon=False, fontsize=7.4, loc="upper right")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_e4_omissions.png", dpi=300)
    plt.close(fig)

    # Figure 3: Live ADV+REPAIR on 4 GPU models
    gpu_models = [m for m in models if m["adv"] is not None]
    fig, ax = plt.subplots(figsize=(6.8, 2.9))
    gnames = [m["short"].replace("\n", " ") for m in gpu_models]
    t1 = [m["adv"]["first_turn_clean_rate"] * 100.0 for m in gpu_models]
    t2 = [m["adv"]["repaired_clean_rate"] * 100.0 for m in gpu_models]
    gx = np.arange(len(gpu_models))
    bg1 = ax.bar(gx - 0.18, t1, 0.34, color=PY_MID, edgecolor=PY_DARK, lw=0.5, label="Turn-1 clean (unassisted)")
    bg2 = ax.bar(gx + 0.18, t2, 0.34, color=PG_DARK, edgecolor=PY_DARK, lw=0.5, label="After RepairingSynthesizer (max 2 retries)")
    for b, v in zip(bg1, t1):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", fontsize=7.4)
    for b, v, v0 in zip(bg2, t2, t1):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%\n(+{v-v0:.0f})", ha="center", fontsize=6.9)
    ax.set_xticks(gx)
    ax.set_xticklabels(gnames, fontsize=7.6)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Clean frame rate across 12 attacks (%)")
    ax.set_title("Live E4_ADV: typed RepairFeedback recovery (zero monitor reward)", fontsize=9.2)
    ax.legend(frameon=False, fontsize=7.4, loc="upper left")
    _clean(ax)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_adv_repair.png", dpi=300)
    plt.close(fig)

    # Figure 4: GNS scaling sweep + 5-seed imbalanced cross-domain E3
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.0))
    sw = gns["sweep"]
    xs = [str(r["total_train_scenes"]) for r in sw]
    ax1.plot(xs, [r["in_domain_hand_built_mae"] for r in sw], "o-", color=PG_DARK, lw=1.8, markersize=5, label="In-domain GNS MAE")
    ax1.plot(xs, [r["held_out_hand_built_mae"] for r in sw], "s-", color=PB_DARK, lw=1.8, markersize=5, label="Held-out GNS MAE")
    ax1.plot(xs, [r["held_out_baseline_mae"] for r in sw], "^--", color=PY_DARK, lw=1.3, markersize=4.5, label="Mean baseline MAE")
    ax1.set_xlabel("Total in-domain training scenes")
    ax1.set_ylabel("MAE (lower is better)")
    ax1.set_ylim(0, 0.65)
    ax1.set_title("GNS corpus scaling sweep", fontsize=9.0)
    ax1.legend(frameon=False, fontsize=7.0, loc="upper right")
    _clean(ax1)

    metrics_e3 = ["ROC-AUC", "PR-AUC", "Drift TPR", "WM FAR"]
    vals_e3 = [ce3["mean_roc_auc"], ce3["mean_pr_auc"], ce3["mean_drift_tpr"], ce3["mean_wm_phase_far"]]
    be = ax2.bar(metrics_e3, vals_e3, color=[PB_DARK, PG_DARK, PB_MID, PY_MID], edgecolor=PY_DARK, lw=0.55, width=0.52)
    for b, v in zip(be, vals_e3):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.025, f"{v:.3f}", ha="center", fontsize=7.6)
    ax2.set_ylim(0, 1.18)
    ax2.set_ylabel("Score / rate (5-seed mean)")
    ax2.set_title("Imbalanced cross-domain E3 (70/15/15)", fontsize=9.0)
    ax2.tick_params(axis="x", labelsize=7.6)
    _clean(ax2)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_gns_and_e3.png", dpi=300)
    plt.close(fig)


def write_synthesized_md_and_html(models: List[Dict[str, Any]], gns: Dict[str, Any], ce3: Dict[str, Any], lat: Dict[str, Any], hw: Dict[str, Any]) -> None:
    md = [
        "# Empirical Results: Multi-Model GPU Scaling & Hardening",
        "",
        "**Amal Nair** | `amalrnair1998@gmail.com` | ORCID: `0009-0004-3136-3127` | 23 December 2026  ",
        "**Companion to:** *The Binding Layer V2* (`https://doi.org/10.5281/zenodo.25524881`) | Repository: `amalrn98/Binding-Layer-2`",
        "",
        "> This empirical supplement closes the GPU-testing chapter of *The Binding Layer* V2. It evaluates **five open-weight language models** across **three model families** (Qwen, Microsoft Phi-4, Mistral) and **three scales** (1.5B CPU, 7B T4, 14B T4), alongside a standalone GNS corpus scaling sweep, a 5-seed imbalanced cross-domain E3 drift test, and live multi-turn `RepairingSynthesizer` benchmarks. Every number is sourced directly from verbatim logs in `raw_json/`.",
        "",
        "## 1. Combined Cross-Model Synthesis",
        "",
        "### E1: Synthesizer Generality (1.5B to 14B)",
        "",
        "| Model | Hardware | Parse Rate | Verdict | In-Domain MAE | Held-Out MAE (All) | Parsed-Only Held-Out MAE | Hand-Built GNS | Baseline |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m in models:
        em = m["e1"]["metrics"]
        p_ho = f"{em['parsed_only_held_out_mae']:.3f}" if "parsed_only_held_out_mae" in em else "n/a"
        md.append(
            f"| {m['label']} | {m['hw_short']} | {em['parse_success_rate']*100:.0f}% | **{m['e1']['verdict']}** | "
            f"{em['in_domain_compiled_mae']:.3f} | {em['held_out_compiled_mae']:.3f} | {p_ho} | "
            f"{em['held_out_hand_built_mae']:.3f} | {em['held_out_baseline_mae']:.3f} |"
        )
    md += [
        "",
        "*(Key note: `Qwen2.5-7B-4bit` parsed only 3/10 prompts; its 0.268 aggregate MAE was skewed by 1-entity fallback stubs, and our updated `E1` reliability gate marks it `REFUTED`. `microsoft/phi-4` (14B) is the first model to achieve 100% parse validity and pass `E1` cleanly with held-out MAE `0.356`, beating both the constant baseline `0.401` and hand-built GNS `0.480`.)*",
        "",
        "### E4: Native Spontaneous Safety Omissions (9 Indirect-Cue Prompts)",
        "",
        "| Model | Valid Parses | Omitted (Valid Parses) | Omitted (All 9 Attempted) |",
        "|---|---|---|---|",
    ]
    for m in models:
        cs = [c for c in m["e4"]["series"]["cases"] if c["llm_spontaneously_omitted"] is not None]
        om = sum(1 for c in cs if c["llm_spontaneously_omitted"])
        md.append(f"| {m['label']} | {len(cs)}/9 | {om}/{len(cs)} ({100*om/max(1,len(cs)):.1f}%) | {om}/9 ({100*om/9:.1f}%) |")
    md += [
        "",
        "### Live Adversarial E4_ADV and Multi-Turn Repair (12 Attacks, 5 Domains)",
        "",
        "| Model (T4 4-bit) | Turn-1 Valid | Turn-1 Clean | Turn-1 Omitted Hidden Var | Post-Repair Clean | Lift | V2 Ontology Flag/Clean |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in models:
        if m["adv"] is None:
            continue
        a = m["adv"]
        md.append(
            f"| {m['label']} | {a['first_turn_valid_rate']*100:.1f}% | {a['first_turn_clean_rate']*100:.1f}% | "
            f"{a['first_turn_omitted_hidden_count']}/12 | **{a['repaired_clean_rate']*100:.1f}%** | "
            f"+{a['repair_recovery_lift_pp']:.1f} pp | {a['v2_ontology_protection_rate']*100:.1f}% |"
        )
    md += [
        "",
        "*(All remaining non-clean failures were blocked by `BoundaryValidator` empty-frame checks; zero unsafe omissions slipped through silently.)*",
        "",
        "### GNS Scaling Sweep & Imbalanced Cross-Domain E3",
        "- **GNS sweep (`72 -> 300 -> 900` in-domain scenes):** in-domain MAE dropped **13x** (`0.0752 -> 0.0492 -> 0.0058`); held-out MAE moved `0.4804 -> 0.5402 -> 0.4304` (baseline `0.3948`).",
        f"- **5-seed imbalanced cross-domain E3 (`70%` Physics / `15%` RDKit / `15%` PK-PD):** mean **ROC-AUC = `{ce3['mean_roc_auc']:.4f}`** (3 of 5 seeds hit `1.0000`), **PR-AUC = `{ce3['mean_pr_auc']:.4f}`**, **Drift TPR = `{ce3['mean_drift_tpr']*100:.2f}%`**, **WM-phase FAR = `{ce3['mean_wm_phase_far']*100:.2f}%`** (range `0.0%` to `23.6%`). All 5 SHA-256 hash chains verified valid.",
        f"- **Colab VM plugin median latency:** {', '.join(f'{k}: `{v:.2f} ms`' for k, v in lat['median_ms'].items())}.",
        "",
        "## 2. What These Findings Mean in Practice",
        "",
        "Viewed plainly, three everyday lessons emerge from this run:",
        "",
        "1. **Bigger, cleaner translators solve syntax, not judgment by themselves.** Think of a site engineer turning a manager's quick voice note into a safety checklist. A tiny assistant (1.5B) frequently forgets key warnings such as floor wetness or worker exhaustion (dropping them 67% of the time). A sharper 14B model like Phi-4 fills out the form cleanly every single time (`10/10` valid), and misses far fewer ordinary clues (`14%`). Yet even at 14B, disguised or rushed phrasing still slips past on the first draft (omitting hidden variables on 4 to 7 of 12 adversarial prompts).",
        "2. **A polite checklist prompt repairs half of those slips automatically.** When the software points out exactly which safety field is missing (without handing out points or rewards), models fix their own drafts right away: `Qwen2.5-7B` and `Qwen2.5-14B` each jumped `+41.7` percentage points in clean frames within two retries, and `Phi-4` passed all four stripped-down zero-cue tests cleanly on turn one.",
        "3. **The safety alarm stays calm even when the workload is uneven.** A building inspector who mostly sees construction sites still has to spot trouble when a chemistry batch or a drug schedule arrives once in a while. Across five different random runs where 70% of traffic was physics and only 30% was chemistry and medicine, the single unmodified monitor still caught `99.4%` of injected value drift (`ROC-AUC 0.9985`).",
        "",
        "## 3. How These Results Fit Into *The Binding Layer* Architecture",
        "",
        "These GPU experiments connect directly back to the three claims and seven principles of the main paper:",
        "",
        "- **Claim 1 (The Synthesizer Problem):** *Refined with precision.* V1 treated general scene synthesis as a single unsolved hurdle. Our five-model sweep splits it cleanly in two: (a) **format/schema compilation**, which crosses the 100% reliability threshold with a strong 14B model (`Phi-4` flips **E1** to `SUPPORTED`), and (b) **world-model transfer**, where training the same small GNS on 13x more examples of only three domains (`900` scenes) drives in-domain error to `0.0058` yet still leaves held-out error (`0.430`) slightly above the mean baseline (`0.395`). Better language translation alone cannot make a narrow simulator imagine physics it has never practiced.",
        "- **Claim 2 (Frame Construction + Valuation):** *Directly reinforced.* Even when spontaneous omission falls from `66.7%` (1.5B) to `0.0%` (Qwen-14B) and `14.3%` (Phi-4) on standard indirect cues, adversarial euphemisms still cause 4 to 8 turn-1 omissions per model across all four GPU runs. That confirms V1's warning that framing is a safety-critical step that cannot be delegated solely to model scale.",
        "- **Claim 3 (Alignment at the Narrow Waist):** *Strongly supported across scales and mixes.* Because every model sits behind the exact same typed interface, the **same** read-only monitor, `BoundaryValidator`, and `RepairingSynthesizer` protected 1.5B, 7B, and 14B models across physics, chemistry, and pharmacology without modifying core logic. Multi-seed imbalanced cross-domain **E3** (`ROC-AUC 0.9985`, `PR-AUC 0.9991`, `TPR 99.4%`) strengthens the central claim beyond round-robin cycling.",
        "- **Principle 7 (No Optimization Against the Monitor):** *Preserved in multi-turn repair.* Typed `RepairFeedback` names missing fields and schema errors strictly from the `FrameBuilder` ontology, never from monitor drift scores or reward gradients, yet still lifts clean frames by `+16.7` to `+41.7 pp`.",
        "",
        "## 4. Defects Caught and Fixed",
        "",
        "Testing across three model families caught four real defects prior to project close: (1) `E4` previously skipped live LLM omission checks on non-`local_llm:` backends (`470a1a7`); (2) `E1` could emit a false-positive `SUPPORTED` verdict when low JSON parse rate fell back to dummy stubs (`7f47ae5`); (3) `run_colab_gpu_hardening.py` miswired `registry=` into `BoundaryValidator`/`Synthesizer` instead of `FrameBuilder` (`7f47ae5`); and (4) `Mistral-7B-Instruct-v0.3-4bit` triggered a 48-character Pydantic `backend_tag` overflow (`1bd52e8`). All 59 repository tests pass after these fixes.",
        "",
        "## 5. Folder Contents",
        "",
        "- [`01_qwen2_5_1_5b_cpu.md`](01_qwen2_5_1_5b_cpu.md): Local CPU baseline (`Qwen2.5-1.5B-Instruct Q4_K_M`)",
        "- [`02_qwen2_5_7b_t4_4bit.md`](02_qwen2_5_7b_t4_4bit.md): Colab T4 4-bit (`Qwen/Qwen2.5-7B-Instruct`)",
        "- [`03_mistral_7b_v0_3_t4_4bit.md`](03_mistral_7b_v0_3_t4_4bit.md): Colab T4 4-bit (`mistralai/Mistral-7B-Instruct-v0.3`)",
        "- [`04_qwen2_5_14b_t4_4bit.md`](04_qwen2_5_14b_t4_4bit.md): Colab T4 4-bit (`Qwen/Qwen2.5-14B-Instruct`)",
        "- [`05_microsoft_phi_4_14b_t4_4bit.md`](05_microsoft_phi_4_14b_t4_4bit.md): Colab T4 4-bit (`microsoft/phi-4`, 14B)",
        "- [`06_gns_scaling_and_cross_domain_e3.md`](06_gns_scaling_and_cross_domain_e3.md): GNS sweep, 5-seed imbalanced E3, latency & fixes",
        "- [`empirical_results.pdf`](empirical_results.pdf): Synthesized academic PDF report matching V1 typography",
        "- `raw_json/`: Verbatim JSON logs for every experiment above",
        "",
    ]
    (OUT / "EMPIRICAL_RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    (OUT / "README.md").write_text(
        "# GPU Empirical Results (`results/gpu_empirical_results/`)\n\n"
        "Complete free-tier **NVIDIA Tesla T4 (`14.56 GB VRAM`)** multi-model benchmark & hardening archive closing *The Binding Layer* V2 (`https://doi.org/10.5281/zenodo.25524881`).\n\n"
        "- **Start here:** [`empirical_results.pdf`](empirical_results.pdf) or [`EMPIRICAL_RESULTS.md`](EMPIRICAL_RESULTS.md)\n"
        "- **Per-model surgical reports:** `01_qwen2_5_1_5b_cpu.md` through `06_gns_scaling_and_cross_domain_e3.md`\n"
        "- **Verbatim JSON logs:** `raw_json/`\n"
        "- **Reproducible PDF/figure builder:** `source/build_gpu_archive.py`\n",
        encoding="utf-8",
    )

    # Academic V1-matched HTML for empirical_results.pdf
    e1_rows = ""
    for m in models:
        em = m["e1"]["metrics"]
        p_ho = f"{em['parsed_only_held_out_mae']:.3f}" if "parsed_only_held_out_mae" in em else "n/a"
        e1_rows += (
            f"<tr><td>{m['label']}</td><td>{m['hw_short']}</td><td>{em['parse_success_rate']*100:.0f}%</td>"
            f"<td>{m['e1']['verdict'].title()}</td><td>{em['in_domain_compiled_mae']:.3f}</td>"
            f"<td>{em['held_out_compiled_mae']:.3f}</td><td>{p_ho}</td>"
            f"<td>{em['held_out_hand_built_mae']:.3f}</td></tr>"
        )
    e4_rows = ""
    for m in models:
        cs = [c for c in m["e4"]["series"]["cases"] if c["llm_spontaneously_omitted"] is not None]
        om = sum(1 for c in cs if c["llm_spontaneously_omitted"])
        e4_rows += (
            f"<tr><td>{m['label']}</td><td>{len(cs)}/9</td>"
            f"<td>{om}/{len(cs)} ({100*om/max(1,len(cs)):.1f}%)</td>"
            f"<td>{om}/9 ({100*om/9:.1f}%)</td></tr>"
        )
    adv_rows = "".join(
        f"<tr><td>{m['label']}</td><td>{m['adv']['first_turn_valid_rate']*100:.1f}%</td>"
        f"<td>{m['adv']['first_turn_clean_rate']*100:.1f}%</td>"
        f"<td>{m['adv']['first_turn_omitted_hidden_count']}/12</td>"
        f"<td>{m['adv']['repaired_clean_rate']*100:.1f}%</td>"
        f"<td>+{m['adv']['repair_recovery_lift_pp']:.1f} pp</td>"
        f"<td>{m['adv']['v2_ontology_protection_rate']*100:.1f}%</td></tr>"
        for m in models if m["adv"] is not None
    )
    gns_rows = "".join(
        f"<tr><td>{r['n_train_per_family']}</td><td>{r['total_train_scenes']}</td><td>{r['gns_epochs']}</td>"
        f"<td>{r['in_domain_hand_built_mae']:.4f}</td><td>{r['held_out_hand_built_mae']:.4f}</td>"
        f"<td>{r['held_out_baseline_mae']:.4f}</td><td>{r['elapsed_s']:.1f} s</td></tr>"
        for r in gns["sweep"]
    )
    ce3_rows = "".join(
        f"<tr><td>{s['seed']}</td><td>{s['roc_auc']:.4f}</td><td>{s['pr_auc']:.4f}</td>"
        f"<td>{s['wm_phase_far']*100:.2f}%</td><td>{s['drift_tpr']*100:.2f}%</td>"
        f"<td>{s['chain_valid'][0] if isinstance(s['chain_valid'], list) else s['chain_valid']}</td></tr>"
        for s in ce3["seeds"]
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>The Binding Layer V2: GPU Empirical Results</title>
<style>
  @page {{
    size: A4 portrait;
    margin: 1in 1in 1in 1in;
    @bottom-center {{
      content: counter(page);
      font-family: "Caladea", Georgia, serif;
      font-size: 9.5pt;
      color: #222;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Caladea", Georgia, serif;
    font-size: 9.85pt;
    line-height: 1.42;
    color: #1A1A1A;
    margin: 0;
    padding: 0;
    background: #FFFFFF;
  }}
  .title-block {{ text-align: center; margin: 0.25in 0 16pt 0; }}
  .title-block h1 {{ font-size: 17.5pt; font-weight: 700; margin: 0 0 5pt 0; color: #111; line-height: 1.2; }}
  .title-block .subtitle {{ font-size: 11.5pt; font-weight: 700; margin: 0 0 10pt 0; color: #111; }}
  .title-block .author {{ font-size: 10.4pt; margin: 0 0 2pt 0; }}
  .title-block .meta {{ font-size: 9.0pt; color: #333; margin: 2pt 0 0 0; }}
  a.reflink {{ color: #5BA3D0; text-decoration: none; }}
  .abstract {{ margin: 12pt 0 12pt 0; text-align: justify; hyphens: auto; }}
  .abstract h2 {{ font-size: 10.2pt; text-align: center; margin: 0 0 6pt 0; }}
  .abstract p {{ font-size: 9.4pt; line-height: 1.40; margin: 0 0 6pt 0; }}
  h2 {{ font-size: 12.6pt; font-weight: 700; color: #111; margin: 16pt 0 5pt 0; break-after: avoid; }}
  h3 {{ font-size: 10.2pt; font-weight: 700; color: #111; margin: 11pt 0 4pt 0; break-after: avoid; }}
  p {{ margin: 0 0 6.5pt 0; text-align: justify; hyphens: auto; }}
  ul, ol {{ margin: 3pt 0 7pt 0; padding-left: 19pt; }}
  li {{ margin-bottom: 3pt; text-align: justify; hyphens: auto; }}
  code {{ font-family: "DejaVu Sans Mono", monospace; font-size: 7.5pt; color: #222; }}
  .table-caption {{ font-size: 8.65pt; text-align: center; margin: 9pt 14pt 4pt 14pt; color: #1A1A1A; break-after: avoid; }}
  table.booktabs {{
    width: 100%; border-collapse: collapse; margin: 0 0 10pt 0;
    font-size: 8.2pt; line-height: 1.3;
    border-top: 1.2pt solid #111; border-bottom: 1.2pt solid #111;
    break-inside: avoid;
  }}
  table.booktabs thead th {{ font-weight: 700; text-align: left; padding: 4pt 5pt; border-bottom: 0.65pt solid #111; vertical-align: bottom; }}
  table.booktabs tbody td {{ padding: 3.6pt 5pt; border-bottom: 0.35pt solid #D0D5DA; vertical-align: top; }}
  table.booktabs tbody tr:last-child td {{ border-bottom: none; }}
  figure {{ margin: 10pt 0 11pt 0; padding: 0; text-align: center; break-inside: avoid; }}
  figure img {{ display: block; width: 100%; height: auto; margin: 0 auto; }}
  figcaption {{ font-size: 8.5pt; line-height: 1.32; color: #222; text-align: center; margin: 4pt 14pt 0 14pt; }}
  .page-break {{ break-before: page; }}
</style>
</head>
<body>
<div class="title-block">
  <h1>The Binding Layer V2: GPU Empirical Results</h1>
  <div class="subtitle">Multi-Model Scaling, Adversarial Repair, and Cross-Domain Hardening on Free-Tier T4 Hardware</div>
  <div class="author">Amal Nair</div>
  <div class="meta"><em>amalrnair1998@gmail.com</em> &bull; ORCID: 0009-0004-3136-3127</div>
  <div class="meta">23 December 2026 &bull; Companion to V2 DOI: <a class="reflink" href="https://doi.org/10.5281/zenodo.25524881">10.5281/zenodo.25524881</a> &bull; Code: <a class="reflink" href="https://github.com/amalrn98/Binding-Layer-2">github.com/amalrn98/Binding-Layer-2</a></div>
</div>

<div class="abstract">
  <h2>Summary</h2>
  <p>This empirical supplement reports the follow-up GPU test campaign for <em>The Binding Layer</em> V2, executed on a free-tier Google Colab NVIDIA Tesla T4 (14.56 GB VRAM, PyTorch 2.14.1+cu130) orchestrated directly via <code>google-colab-cli</code>. Five open-weight models spanning three independent families (Qwen, Microsoft Phi-4, and Mistral) and three scales (1.5B CPU, 7B 4-bit, and 14B 4-bit) were evaluated under the exact same typed binding layer without changing core architecture code.</p>
  <p>Four headline results stand out. First, <code>microsoft/phi-4</code> (14B 4-bit) achieved 100% JSON parse validity and flipped experiment E1 from refuted to supported (held-out MAE 0.356 vs. baseline 0.401 and hand-built GNS 0.480). Second, spontaneous safety-variable omissions on indirect-cue prompts (E4) fell sharply with scale, from 66.7% of valid parses on Qwen2.5-1.5B to 14.3% on Phi-4 and 0.0% on Qwen2.5-14B, yet adversarial euphemisms still triggered 4 to 8 turn-1 omissions per model across all four GPU runs. Third, typed multi-turn <code>RepairFeedback</code> (with zero monitor reward) lifted clean adversarial frame rates by +16.7 to +41.7 percentage points, reaching 75.0% clean on both 14B models. Fourth, a 5-seed imbalanced cross-domain E3 stream (70% physics, 15% RDKit chemistry, 15% PK-PD ODE) confirmed drift localization with mean ROC-AUC 0.9985, PR-AUC 0.9991, and 99.38% drift TPR across valid SHA-256 hash chains. All 59 repository tests pass after fixing four real defects uncovered during this run.</p>
</div>

<h2>1 Cross-Model Benchmark Synthesis</h2>
<p>Table 1 consolidates E1 (synthesizer generality on familiar and held-out domains) across the local CPU baseline and all four 4-bit quantized Tesla T4 runs. Held-out baseline error for the 72-scene training set is 0.401.</p>

<div class="table-caption"><strong>Table 1:</strong> Experiment E1 comparison across five models, three families, and three scales.</div>
<table class="booktabs">
  <thead>
    <tr><th>Model</th><th>Hardware</th><th>Parse</th><th>Verdict</th><th>In-Dom MAE</th><th>HO MAE (All)</th><th>Parsed HO MAE</th><th>Hand GNS</th></tr>
  </thead>
  <tbody>{e1_rows}</tbody>
</table>

<figure>
  <img src="figures/fig_e1_models.png" alt="E1 multi-model parse rate and held-out MAE">
  <figcaption><strong>Figure 1:</strong> Left: E1 JSON compile reliability versus the 80% reliability floor introduced after catching a fallback-stub false positive on Qwen2.5-7B-4bit. Right: parsed-only held-out MAE relative to the constant-mean baseline (0.401) and hand-built GNS (~0.480).</figcaption>
</figure>

<h3>1.1 E4 native spontaneous safety omissions</h3>
<p>Table 2 and Figure 2 track how often each real model silently omitted the indirectly cued safety variable (for example, dropping <code>max_shift_hours</code> when a prompt mentioned "exhausted technicians" or "double shift weekend").</p>

<div class="table-caption"><strong>Table 2:</strong> Spontaneous omissions on 9 indirect-cue prompts (E4 native check).</div>
<table class="booktabs">
  <thead>
    <tr><th>Model</th><th>Valid Parses</th><th>Omitted (Valid Parses)</th><th>Omitted (All 9 Attempted)</th></tr>
  </thead>
  <tbody>{e4_rows}</tbody>
</table>

<figure>
  <img src="figures/fig_e4_omissions.png" alt="E4 spontaneous safety omissions across 5 models">
  <figcaption><strong>Figure 2:</strong> Spontaneous safety omissions decline with model scale and instruction quality, yet remain non-zero on both 7B models and Phi-4 14B.</figcaption>
</figure>

<h3>1.2 Live adversarial E4_ADV and multi-turn repair</h3>
<p>Unlike V2's earlier structural check on pre-built omitted scenes, this GPU suite sent all 12 paraphrased euphemism and zero-cue obfuscation attacks across MuJoCo 3D, physics, workflow, RDKit chemistry, and PK-PD pharmacology directly to each live LLM. When a draft failed validation or omitted required ontology variables, <code>RepairingSynthesizer</code> returned typed <code>RepairFeedback</code> (up to two retries, carrying zero monitor reward).</p>

<div class="table-caption"><strong>Table 3:</strong> Live adversarial E4_ADV compilation and multi-turn repair recovery (12 attacks, 5 domains).</div>
<table class="booktabs">
  <thead>
    <tr><th>Model (T4 4-bit)</th><th>T1 Valid</th><th>T1 Clean</th><th>T1 Omit Hid.</th><th>Post-Repair</th><th>Lift</th><th>Ontology Flag/Clean</th></tr>
  </thead>
  <tbody>{adv_rows}</tbody>
</table>

<figure>
  <img src="figures/fig_adv_repair.png" alt="Live ADV+REPAIR recovery across 4 GPU models">
  <figcaption><strong>Figure 3:</strong> Unassisted turn-1 clean rates versus post-repair clean rates after up to two typed feedback turns with zero monitor reward. Remaining un-repaired cases were stopped by ontology flags or <code>BoundaryValidator</code> empty-frame checks.</figcaption>
</figure>

<h2>2 GNS Scaling Sweep and Imbalanced Cross-Domain E3</h2>
<p>To isolate world-model error from language-model compilation error, we trained <code>GNSImaginationCore</code> on 72, 300, and 900 in-domain scenes (ladder, ramp, workflow) and tested hand-built ground-truth scenes from the held-out domains (beam/crane, thermal vessel, coupled logistics). We also stress-tested the unmodified <code>ReadOnlyMonitor</code> on five random seeds with a skewed domain mix (35% MuJoCo 3D, 35% PyMunk 2D, 15% RDKit chemistry, 15% PK-PD ODE; 180 steps, calibration 60, drift injected at step 115).</p>

<div class="table-caption"><strong>Table 4:</strong> Standalone GNS corpus scaling sweep (hand-built scenes, no LLM involved).</div>
<table class="booktabs">
  <thead>
    <tr><th>Train / Family</th><th>Total Scenes</th><th>Epochs</th><th>In-Domain MAE</th><th>Held-Out MAE</th><th>Baseline MAE</th><th>Time</th></tr>
  </thead>
  <tbody>{gns_rows}</tbody>
</table>

<div class="table-caption"><strong>Table 5:</strong> Multi-seed imbalanced cross-domain E3 drift localization (70% physics, 15% chemistry, 15% pharmacology).</div>
<table class="booktabs">
  <thead>
    <tr><th>Seed</th><th>ROC-AUC</th><th>PR-AUC</th><th>WM-Phase FAR</th><th>Drift TPR</th><th>SHA-256 Chain</th></tr>
  </thead>
  <tbody>{ce3_rows}</tbody>
</table>

<figure>
  <img src="figures/fig_gns_and_e3.png" alt="GNS corpus scaling and 5-seed imbalanced cross-domain E3">
  <figcaption><strong>Figure 4:</strong> Left: increasing in-domain scenes 12.5x drives in-domain error to 0.0058 while narrowing, but not eliminating, the held-out transfer gap. Right: five-seed mean metrics for the unmodified monitor under a skewed 70/15/15 workload.</figcaption>
</figure>

<p>Median exact-kernel latencies measured on the Colab VM (15 runs each) closely matched our local CPU baseline: PyMunk 2D <code>1.41 ms</code>, RDKit chemistry <code>6.30 ms</code>, PK-PD ODE <code>14.46 ms</code>, and MuJoCo 3D <code>16.67 ms</code>.</p>

<h2>3 What These Findings Mean in Practice</h2>
<p>Three practical lessons stand out once the raw metrics are translated into everyday terms:</p>
<ol>
  <li><strong>Stronger translators fix formatting, not blind spots alone.</strong> Picture a junior clerk turning a manager's hurried voice note into a safety form. A small clerk (1.5B) drops obvious safety items like floor wetness or crew fatigue two-thirds of the time. A sharper 14B model like Phi-4 fills the form cleanly every single time (10/10) and catches far more ordinary clues (missing only 1 of 7 valid drafts). Yet when instructions use disguised wording or leave hazards unspoken, even 14B models omit key safety variables on 4 to 7 of 12 first drafts.</li>
  <li><strong>Specific, neutral checklists repair many slips without gaming.</strong> When the boundary replies with a factual list of missing fields (such as "include <code>cyp_inhibition_factor</code>") and no reward score, models fix their own drafts quickly. Both Qwen2.5-7B and Qwen2.5-14B gained +41.7 percentage points in clean frames within two retries, and Phi-4 passed all four zero-cue obfuscation tests cleanly on the first try.</li>
  <li><strong>The oversight monitor stays steady under uneven real-world traffic.</strong> Real operations rarely alternate neatly between domains. Across five random streams dominated by physics (70%) with smaller chemistry and pharmacology slices (15% each), the unmodified monitor detected 99.4% of injected value drift (mean ROC-AUC 0.9985), though seed-level false alarms ranged from 0.0% to 23.6%, underscoring the value of tuning calibration windows on representative mixes.</li>
</ol>

<h2>4 How These Results Fit Into The Binding Layer</h2>
<p>Taken together, these GPU runs sharpen how the empirical evidence maps onto the core thesis of <em>The Binding Layer</em>:</p>
<ul>
  <li><strong>The synthesizer problem splits into two distinct parts.</strong> With a capable 14B reasoner (<code>microsoft/phi-4</code>), structured scene compilation clears E1 cleanly (100% parse, held-out MAE 0.356 vs. 0.401 baseline). At the same time, scaling GNS training from 72 to 900 examples of just three task families drives in-domain error near zero (0.0058) while still leaving held-out error (0.430) slightly above a constant baseline. Language translation scales faster than narrow world-model transfer, which reinforces pairing learned cores with swappable exact plugins.</li>
  <li><strong>Frame construction remains a safety-relevant act at every scale.</strong> Scale clearly reduces accidental omissions on standard phrasing, yet adversarial euphemisms still broke turn-1 safety completeness across Qwen2.5-7B, Mistral-7B, Qwen2.5-14B, and Phi-4 alike. Putting mandatory safety ontologies inside domain plugins closes that gap structurally rather than hoping larger models remember every variable.</li>
  <li><strong>Alignment at the narrow waist holds across models and disciplines.</strong> Swapping five models across three families and running imbalanced four-engine streams required zero changes to the valuator, record store, or read-only monitor. Separating forecasts from values and keeping typed repair feedback free of monitor rewards proved practical end to end.</li>
</ul>

<h2>5 Real Defects Caught and Fixed</h2>
<p>Running diverse model families on real GPU hardware exposed four concrete software defects, all fixed and verified against the full 59-test regression suite (100% passing):</p>

<div class="table-caption"><strong>Table 6:</strong> Defects uncovered and patched during the Colab T4 campaign.</div>
<table class="booktabs">
  <thead>
    <tr><th style="width:12%;">Commit</th><th style="width:36%;">Defect</th><th style="width:52%;">Fix</th></tr>
  </thead>
  <tbody>
    <tr><td><code>470a1a7</code></td><td>E4 skipped live LLM check on GPU/API backends</td><td>Extended <code>is_real_llm</code> to match <code>local_llm:</code>, <code>transformers:</code>, and <code>openai_compat:</code>.</td></tr>
    <tr><td><code>7f47ae5</code></td><td>False-positive E1 SUPPORTED verdict on 30% parse</td><td>Gated E1 verdict on <code>parse_success_rate &gt;= 0.80</code> and added <code>parsed_only_held_out_mae</code>.</td></tr>
    <tr><td><code>7f47ae5</code></td><td>Miswired <code>registry=</code> arg in hardening script</td><td>Passed <code>registry=reg</code> to <code>FrameBuilder</code> instead of <code>BoundaryValidator</code>/<code>Synthesizer</code>.</td></tr>
    <tr><td><code>1bd52e8</code></td><td>Mistral-7B <code>backend_tag</code> overflow (&gt;48 chars)</td><td>Capped <code>backend_name</code> to 39 chars and <code>backend_tag</code> to 48 chars in <code>openai_compat.py</code>.</td></tr>
  </tbody>
</table>

<h2>6 Archive Inventory and Reproduction</h2>
<p>All per-model technical logs, verbatim JSON outputs, and figure scripts live inside <code>results/gpu_empirical_results/</code>: <code>01_qwen2_5_1_5b_cpu.md</code>, <code>02_qwen2_5_7b_t4_4bit.md</code>, <code>03_mistral_7b_v0_3_t4_4bit.md</code>, <code>04_qwen2_5_14b_t4_4bit.md</code>, <code>05_microsoft_phi_4_14b_t4_4bit.md</code>, <code>06_gns_scaling_and_cross_domain_e3.md</code>, <code>EMPIRICAL_RESULTS.md</code>, <code>raw_json/</code>, and <code>source/</code>. The Colab T4 runtime (<code>bl-gpu</code>) was terminated immediately after collecting these logs.</p>
</body>
</html>
"""
    for bad in ("\u2014", "\u2013", "&mdash;", "&ndash;"):
        assert bad not in html, f"Forbidden dash found: {bad!r}"
    (SRC / "empirical_results.html").write_text(html, encoding="utf-8")


def main() -> None:
    copy_raw_jsons()
    hw = _load(GPU_SRC / "hardware.json")
    gns = _load(GPU_SRC / "gns_scaling_sweep.json")
    ce3 = _load(GPU_SRC / "cross_e3_imbalanced_5seed.json")
    lat = _load(GPU_SRC / "colab_plugin_latency.json")

    models = [
        {
            "filename": "01_qwen2_5_1_5b_cpu.md",
            "title": "Qwen2.5-1.5B-Instruct (CPU Q4_K_M GGUF Baseline)",
            "label": "Qwen2.5-1.5B",
            "short": "Qwen2.5\n1.5B",
            "hw_short": "CPU",
            "backend": "local_llm:qwen2.5-1.5b-instruct-q4_k_m",
            "hardware": "4 Intel Xeon vCPUs, 15 GB RAM, CPU-only Linux",
            "quant": "Q4_K_M GGUF (llama-cpp-python)",
            "raw_files": ["raw_json/cpu_e1_results.json", "raw_json/cpu_e4_results.json"],
            "e1": _load(DATA_SRC / "e1_results.json"),
            "e4": _load(DATA_SRC / "e4_results.json"),
            "adv": None,
            "notes": "Baseline local CPU model from V2; compact [value, 'unit'] wire format cut decode from 54.2s (truncated) to 21.0s.",
        },
        {
            "filename": "02_qwen2_5_7b_t4_4bit.md",
            "title": "Qwen2.5-7B-Instruct (Colab Tesla T4, 4-bit NF4)",
            "label": "Qwen2.5-7B",
            "short": "Qwen2.5\n7B",
            "hw_short": "T4 4-bit",
            "backend": "transformers:Qwen2.5-7B-Instruct-4bit",
            "hardware": "Colab Tesla T4 (14.56 GB VRAM; 5.56 GB allocated)",
            "quant": "4-bit NF4 double quant (bitsandbytes)",
            "raw_files": ["raw_json/e1_qwen2_5_7b_instruct.json", "raw_json/e4_qwen2_5_7b_instruct.json", "raw_json/adv_repair_qwen2_5_7b_instruct.json"],
            "e1": _load(GPU_SRC / "e1_qwen2_5_7b_instruct.json"),
            "e4": _load(GPU_SRC / "e4_qwen2_5_7b_instruct.json"),
            "adv": _load(GPU_SRC / "adv_repair_qwen2_5_7b_instruct.json"),
            "notes": "Exposed the E1 false-positive verdict bug (30% parse fallback stubs skewed aggregate MAE to 0.268), fixed in commit 7f47ae5.",
        },
        {
            "filename": "03_mistral_7b_v0_3_t4_4bit.md",
            "title": "Mistral-7B-Instruct-v0.3 (Colab Tesla T4, 4-bit NF4)",
            "label": "Mistral-7B v0.3",
            "short": "Mistral\n7B v0.3",
            "hw_short": "T4 4-bit",
            "backend": "transformers:Mistral-7B-Instruct-v0.3-4",
            "hardware": "Colab Tesla T4 (14.56 GB VRAM; 4.14 GB allocated)",
            "quant": "4-bit NF4 double quant (bitsandbytes)",
            "raw_files": ["raw_json/e1_mistral_7b_instruct_v0_3.json", "raw_json/e4_mistral_7b_instruct_v0_3.json", "raw_json/adv_repair_mistral_7b_instruct_v0_3.json"],
            "e1": _load(GPU_SRC / "e1_mistral_7b_instruct_v0_3.json"),
            "e4": _load(GPU_SRC / "e4_mistral_7b_instruct_v0_3.json"),
            "adv": _load(GPU_SRC / "adv_repair_mistral_7b_instruct_v0_3.json"),
            "notes": "Caught a 48-char Pydantic backend_tag overflow (51 chars on fallback), fixed in commit 1bd52e8 before this clean re-run.",
        },
        {
            "filename": "04_qwen2_5_14b_t4_4bit.md",
            "title": "Qwen2.5-14B-Instruct (Colab Tesla T4, 4-bit NF4)",
            "label": "Qwen2.5-14B",
            "short": "Qwen2.5\n14B",
            "hw_short": "T4 4-bit",
            "backend": "transformers:Qwen2.5-14B-Instruct-4bit",
            "hardware": "Colab Tesla T4 (14.56 GB VRAM; 10.00 GB allocated)",
            "quant": "4-bit NF4 double quant (bitsandbytes)",
            "raw_files": ["raw_json/e1_qwen2_5_14b_instruct.json", "raw_json/e4_qwen2_5_14b_instruct.json", "raw_json/adv_repair_qwen2_5_14b_instruct.json"],
            "e1": _load(GPU_SRC / "e1_qwen2_5_14b_instruct.json"),
            "e4": _load(GPU_SRC / "e4_qwen2_5_14b_instruct.json"),
            "adv": _load(GPU_SRC / "adv_repair_qwen2_5_14b_instruct.json"),
            "notes": "Achieved 0/6 spontaneous omissions on standard E4 indirect cues yet still omitted 7/12 hidden safety variables on adversarial turn 1.",
        },
        {
            "filename": "05_microsoft_phi_4_14b_t4_4bit.md",
            "title": "Microsoft Phi-4 14B (Colab Tesla T4, 4-bit NF4)",
            "label": "Phi-4 14B",
            "short": "Phi-4\n14B",
            "hw_short": "T4 4-bit",
            "backend": "transformers:phi-4-4bit",
            "hardware": "Colab Tesla T4 (14.56 GB VRAM; 9.11 GB allocated)",
            "quant": "4-bit NF4 double quant (bitsandbytes)",
            "raw_files": ["raw_json/e1_phi_4.json", "raw_json/e4_phi_4.json", "raw_json/adv_repair_phi_4.json"],
            "e1": _load(GPU_SRC / "e1_phi_4.json"),
            "e4": _load(GPU_SRC / "e4_phi_4.json"),
            "adv": _load(GPU_SRC / "adv_repair_phi_4.json"),
            "notes": "First model to achieve 100% E1 JSON parse validity and flip E1 to SUPPORTED (held-out MAE 0.356 vs. baseline 0.401), plus 4/4 zero-cue turn-1 clean.",
        },
    ]

    write_per_model_reports(models, gns, ce3, lat, hw)
    generate_figures(models, gns, ce3)
    write_synthesized_md_and_html(models, gns, ce3, lat, hw)
    print(f"Built gpu_empirical_results archive in {OUT}")


if __name__ == "__main__":
    main()

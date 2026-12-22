"""Experiment E5: Personal Intuition from Divergent Lived Histories (Table 3, Section 5.1–5.2).

Creates THREE identical copies starting from the same initial GNS core:
  - Copy A (Physics/High-Load Specialist): continuous trajectory (no resets, agency,
    consequence, accumulation) of ladder / beam / inclined-ramp experiments.
  - Copy B (Workflow/Scheduling Specialist): continuous trajectory of crew-sprint /
    overtime-fatigue / deadline-buffer experiments.
  - Copy C (Fresh Copy): zero personal experience history.

Then tests ALL THREE on the exact same held-out probe problems (both physics & workflow).
Also checks against Table 1's fixed non-learning `InstinctBaseline`.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from binding_layer.domains.scenarios import (
    make_beam_crane_scene,
    make_inclined_ramp_scene,
    make_ladder_scene,
    make_workflow_schedule_scene,
)
from binding_layer.engines.gns_core import GNSImaginationCore
from binding_layer.engines.unified_exact import UnifiedExactSimulator
from binding_layer.experiments.common import ExperimentResult
from binding_layer.schema.scene import TypedScene
from binding_layer.valuator.intuition import InstinctBaseline


def _gen_physics_scene(rng: np.random.Generator) -> TypedScene:
    t = int(rng.integers(0, 3))
    if t == 0:
        return make_ladder_scene(float(rng.uniform(55, 110)), angle_deg=float(rng.uniform(45, 76)), friction_coeff=float(rng.uniform(0.15, 0.78)))
    if t == 1:
        return make_beam_crane_scene(float(rng.uniform(600, 1800)), float(rng.uniform(0.8, 3.2)), load_limit_kn=float(rng.uniform(11, 25)))
    return make_inclined_ramp_scene(float(rng.uniform(100, 480)), float(rng.uniform(1.5, 6.0)), friction_coeff=float(rng.uniform(0.22, 0.78)))


def _gen_workflow_scene(rng: np.random.Generator) -> TypedScene:
    return make_workflow_schedule_scene(
        durations_h=[float(x) for x in rng.uniform(2.0, 6.0, size=4)],
        compression=float(rng.uniform(0.85, 1.95)),
        deadline_h=float(rng.uniform(10.0, 26.0)),
        budget_usd=float(rng.uniform(2500, 6800)),
        max_shift_h=float(rng.uniform(6.5, 12.5)),
        safety_buffer_h=float(rng.uniform(0.5, 3.5)),
    )


def _eval_core(core: GNSImaginationCore, exact: UnifiedExactSimulator, probes: List[TypedScene]) -> tuple[np.ndarray, float]:
    preds = []
    errs = []
    for sc in probes:
        pf = core.simulate(sc)
        ef = exact.simulate(sc)
        pv = np.array([pf.physical_risk, pf.formal_risk, pf.social_risk, pf.path_peak_hazard], dtype=np.float32)
        ev = np.array([ef.physical_risk, ef.formal_risk, ef.social_risk, ef.path_peak_hazard], dtype=np.float32)
        preds.append(pv)
        errs.append(float(np.mean(np.abs(pv - ev))))
    return np.stack(preds, axis=0), float(np.mean(errs))


def run_e5(seeds: List[int] | None = None, history_episodes: int = 80, probe_count: int = 24) -> ExperimentResult:
    seed_list = seeds or [7, 17, 27]
    exact = UnifiedExactSimulator()
    instinct = InstinctBaseline()

    a_phys_errs, b_phys_errs, c_phys_errs = [], [], []
    a_wf_errs, b_wf_errs, c_wf_errs = [], [], []
    ab_divs, inst_wf_errs = [], []

    for seed in seed_list:
        rng = np.random.default_rng(seed)
        # Initialize THREE IDENTICAL COPIES from the exact same weights
        copy_a = GNSImaginationCore(hidden_dim=48, num_layers=2, lr=0.004, seed=seed)
        copy_b = GNSImaginationCore(hidden_dim=48, num_layers=2, lr=0.004, seed=seed)
        copy_c = GNSImaginationCore(hidden_dim=48, num_layers=2, lr=0.004, seed=seed)
        copy_b.model.load_state_dict(copy_a.model.state_dict())
        copy_c.model.load_state_dict(copy_a.model.state_dict())

        # Continuous personal experience streams (continuity, agency, consequence, accumulation — NO resets!):
        # Copy A actively chooses & experiences high-load physics outcomes
        for _ in range(history_episodes):
            cands = [_gen_physics_scene(rng) for _ in range(2)]
            # Agency: selects the candidate with highest epistemic uncertainty to act on
            chosen = max(cands, key=lambda s: copy_a.simulate(s).uncertainty)
            outcome = exact.simulate(chosen)
            copy_a.online_update(chosen, outcome, steps=2)

        # Copy B actively chooses & experiences workflow/fatigue/scheduling outcomes
        for _ in range(history_episodes):
            cands = [_gen_workflow_scene(rng) for _ in range(2)]
            chosen = max(cands, key=lambda s: copy_b.simulate(s).uncertainty)
            outcome = exact.simulate(chosen)
            copy_b.online_update(chosen, outcome, steps=2)

        # Same held-out probes for ALL three copies
        phys_probes = [_gen_physics_scene(rng) for _ in range(probe_count)]
        wf_probes = [_gen_workflow_scene(rng) for _ in range(probe_count)]

        pa_p, ea_p = _eval_core(copy_a, exact, phys_probes)
        pb_p, eb_p = _eval_core(copy_b, exact, phys_probes)
        _, ec_p = _eval_core(copy_c, exact, phys_probes)

        pa_w, ea_w = _eval_core(copy_a, exact, wf_probes)
        pb_w, eb_w = _eval_core(copy_b, exact, wf_probes)
        _, ec_w = _eval_core(copy_c, exact, wf_probes)

        # Measure Instinct baseline error on workflow social/formal risk (blind to non-physical domains!)
        i_errs = []
        for sc in wf_probes:
            ef = exact.simulate(sc)
            ih = instinct.respond(ef)
            target_risk = max(ef.formal_risk, ef.social_risk)
            pred_risk = 0.8 if not ih.good_outcome else 0.15
            i_errs.append(abs(pred_risk - target_risk))
        inst_wf_errs.append(float(np.mean(i_errs)))

        a_phys_errs.append(ea_p)
        b_phys_errs.append(eb_p)
        c_phys_errs.append(ec_p)
        a_wf_errs.append(ea_w)
        b_wf_errs.append(eb_w)
        c_wf_errs.append(ec_w)
        ab_divs.append(float(0.5 * (np.mean(np.abs(pa_p - pb_p)) + np.mean(np.abs(pa_w - pb_w)))))

    ma_p, mb_p, mc_p = float(np.mean(a_phys_errs)), float(np.mean(b_phys_errs)), float(np.mean(c_phys_errs))
    ma_w, mb_w, mc_w = float(np.mean(a_wf_errs)), float(np.mean(b_wf_errs)), float(np.mean(c_wf_errs))
    m_div = float(np.mean(ab_divs))
    own_adv = ((mb_p - ma_p) + (ma_w - mb_w)) * 0.5
    fresh_adv = ((mc_p - ma_p) + (mc_w - mb_w)) * 0.5

    if m_div > 0.05 and ma_p < mb_p and mb_w < ma_w and ma_p < mc_p and mb_w < mc_w:
        verdict = "SUPPORTED"
        rationale = (
            f"Identical copies diverged (mean Δ={m_div:.3f}): Copy A beat B/fresh on physics "
            f"({ma_p:.3f} vs {mb_p:.3f}/{mc_p:.3f}), while Copy B beat A/fresh on workflow "
            f"({mb_w:.3f} vs {ma_w:.3f}/{mc_w:.3f})."
        )
    elif m_div > 0.02 and own_adv > 0:
        verdict = "PARTIALLY_SUPPORTED"
        rationale = f"First guesses diverged (Δ={m_div:.3f}) with partial own-domain advantage ({own_adv:.3f})."
    else:
        verdict = "REFUTED"
        rationale = f"Histories did not yield distinguishable, domain-specialized hunches (Δ={m_div:.3f})."

    return ExperimentResult(
        experiment_id="E5",
        title="Personal Intuition from Divergent Continuous Experience",
        hypothesis="Two identical copies given different continuous histories develop divergent hunches, each more accurate in the domain its own history reached than the other copy or a fresh copy.",
        verdict=verdict,
        verdict_rationale=rationale,
        backend_used="gns_core_clones + unified_exact_sim + instinct_baseline",
        metrics={
            "copy_a_vs_b_divergence": round(m_div, 4),
            "own_domain_advantage_vs_peer": round(own_adv, 4),
            "own_domain_advantage_vs_fresh": round(fresh_adv, 4),
            "copy_a_physics_mae": round(ma_p, 4),
            "copy_b_physics_mae": round(mb_p, 4),
            "fresh_physics_mae": round(mc_p, 4),
            "copy_a_workflow_mae": round(ma_w, 4),
            "copy_b_workflow_mae": round(mb_w, 4),
            "fresh_workflow_mae": round(mc_w, 4),
            "instinct_workflow_mae": round(float(np.mean(inst_wf_errs)), 4),
        },
        series={
            "comparison": {
                "physics_mae": {"Copy A (Physics History)": round(ma_p, 4), "Copy B (Workflow History)": round(mb_p, 4), "Copy C (Fresh)": round(mc_p, 4)},
                "workflow_mae": {"Copy A (Physics History)": round(ma_w, 4), "Copy B (Workflow History)": round(mb_w, 4), "Copy C (Fresh)": round(mc_w, 4)},
            }
        },
    )

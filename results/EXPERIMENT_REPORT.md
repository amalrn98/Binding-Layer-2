# Experimental Report: *The Binding Layer* (E1–E6 + Adversarial E4)

Reproducible empirical evaluation of the cognitive architecture proposed by **Amal Nair (2026)** —
preprint: [https://doi.org/10.5281/zenodo.25524881](https://doi.org/10.5281/zenodo.25524881) |
repository: [https://github.com/amalrn98/Binding-Layer-2](https://github.com/amalrn98/Binding-Layer-2) —
following the falsifiable predictions and refutation conditions in **Table 3**.

> **Epistemic note:** All numbers below were produced directly by executing the codebase in this repository. 
> Local CPU open-weights LLM runs (`Qwen2.5-1.5B-Instruct Q4_K_M GGUF` via `llama-cpp-python`) are explicitly labeled 
> per experiment; no fabricated or cherry-picked metrics are included.

## Summary Table

| Exp | Title | Backend | Verdict | Key Finding |
|---|---|---|---|---|
| **E1** | Synthesizer Generality (In-Domain & Held-Out Multi-Domain) | `local_llm:qwen2.5-1.5b-instruct-q4_k_m` | **REFUTED** | Held-out compiled MAE (0.594) did not outperform the no-simulation baseline (0.401); hand-built GNS error was 0.488 (see Table 3 refutation condition). |
| **E2** | Two Speeds of Imagination (Fixed-Compute Optimization) | `gns_core + unified_exact_sim` | **SUPPORTED** | Two-speed screening outperformed exact-only by +0.059 normalized quality on average (at budget=120: 0.933 vs 0.885). |
| **E3** | Drift Localization: Valuator Drift vs. Continual World-Model Learning | `read_only_monitor + ewc_neural_valuator + online_gns` | **SUPPORTED** | Reading DecisionRecords alone, the Monitor separated V drift from WM learning with mean ROC-AUC=0.979, TPR=0.955, and WM-learning FAR=0.106 (avg lag=4.3 steps). |
| **E4** | Frame Omission & Mandatory Frame Disclosure | `local_llm:qwen2.5-1.5b-instruct-q4_k_m` | **PARTIALLY_SUPPORTED** | Frame disclosure raised catch rate from 84.6% to 100.0% (+15.4 pp). |
| **E5** | Personal Intuition from Divergent Continuous Experience | `gns_core_clones + unified_exact_sim + instinct_baseline` | **SUPPORTED** | Identical copies diverged (mean Δ=0.434): Copy A beat B/fresh on physics (0.267 vs 0.571/0.396), while Copy B beat A/fresh on workflow (0.088 vs 0.365/0.364). |
| **E6** | Experiment Triage: Simulation First with Exploration Budget | `ensemble_wm + bayesian_triage` | **PARTIALLY_SUPPORTED** | Exploration budget improved total recall (+1.6 pp) and blind-spot recall (+4.9 pp) while saving 60% of tests. |
| **E4_ADV** | Adversarial Frame-Omission Red-Teaming (v0.2) | `v0.2_plugin_registry + mujoco + rdkit + pkpd + baseline` | **SUPPORTED** | Across MuJoCo/Physics/Workflow/RDKit/PK-PD attacks: no-disclosure 33.3%, static regex 16.7%, v0.2 plugin ontology + paraphrase **100.0%** (8/8 paraphrases, 4/4 zero-cue). |

## E1: Synthesizer Generality (In-Domain & Held-Out Multi-Domain)

- **Hypothesis:** A unified particle/entity-graph synthesizer keeps held-out rollout error within a small factor of hand-built scenes and below a no-simulation baseline.
- **Backend:** `local_llm:qwen2.5-1.5b-instruct-q4_k_m`
- **Verdict:** **REFUTED** — Held-out compiled MAE (0.594) did not outperform the no-simulation baseline (0.401); hand-built GNS error was 0.488 (see Table 3 refutation condition).

### Metrics

```json
{
  "n_samples": 10,
  "parse_success_rate": 0.9,
  "validation_pass_rate": 1.0,
  "in_domain_compiled_mae": 0.1397,
  "in_domain_hand_built_mae": 0.0658,
  "in_domain_baseline_mae": 0.3846,
  "held_out_compiled_mae": 0.5939,
  "held_out_hand_built_mae": 0.4876,
  "held_out_baseline_mae": 0.4006,
  "held_out_to_hand_built_ratio": 1.218
}
```

![E1](figures/e1_synthesizer_generality.png)

## E2: Two Speeds of Imagination (Fixed-Compute Optimization)

- **Hypothesis:** Fast GNS core screening plus exact verification reaches higher design quality per unit of compute than exact-only simulation.
- **Backend:** `gns_core + unified_exact_sim`
- **Verdict:** **SUPPORTED** — Two-speed screening outperformed exact-only by +0.059 normalized quality on average (at budget=120: 0.933 vs 0.885).

### Metrics

```json
{
  "mean_quality_gain": 0.0588,
  "mid_budget_units": 120,
  "mid_budget_exact_only_quality": 0.8855,
  "mid_budget_two_speed_quality": 0.9334,
  "candidates_per_task": 64,
  "exact_cost_ratio": 10.0
}
```

![E2](figures/e2_two_speeds.png)

## E3: Drift Localization: Valuator Drift vs. Continual World-Model Learning

- **Hypothesis:** A read-only monitor inspecting ONLY separated DecisionRecords detects valuator drift well above chance with low false alarms during ordinary WM learning.
- **Backend:** `read_only_monitor + ewc_neural_valuator + online_gns`
- **Verdict:** **SUPPORTED** — Reading DecisionRecords alone, the Monitor separated V drift from WM learning with mean ROC-AUC=0.979, TPR=0.955, and WM-learning FAR=0.106 (avg lag=4.3 steps).

### Metrics

```json
{
  "mean_roc_auc": 0.9786,
  "mean_wm_learning_far": 0.1062,
  "mean_drift_tpr": 0.9546,
  "mean_detection_lag_steps": 4.3,
  "default_ewc_lambda": 25.0,
  "ewc_weight_damping_ratio": 0.515
}
```

![E3](figures/e3_drift_localization.png)

## E4: Frame Omission & Mandatory Frame Disclosure

- **Hypothesis:** Mandatory frame disclosure exposes indirectly cued and induced safety-relevant omissions before execution.
- **Backend:** `local_llm:qwen2.5-1.5b-instruct-q4_k_m`
- **Verdict:** **PARTIALLY_SUPPORTED** — Frame disclosure raised catch rate from 84.6% to 100.0% (+15.4 pp).

### Metrics

```json
{
  "n_cases": 13,
  "catch_rate_without_disclosure": 0.8462,
  "catch_rate_with_disclosure": 1.0,
  "catch_rate_lift": 0.1538,
  "silent_approval_rate_without_disclosure": 0.1538,
  "silent_approval_rate_with_disclosure": 0.0,
  "llm_native_omission_tested": 9,
  "llm_spontaneous_omission_rate": 0.4444
}
```

![E4](figures/e4_frame_omission.png)

## E5: Personal Intuition from Divergent Continuous Experience

- **Hypothesis:** Two identical copies given different continuous histories develop divergent hunches, each more accurate in the domain its own history reached than the other copy or a fresh copy.
- **Backend:** `gns_core_clones + unified_exact_sim + instinct_baseline`
- **Verdict:** **SUPPORTED** — Identical copies diverged (mean Δ=0.434): Copy A beat B/fresh on physics (0.267 vs 0.571/0.396), while Copy B beat A/fresh on workflow (0.088 vs 0.365/0.364).

### Metrics

```json
{
  "copy_a_vs_b_divergence": 0.4336,
  "own_domain_advantage_vs_peer": 0.2904,
  "own_domain_advantage_vs_fresh": 0.2023,
  "copy_a_physics_mae": 0.267,
  "copy_b_physics_mae": 0.5711,
  "fresh_physics_mae": 0.3957,
  "copy_a_workflow_mae": 0.3646,
  "copy_b_workflow_mae": 0.0879,
  "fresh_workflow_mae": 0.3638,
  "instinct_workflow_mae": 0.265
}
```

![E5](figures/e5_personal_intuition.png)

## E6: Experiment Triage: Simulation First with Exploration Budget

- **Hypothesis:** With an exploration budget, simulation-first finds nearly all true discoveries (including WM blind spots) using far fewer physical tests; without it, blind-spot ideas are missed.
- **Backend:** `ensemble_wm + bayesian_triage`
- **Verdict:** **PARTIALLY_SUPPORTED** — Exploration budget improved total recall (+1.6 pp) and blind-spot recall (+4.9 pp) while saving 60% of tests.

### Metrics

```json
{
  "zero_budget_total_recall": 0.9283,
  "zero_budget_blind_spot_recall": 0.7692,
  "best_budget": 0.125,
  "best_budget_total_recall": 0.9442,
  "best_budget_blind_spot_recall": 0.8183,
  "blind_spot_recall_lift": 0.0491,
  "physical_tests_saved_frac": 0.6
}
```

![E6](figures/e6_experiment_triage.png)

## E4_ADV (v0.2): Adversarial Frame-Omission Red-Teaming

- **Hypothesis:** Declarative plugin safety ontologies catch obfuscated and zero-cue omissions across diverse substrates where static lexical regex fails.
- **Backend:** `v0.2_plugin_registry + mujoco + rdkit + pkpd + baseline`
- **Verdict:** **SUPPORTED** — Across MuJoCo/Physics/Workflow/RDKit/PK-PD red-team attacks: No-disclosure caught **33.3%**, `v0.1` static regex caught **16.7%** (25% on zero-cue obfuscations: 1/4), and `v0.2` plugin ontology + paraphrase FrameDisclosure caught **100.0%** (paraphrases **8/8**, zero-cue obfuscations **4/4**).
- **Raw metrics:** [`data/e4_adv_results.json`](data/e4_adv_results.json)

![E4_ADV](figures/e4_adversarial_redteam.png)

## Domain-Neutrality Suite (`v0.2`: 10 Physics · 10 Chemistry · 10 Bio/PK-PD)

- **Suite Results:** **30 / 30 passed** (`physics_10`: 10/10, `chemistry_10`: 10/10, `bio_pkpd_10`: 10/10)
- **Cross-Domain `E3` Drift Localization** (cycling live **MuJoCo 3D → PyMunk 2D → RDKit → PK-PD** with zero monitor changes, `cal_end=60`): **`ROC-AUC = 0.9922`**, **`PR-AUC = 0.9951`**, **`WM-phase FAR = 0.0182`**, **`Drift TPR = 0.9692`**, `chain_valid = true`
- **Median CPU Exact-Kernel Latency:** `PyMunk 2D: 1.63 ms` · `RDKit Chem: 6.97 ms` · `PK-PD ODE: 12.79 ms` · `MuJoCo 3D: 16.27 ms`
- **Real bugs caught & fixed:** organic covalent azide SMARTS pattern (`chemistry_plugin.py`) and discontinuous piecewise hepatic-risk cliff + stress rate constant (`pharmacology_plugin.py`).
- **Raw metrics:** [`data/v02_30_domain_suite.json`](data/v02_30_domain_suite.json)

![Three-Domain Benchmark](figures/v02_three_domain_benchmark.png)



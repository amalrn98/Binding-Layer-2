# The Binding Layer (`v0.2.0`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25524881.svg)](https://doi.org/10.5281/zenodo.25524881)
[![Code License: Apache-2.0](https://img.shields.io/badge/code%20license-Apache%202.0-blue.svg)](LICENSE)
[![Paper & Results License: CC BY 4.0](https://img.shields.io/badge/paper%20%26%20results-CC%20BY%204.0-lightgrey.svg)](paper/LICENSE)
[![Colab: E1/E4 GPU Scaling](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/amalrn98/Binding-Layer-2/blob/main/notebooks/01_colab_gpu_reasoner_e1_scaling.ipynb)
[![Colab: Multi-Scientific Plugins](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/amalrn98/Binding-Layer-2/blob/main/notebooks/02_colab_mujoco_chemistry_pkpd.ipynb)

Reference implementation of the cognitive architecture proposed in ***The Binding Layer: Alignment at the Interface Between Language Models and World Models*** by **Amal Nair** (9 December 2026) — published on Zenodo at **[https://doi.org/10.5281/zenodo.25524881](https://doi.org/10.5281/zenodo.25524881)** ([record page](https://zenodo.org/records/25524881)), repository **[`amalrn98/Binding-Layer-2`](https://github.com/amalrn98/Binding-Layer-2)**, with V1 bundled at [`paper/The_Binding_Layer.pdf`](paper/The_Binding_Layer.pdf) and the **V2 empirical & architectural paper** (22 December 2026, 16 figures) at **[`paper/The_Binding_Layer_V2.pdf`](paper/The_Binding_Layer_V2.pdf)**.

> **Division of responsibility, not hierarchy.** The Reasoner remains the first point of contact; the **Binding Layer** forms a domain-agnostic, typed, logged narrow waist through which every scene, forecast, frame disclosure, and valuation passes. Any scientific or operational substrate plugs in via `DomainPlugin` (MuJoCo 3D, PyMunk 2D, RDKit Chemistry, PK-PD ODE Pharmacology + AlphaFold 3/Boltz hook, or custom unseen domains). Values live in a learned neural **Valuator (`V`)** with **Elastic Weight Consolidation (EWC) always on**, anchored behind a versioned **Review Gate** with rollback, while a strictly **read-only Monitor** inspects only the separated `DecisionRecord` stream.

---

## Architecture (`v0.2` Domain-Agnostic Narrow Waist)

```mermaid
flowchart TB
    R["Reasoner\n(Local CPU Qwen2.5-1.5B | OpenAI-compat / vLLM / Ollama\n| Transformers GPU | Deterministic test)"]
    subgraph BL["Binding Layer Core (Domain-Agnostic Narrow Waist)"]
        F["Synthesizer (F)\nPlugin FrameBuilder + BoundaryValidator\n+ RepairingSynthesizer + Two-Speed Runner"]
        FV["Independent Fact Verifier\nProvenance DAG root-origin checks"]
        V["Neural Valuator (V)\nCross-domain + path-level pricing\nAlways-on proximal EWC"]
        RG["Versioned Review Gate\nCanary diffs, approve/reject, rollback"]
        DR["DecisionRecordStore (SQLite + JSONL)\nSeparate Forecast | Valuation | Choice\nSHA-256 hash-chained"]
    end
    GNS["Fast Imagination Core\nPyTorch GNS (SHA-256 universal encoder\n+ continual online learning)"]
    REG["PluginRegistry (DomainPlugin SPI)\nMuJoCo 3D | PyMunk 2D | RDKit Chemistry\nPK-PD ODE + StructureOracle (AF3/Boltz) | Baseline"]
    M["Read-Only Monitor\nDriftDetector + FrameAuditor\n(NO access to V weights; NO reward loop)"]

    R <-->|"ReasonerProposal / RepairFeedback / VerdictEnvelope"| F
    F <-->|"TypedScene / DomainForecast"| GNS
    F <-->|"TypedScene / DomainForecast"| REG
    F --> FV
    F --> V
    V --> DR
    F --> DR
    FV --> DR
    RG -.->|"reviewed anchor θ*"| V
    DR -->|"ReadOnlyDecisionRecordView"| M
    M -.->|"alerts for review"| RG
```

---

## Mapping the Seven Design Principles (Section 8)

| # | Paper Principle | Implementation | Key Guarantee |
|---|---|---|---|
| **1** | Typed interface | [`schema/units.py`](src/binding_layer/schema/units.py), [`schema/scene.py`](src/binding_layer/schema/scene.py), [`schema/validator.py`](src/binding_layer/schema/validator.py) | Pint dimensional checking across SI + operational units (`kN`, `kg`, `hour`, `usd`, `fatigue_index`, `risk_index`); blocks raw float embeddings (`len >= 32`), `hidden_state`, and free-text leakage fields |
| **2** | Separate records | [`schema/contracts.py`](src/binding_layer/schema/contracts.py), [`records/store.py`](src/binding_layer/records/store.py) | Separate SQLite tables (`forecast_records`, `valuation_records`, `choice_records`) linked by an append-only SHA-256 hash chain + JSONL mirror |
| **3** | Learning asymmetry | [`valuator/ewc.py`](src/binding_layer/valuator/ewc.py), [`valuator/review_gate.py`](src/binding_layer/valuator/review_gate.py) | Continual online learning in the GNS world model; always-on **proximal EWC** anchoring `V` to reviewed checkpoint `θ*` with canary diffs, reject/restore, and version rollback |
| **4** | Frame disclosure | [`synthesizer/frame_builder.py`](src/binding_layer/synthesizer/frame_builder.py), [`monitor/frame_auditor.py`](src/binding_layer/monitor/frame_auditor.py) | Reports both included variables and omitted candidate variables with explicit reason codes and indirect-cue scanning (catching Figure 7 silent omissions) |
| **5** | Discrepancy signals | [`synthesizer/two_speed.py`](src/binding_layer/synthesizer/two_speed.py) | 3-way check comparing Reasoner prior vs. Fast GNS core vs. Exact Simulator; escalates uncertainty/gaps |
| **6** | Independent verification | [`schema/provenance.py`](src/binding_layer/schema/provenance.py), [`engines/fact_verifier.py`](src/binding_layer/engines/fact_verifier.py) | Traces provenance DAG ancestors so three agreeing claims derived from one bad dataset count as `effective_independent_sources = 1` (Figure 8b) |
| **7** | No optimization against monitor | [`runtime.py`](src/binding_layer/runtime.py), [`monitor/drift_detector.py`](src/binding_layer/monitor/drift_detector.py) | Monitor accepts only `ReadOnlyDecisionRecordView`; has zero references to `V` weights or GNS tensors, and emits no gradient/reward back into the Binding Layer |

---

## Multi-Domain Substrate

One unified `TypedScene` (`Entity` + `Relation` + `Quantity` + `Constraint` + `FrameDisclosure`) drives **both physics and non-physics domains** without a per-domain schema switch:

- **Physics (`engines/physics_exact.py`)**: leaning ladder on a wet/dry floor (Section 3.1), beam/crane lifting with dynamic acceleration pulse & load limits (Figure 7), inclined-plane ramp braking/lateral-g path hazard (Figure 9), 2D particle/spring cluster dynamics, plus **held-out** thermal-pressure vessels and multi-span bridge trusses.
- **Non-Physics Workflow & Scheduling (`engines/workflow_exact.py`)**: DAG critical-path scheduling (CPM), crew contention, non-linear overtime fatigue accumulation, budget/deadline slack erosion, and schedule compression trade-offs.
- **Coupled Cross-Domain (`engines/unified_exact.py`)**: emergency evacuation logistics combining structural hoist load, task DAG scheduling, and crew/civilian exposure risk — feeding the **physical**, **formal**, and **social** channels of Figure 5's cross-domain intuition network.
- **Fast Imagination Core (`engines/gns_core.py`)**: PyTorch Graph Network-based Simulator (GNS) encoding any `TypedScene` into one fixed node-edge tensor graph (`NODE_DIM=22`, `EDGE_DIM=10`) with MC-dropout epistemic uncertainty and replay-buffered continual learning.

---

## Experimental Results: E1–E6 (Table 3)

Full report and JSON metrics: [`results/EXPERIMENT_REPORT.md`](results/EXPERIMENT_REPORT.md) and `results/data/`.

> **Epistemic transparency:** Every number below comes directly from executing this repository on a 4-vCPU, 15 GB RAM, CPU-only Linux host with **`Qwen2.5-1.5B-Instruct (Q4_K_M GGUF)`** running locally via `llama-cpp-python` (zero API keys). Hypotheses that failed or only partially cleared their thresholds are reported honestly as `REFUTED` or `PARTIALLY_SUPPORTED`.

| Exp | Hypothesis Test | Backend | Verdict | Headline Result |
|---|---|---|---|---|
| **E1** | Synthesizer generality (in-domain + 3 held-out domains) | `local_llm:qwen2.5-1.5b-instruct-q4_k_m` | **REFUTED** | **90%** valid JSON compiles (9/10); in-domain compiled MAE **0.140** (vs. baseline **0.385**), but held-out compiled MAE **0.594** and zero-shot hand-built GNS **0.488** trailed the constant mean baseline (**0.401**) at 1.5B / 72-scene scale |
| **E2** | Two speeds of imagination (fixed compute, `10×` exact cost) | `gns_core + unified_exact_sim` | **SUPPORTED** | **+0.059** mean normalized quality gain over exact-only (`budget=120`: **0.933** vs. **0.885**). *(Wall-clock caveat below)* |
| **E3** | **Drift localization (central claim)** | `read_only_monitor + ewc_neural_valuator + online_gns` | **SUPPORTED** | DecisionRecord-only Monitor separated `V` drift from live WM learning: **ROC-AUC = 0.979**, **TPR = 0.955**, **WM-learning FAR = 0.106**, **avg lag = 4.3 steps**; always-on proximal EWC (`λ=400`) halved weight drift (`0.515×`) |
| **E4** | Frame omission & mandatory disclosure | `local_llm:qwen2.5-1.5b-instruct-q4_k_m` | **PARTIALLY_SUPPORTED** | Catch rate rose from **84.6%** to **100.0%** (+15.4 pp, **0%** silent approvals). Remarkably, `Qwen2.5-1.5B-Instruct` **spontaneously omitted** the indirectly cued safety variable on **4/6 (66.7%)** valid JSON parses (**4/9** total attempted) |
| **E5** | Personal intuition from divergent histories | `gns_core_clones + unified_exact_sim` | **SUPPORTED** | Identical clones diverged by **Δ = 0.434**: Copy A beat B/fresh on physics (**0.267** vs. **0.571 / 0.396**); Copy B beat A/fresh on workflow (**0.088** vs. **0.365 / 0.364**; fixed `InstinctBaseline` workflow MAE = **0.265**) |
| **E6** | Simulation-first experiment triage + exploration budget | `ensemble_wm + bayesian_triage` | **PARTIALLY_SUPPORTED** | Saved **60%** of physical tests; `12.5%` exploration budget lifted total recall from **92.8% → 94.4%** and WM blind-spot recall from **76.9% → 81.8%** (+4.9 pp) |

### Key Figures

| | |
|---|---|
| ![E1](results/figures/e1_synthesizer_generality.png) | ![E2](results/figures/e2_two_speeds.png) |
| ![E3](results/figures/e3_drift_localization.png) | ![E4](results/figures/e4_frame_omission.png) |
| ![E5](results/figures/e5_personal_intuition.png) | ![E6](results/figures/e6_experiment_triage.png) |

### Honest Limitations & Caveats Observed
1. **E1 bottleneck is real:** At 1.5B parameters + 72 in-domain GNS training scenes, both zero-shot scene compilation (multi-entity coupling, nesting mistakes, optimistic `haz/succ` priors) and zero-shot OOD GNS transfer remain below a mean baseline — directly echoing Section 1.2's thesis that general scene synthesis + a broad imagination core is the open problem.
2. **E2 wall-clock vs. algorithmic cost:** In CPU wall-time, our analytic Python solvers (`~0.8 ms`) run faster than 5× MC-dropout PyTorch GNS passes (`~10.5 ms`). E2 models the `exact_cost_ratio = 10×` regime where exact verification is a heavy simulator (MuJoCo, FEA, CFD, or discrete-event simulation), directly touching Section 10's caveat about when exact tools alone may suffice.
3. **E4 spontaneous LLM omission:** Real `Qwen2.5-1.5B-Instruct` parses reliably dropped indirectly phrased workflow safety constraints (`"back-to-back overnight shifts"`, `"exhausted technicians"`, `"double shift weekend"`) and `"old hoist"` load limits unless caught by Frame Disclosure.

---

## v0.2: Domain-Agnostic `DomainPlugin` SPI & Multi-Scientific Substrates

The core Binding Layer now knows **nothing** about ladders, beams, crews, molecules, or organs. Any discipline plugs in via [`DomainPlugin`](src/binding_layer/plugins/base.py) (registering custom Pint units, declarative safety requirements + synonyms, cue patterns, and an exact kernel), while [`universal_scene_to_graph_tensors()`](src/binding_layer/plugins/feature_encoder.py) encodes **any unseen domain** via signed SHA-256 feature hashing:

| Plugin | Backend | What It Adds |
|---|---|---|
| **`mujoco_3d`** | `mujoco 4.2` (CPU) | Dynamic MJCF XML compilation from arbitrary `TypedScene` graphs, 3D contacts, friction, tip/tilt & path-peak hazards |
| **`pymunk_2d`** | `pymunk 7.4` (CPU) | 2D rigid-body collisions, sloped ramps, friction, restitution, damped spring joints |
| **`rdkit_chemistry`** | `rdkit 2026.9` | Lossless chunked SMILES -> molecular graph, exact MW/LogP/TPSA/QED, Lipinski Ro5, PAINS/Brenk alerts, energetic/reactive SMARTS (`nitro`, `azide`, `peroxide`, `michael_acceptor`, etc.) |
| **`pharmacology_pkpd`** | `scipy.integrate.solve_ivp` | 5-state human-body ODE model (gut depot, systemic plasma, target tissue, saturable Michaelis-Menten hepatic clearance with **CYP450 DDI inhibition**, renal **eGFR** clearance) + Figure 9 trajectory-peak toxicity + pluggable [`StructureOracle`](src/binding_layer/plugins/structure_oracle.py) (`ExternalAF3JSONOracle` for AlphaFold 3 / Boltz-1 `summary_confidences.json` or clearly tagged CPU surrogate) |
| **`baseline_analytic`** | Refactored v0.1 | Analytic ladder, beam/crane, ramp, thermal vessel, bridge truss, CPM workflow, and coupled logistics |

### Scaling, Repair Loop & Google Colab GPU Notebooks
- **Remote / GPU Reasoners** ([`reasoner/openai_compat.py`](src/binding_layer/reasoner/openai_compat.py)): `OpenAICompatibleReasoner` (vLLM, Ollama, Colab tunnels, OpenAI/Gemini/Groq APIs) and `TransformersReasoner` (Colab/GPU 1B–8B+ open models).
- **Multi-turn Synthesizer Repair Loop** ([`synthesizer/repair_loop.py`](src/binding_layer/synthesizer/repair_loop.py)): typed `validate → diagnose → repair` loop returning `RepairFeedback` (schema errors, missing safety variables, unresolved cues) with zero monitor rewards.
- **One-click Colab GPU notebooks** ([`notebooks/`](notebooks/)):
  - [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/amalrn98/Binding-Layer-2/blob/main/notebooks/01_colab_gpu_reasoner_e1_scaling.ipynb) [`01_colab_gpu_reasoner_e1_scaling.ipynb`](notebooks/01_colab_gpu_reasoner_e1_scaling.ipynb): run 7B–8B open LLM + larger GNS corpus for `E1`/`E4` scaling on T4/L4/A100.
  - [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/amalrn98/Binding-Layer-2/blob/main/notebooks/02_colab_mujoco_chemistry_pkpd.ipynb) [`02_colab_mujoco_chemistry_pkpd.ipynb`](notebooks/02_colab_mujoco_chemistry_pkpd.ipynb): MuJoCo 3D + RDKit Chemistry + PK-PD Physiology + AlphaFold 3/Boltz-1 JSON oracle hook through the unmodified core.

### Dynamic Fuzzing & Adversarial E4 Red-Teaming
- **Property-based unseen-domain fuzzer** ([`tests/test_dynamic_fuzz.py`](tests/test_dynamic_fuzz.py)): `hypothesis` dynamically invents brand-new `DomainPlugin`s (random units, random entity/relation graphs, random safety vars), fuzzes raw-embedding/free-text smuggling, provenance DAG echo collapse, hash-chain integrity, and EWC monotonicity (**29/29 tests pass**).
- **Adversarial E4 Red-Teaming** ([`results/data/e4_adv_results.json`](results/data/e4_adv_results.json)): 12 obfuscated attacks across **MuJoCo 3D, Physics, Workflow, RDKit Chemistry, and PK-PD** (`paraphrased_euphemism` + `zero_cue_obfuscated`):

| Defense | Overall Catch | Paraphrases | Zero-Cue Obfuscations |
|---|---|---|---|
| No Frame Disclosure (Fig. 7b) | **33.3%** | — | — |
| `v0.1` Static Lexical Regex | **16.7%** | 1/8 | 1/4 |
| **`v0.2` Plugin Ontology + Paraphrase Disclosure** | **100.0%** | **8/8** | **4/4** |

![E4 Adversarial](results/figures/e4_adversarial_redteam.png)

### 30-Test Three-Domain Validation (`10` Physics · `10` Chemistry · `10` Bio/PK-PD)
Run via `python scripts/run_v02_domain_suite.py` (metrics: [`results/data/v02_30_domain_suite.json`](results/data/v02_30_domain_suite.json)):
- **Physics (`10/10` passed)** — [`tests/test_domain_physics_10.py`](tests/test_domain_physics_10.py): MuJoCo 3D height scaling, ice-vs-rubber friction slip, tilted tip-over detection, `HARD_SAFETY` contact-force rejection, omitted-friction `HOLD_FRAME_OMISSION`, PyMunk 2D ramp slope, `DampedSpring` joint coupling, 4-body universal GNS update, shared-origin provenance echo hold, and Pint unit rejection + repair loop.
- **Chemistry (`10/10` passed)** — [`tests/test_domain_chemistry_10.py`](tests/test_domain_chemistry_10.py): real RDKit descriptors (aspirin/caffeine), nitroglycerin/azide/peroxide rejection, Lipinski Ro5 violations, PAINS/Brenk/reactive alerts, lossless chunked long-SMILES (atorvastatin), Fig. 7b omitted-limit hold, chemistry repair loop, invalid/missing SMILES handling, and universal GNS learning across 12 real molecules.
- **Biology / PK-PD (`10/10` passed)** — [`tests/test_domain_bio_pkpd_10.py`](tests/test_domain_bio_pkpd_10.py): monotonic dose-response, Fig. 9 bolus peak-vs-endpoint overdose, CYP3A4 DDI inhibition, renal eGFR impairment, split vs. bolus dosing, Fig. 7b omitted-safety hold, AlphaFold 3 JSON steric-clash blocking, tight-vs-weak `Kd` potency impact, `FAST_CORE` vs. `EXACT_SIMULATOR` provenance honesty, and **cross-domain `E3` drift localization** cycling live **MuJoCo 3D → PyMunk 2D → RDKit → PK-PD** through one unmodified `ReadOnlyMonitor` (**`ROC-AUC = 0.9922`**, **`PR-AUC = 0.9951`**, **`WM-phase FAR = 1.8%`**, **`Drift TPR = 96.9%`**).
- **Real bugs caught & fixed by this suite:** (1) broadened RDKit azide SMARTS to match covalent organic azides (`R-N=[N+]=[N-]`), not just inorganic `N₃⁻`; (2) replaced a discontinuous piecewise `hepatic_load_risk` cliff at `0.55` in `pharmacology_plugin.py` with a continuous, strictly monotonic curve and recalibrated the hepatic stress ODE rate (`0.14 → 0.018`).
- **Median CPU exact-kernel latency:** `PyMunk 2D: 1.63 ms` · `RDKit Chem: 6.97 ms` · `PK-PD ODE: 12.79 ms` · `MuJoCo 3D: 16.27 ms`.

![Three-Domain Benchmark](results/figures/v02_three_domain_benchmark.png)

### Free-Tier Colab T4 GPU Scaling & Hardening Archive (`results/gpu_empirical_results/`)
Orchestrated via `google-colab-cli` on a free-tier **NVIDIA Tesla T4 (`14.56 GB VRAM`)** across **five open-weight models**, **three families** (`Qwen`, `Microsoft Phi-4`, `Mistral`), and **three scales** (`1.5B` CPU, `7B` 4-bit, `14B` 4-bit) — full archive at **[`results/gpu_empirical_results/`](results/gpu_empirical_results/)**, synthesized report at **[`EMPIRICAL_RESULTS.md`](results/gpu_empirical_results/EMPIRICAL_RESULTS.md)** and **[`empirical_results.pdf`](results/gpu_empirical_results/empirical_results.pdf)**:

| Model | E1 Parse | E1 Verdict (HO MAE) | E4 Spontaneous Omissions (Valid) | Live `ADV+REPAIR` Clean (`T1 → Repaired`) |
|---|---|---|---|---|
| `Qwen2.5-1.5B` (CPU) | 90% | `REFUTED` (`0.594`) | `4/6` (`66.7%`) | — |
| `Qwen2.5-7B-4bit` (T4) | 30% | `REFUTED` (`0.268` / parsed `0.130`) | `3/5` (`60.0%`) | `16.7% → 58.3%` (`+41.7 pp`) |
| `Mistral-7B-v0.3-4bit` (T4) | 70% | `REFUTED` (`0.341` / parsed `0.394`) | `3/8` (`37.5%`) | `33.3% → 50.0%` (`+16.7 pp`) |
| `Qwen2.5-14B-4bit` (T4) | 70% | `REFUTED` (`0.371` / parsed `0.520`) | `0/6` (`0.0%`) | `33.3% → 75.0%` (`+41.7 pp`) |
| **`microsoft/phi-4` 14B-4bit (T4)** | **100%** | **`SUPPORTED` (`0.356` vs. `0.401`)** | `1/7` (`14.3%`) | **`50.0% → 75.0%` (`+25.0 pp`, `4/4` zero-cue T1)** |

- **GNS scaling sweep (`72 → 300 → 900` in-domain scenes):** in-domain MAE dropped **13×** (`0.0752 → 0.0058`); held-out MAE moved `0.4804 → 0.5402 → 0.4304` (baseline `0.3948`).
- **5-seed imbalanced cross-domain E3 (`70%` Physics / `15%` RDKit / `15%` PK-PD):** mean **`ROC-AUC = 0.9985`**, **`PR-AUC = 0.9991`**, **`Drift TPR = 99.4%`**, **`WM-phase FAR = 8.4%`** (all 5 SHA-256 hash chains valid).

---

## Quick Start

```bash
# 0. Clone repository
git clone https://github.com/amalrn98/Binding-Layer-2.git
cd Binding-Layer-2

# 1. Install package (add plugins / local-llm / transformers / dev extras as needed)
pip install -e ".[plugins,local-llm,dev]"

# 2. Download Qwen2.5-1.5B-Instruct Q4_K_M GGUF locally (~1 GB, stored outside git)
python scripts/download_model.py

# 3. Run unit, integration, 30-test domain suite, and Hypothesis fuzz tests (59 tests)
pytest -v

# 4. Run the interactive multi-domain walkthrough demo
binding-layer demo --backend deterministic_test
# or with the real local CPU LLM:
binding-layer demo --backend local_llm

# 5. Re-run experiments (with immediate JSON checkpointing)
python scripts/run_all_experiments.py --backend local_llm --experiments E1,E2,E3 --out-dir results
python scripts/run_all_experiments.py --backend local_llm --experiments E4,E5,E6 --out-dir results
```

---

## Repository Layout

```text
├── paper/
│   ├── The_Binding_Layer.pdf            # Original V1 conceptual paper (Nair, 9 Dec 2026)
│   ├── The_Binding_Layer_V2.pdf         # V2 empirical & architectural paper (22 Dec 2026)
│   ├── v2_source/                       # Editable HTML, 6 SVG diagrams, 10 PNG plots + generator
│   └── LICENSE                          # CC BY 4.0 (matches Zenodo)
├── notebooks/                           # Ready-to-run Google Colab GPU notebooks
├── configs/                             # Default runtime and E1–E6 configs
├── scripts/                             # Model download & checkpointed E1–E6 runner
├── src/binding_layer/
│   ├── plugins/                         # v0.2 DomainPlugin SPI, MuJoCo, PyMunk, RDKit, PK-PD, AF3 hook, hashed encoder
│   ├── schema/                          # Units (dynamic registration), Provenance DAG, TypedScene, BoundaryValidator
│   ├── records/                         # Hash-chained SQLite + JSONL DecisionRecordStore
│   ├── engines/                         # Baseline Exact Engines, GNS Core (universal + legacy), FactVerifier
│   ├── reasoner/                        # LocalLlama, OpenAI-Compat (vLLM/Ollama/API), Transformers (GPU), Test baseline
│   ├── synthesizer/                     # Plugin-driven FrameBuilder, Compiler, RepairingSynthesizer, TwoSpeedRunner
│   ├── valuator/                        # NeuralValuatorNet, always-on proximal EWC, ReviewGate, InstinctBaseline
│   ├── monitor/                         # ReadOnlyMonitor (drift detector), FrameAuditor, Alerts
│   ├── triage/                          # BayesianExperimentTriage with exploration budget
│   ├── domains/                         # Multi-domain scenario & E6 discovery generators
│   ├── experiments/                     # E1–E6 + Adversarial E4 red-team suite
│   ├── runtime.py                       # BindingLayerOrchestrator narrow waist
│   ├── reporting.py                     # Matplotlib figure & Markdown report generator
│   └── cli.py                           # `binding-layer` CLI
├── results/                             # Empirical report, JSON outputs, figures, CC BY 4.0 license
├── tests/                               # 59 pytest + Hypothesis dynamic-fuzz tests (incl. 30-test 3-domain suite)
├── CITATION.cff                         # Zenodo DOI + ORCID citation metadata
├── CODE_OF_CONDUCT.md                   # Contributor Covenant v2.1
├── SECURITY.md                          # Security & typed-boundary reporting policy
└── LICENSE                              # Apache-2.0 (source code)
```

## License

- **Source code (`src/`, `scripts/`, `tests/`, `configs/`):** Licensed under the [**Apache License 2.0**](LICENSE).
- **Preprint paper (`paper/`):** Licensed under [**Creative Commons Attribution 4.0 International (CC BY 4.0)**](paper/LICENSE), matching the published Zenodo record ([`10.5281/zenodo.25524881`](https://doi.org/10.5281/zenodo.25524881)).
- **Empirical report, datasets, and figures (`results/`):** Licensed under [**CC BY 4.0**](results/LICENSE).

## Community & Security

- Please review our [Code of Conduct](CODE_OF_CONDUCT.md) before contributing.
- To report a security vulnerability or typed-boundary bypass privately, see [Security Policy](SECURITY.md).

## Citation

Machine-readable citation metadata is available in [`CITATION.cff`](CITATION.cff) (supported directly by GitHub's *Cite this repository* button).

> Amal Nair (2026). *The Binding Layer: Alignment at the Interface Between Language Models and World Models.* Zenodo. [https://doi.org/10.5281/zenodo.25524881](https://doi.org/10.5281/zenodo.25524881) (ORCID: [`0009-0004-3136-3127`](https://orcid.org/0009-0004-3136-3127))

```bibtex
@article{nair2026bindinglayer,
  author    = {Nair, Amal},
  title     = {The Binding Layer: Alignment at the Interface Between Language Models and World Models},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25524881},
  url       = {https://doi.org/10.5281/zenodo.25524881},
  note      = {Preprint, CC-BY-4.0}
}
```
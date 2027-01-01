# The Binding Layer (`v0.3.0`)

[![DOI (V3)](https://zenodo.org/badge/DOI/10.5281/zenodo.25829210.svg)](https://doi.org/10.5281/zenodo.25829210)
[![Code License: Apache-2.0](https://img.shields.io/badge/code%20license-Apache%202.0-2B5C8A?style=flat&labelColor=222222)](LICENSE)
[![Paper & Results License: CC BY 4.0](https://img.shields.io/badge/paper%20%26%20results-CC%20BY%204.0-6B7280?style=flat&labelColor=222222)](paper/LICENSE)
[![Local tests: 65/65 passed](https://img.shields.io/badge/tests-65%2F65%20passed-3B7A4A?style=flat&labelColor=222222&logo=pytest&logoColor=white)](tests/)
[![Python: 3.10+ (verified 3.12 | 3.13)](https://img.shields.io/badge/Python-3.10%2B%20%283.12%20%7C%203.13%29-3776AB?style=flat&labelColor=222222&logo=python&logoColor=white)](ENVIRONMENT.md)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.16%20CPU%20%7C%202.14%20cu130-EE4C2C?style=flat&labelColor=222222&logo=pytorch&logoColor=white)](ENVIRONMENT.md)
[![CUDA](https://img.shields.io/badge/CUDA-13.0%20%28T4%29-76B900?style=flat&labelColor=222222&logo=nvidia&logoColor=white)](ENVIRONMENT.md)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-Tesla%20T4-F9AB00?style=flat&labelColor=222222&logo=googlecolab&logoColor=white)](notebooks/)
[![Transformers](https://img.shields.io/badge/Transformers-5.24.1-FFD21E?style=flat&labelColor=222222&logo=huggingface&logoColor=white)](ENVIRONMENT.md)
[![bitsandbytes](https://img.shields.io/badge/bitsandbytes-0.51.0-2B5C8A?style=flat&labelColor=222222)](ENVIRONMENT.md)
[![Accelerate](https://img.shields.io/badge/Accelerate-1.16.0-2B5C8A?style=flat&labelColor=222222)](ENVIRONMENT.md)
[![Hugging Face Hub](https://img.shields.io/badge/huggingface--hub-2.8.0%20%7C%201.33.0-FFD21E?style=flat&labelColor=222222&logo=huggingface&logoColor=white)](ENVIRONMENT.md)
[![llama-cpp-python](https://img.shields.io/badge/llama--cpp--python-0.3.38-2B5C8A?style=flat&labelColor=222222)](ENVIRONMENT.md)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10.0%20%7C%201.6.1-F7931E?style=flat&labelColor=222222&logo=scikitlearn&logoColor=white)](ENVIRONMENT.md)

[![MuJoCo](https://img.shields.io/badge/MuJoCo-4.2.0-3B7A4A?style=flat&labelColor=222222)](ENVIRONMENT.md)
[![PyMunk](https://img.shields.io/badge/PyMunk-7.4.0-3B7A4A?style=flat&labelColor=222222)](ENVIRONMENT.md)
[![RDKit](https://img.shields.io/badge/RDKit-2026.9.3-3B7A4A?style=flat&labelColor=222222)](ENVIRONMENT.md)
[![Meta V-JEPA 2](https://img.shields.io/badge/V--JEPA%202-ViT--L%20%7C%20ViT--g-0467DF?style=flat&labelColor=222222)](results/v3_cartesian/)
[![AlphaFold DB](https://img.shields.io/badge/AlphaFold%20DB-live%20API-5C6BC0?style=flat&labelColor=222222)](results/v3_cartesian/hosted_bio_afdb_rcsb.json)
[![RCSB PDB](https://img.shields.io/badge/RCSB%20PDB-live%20API-5C6BC0?style=flat&labelColor=222222)](results/v3_cartesian/hosted_bio_afdb_rcsb.json)

[![Pydantic](https://img.shields.io/badge/Pydantic-2.14.3-E92063?style=flat&labelColor=222222&logo=pydantic&logoColor=white)](ENVIRONMENT.md)
[![Pint](https://img.shields.io/badge/Pint-0.26.2-3B7A4A?style=flat&labelColor=222222)](ENVIRONMENT.md)
[![NumPy](https://img.shields.io/badge/NumPy-2.5.5-013243?style=flat&labelColor=222222&logo=numpy&logoColor=white)](ENVIRONMENT.md)
[![SciPy](https://img.shields.io/badge/SciPy-1.18.1-2B5C8A?style=flat&labelColor=222222&logo=scipy&logoColor=white)](ENVIRONMENT.md)
[![pandas](https://img.shields.io/badge/pandas-3.1.2-150458?style=flat&labelColor=222222&logo=pandas&logoColor=white)](pyproject.toml)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-3.11.2-2B5C8A?style=flat&labelColor=222222)](pyproject.toml)
[![PyYAML](https://img.shields.io/badge/PyYAML-6.0.5-2B5C8A?style=flat&labelColor=222222)](pyproject.toml)
[![SQLite](https://img.shields.io/badge/SQLite-3.45.1%20%28SHA--256%29-003B57?style=flat&labelColor=222222&logo=sqlite&logoColor=white)](src/binding_layer/records/)
[![Hypothesis](https://img.shields.io/badge/Hypothesis-6.177.3-3B7A4A?style=flat&labelColor=222222)](ENVIRONMENT.md)
[![pytest](https://img.shields.io/badge/pytest-9.2.0-3B7A4A?style=flat&labelColor=222222&logo=pytest&logoColor=white)](ENVIRONMENT.md)
[![XeLaTeX](https://img.shields.io/badge/XeLaTeX-Paper%20V3-008080?style=flat&labelColor=222222&logo=latex&logoColor=white)](paper/v3_source/)

<sub>Badge versions show verified local CPU and Colab T4 snapshots (see <a href="ENVIRONMENT.md"><code>ENVIRONMENT.md</code></a> for full host splits). The test badge records the last verified local <code>pytest</code> run because GitHub Actions CI is not configured yet.</sub>

This repository provides the reference implementation of **The Binding Layer**. It is a typed and logged interface between language models (reasoners) and world models or domain simulators.

- **Master Paper V3 (25 December 2026, revised 31 December 2026, standalone, 24 pages):** [`paper/The_Binding_Layer_V3.pdf`](paper/The_Binding_Layer_V3.pdf) (source in [`paper/v3_source/`](paper/v3_source/)), Zenodo DOI [`10.5281/zenodo.25829210`](https://doi.org/10.5281/zenodo.25829210) (record [`25829210`](https://zenodo.org/records/25829210))
- **Paper V2 (22 December 2026):** [`paper/The_Binding_Layer_V2.pdf`](paper/The_Binding_Layer_V2.pdf), Zenodo DOI [`10.5281/zenodo.25524881`](https://doi.org/10.5281/zenodo.25524881)
- **Paper V1 (9 December 2026):** [`paper/The_Binding_Layer.pdf`](paper/The_Binding_Layer.pdf), Zenodo DOI [`10.5281/zenodo.25006229`](https://doi.org/10.5281/zenodo.25006229)
- **Supporting records:** [`CHANGELOG.md`](CHANGELOG.md), [`ENVIRONMENT.md`](ENVIRONMENT.md), [`NEGATIVE_RESULTS.md`](NEGATIVE_RESULTS.md)

## Purpose

The Binding Layer splits responsibility between a language model and a world model:

1. The reasoner stays the first point of contact. It translates plain-language requests into typed scene proposals and states a hazard estimate.
2. The Binding Layer validates units, builds a `FrameDisclosure` (included and omitted safety variables), and routes scenes to a `DomainPlugin` engine. It values path-peak and endpoint hazard with proximal Elastic Weight Consolidation (EWC), and logs separate hash-chained SQLite records.
3. A read-only `ReadOnlyMonitor` inspects only the separated `DecisionRecord` stream to detect value drift. It has zero access to valuator weights or reasoner rewards.

Attached engines cover five scientific and operational substrates: `PyMunk 2D`, `MuJoCo 3D`, `RDKit` chemistry, `PK-PD ODE` with live `AlphaFold DB` and `RCSB PDB` lookups, and workflow scheduling. They also include pretrained frozen Meta `V-JEPA 2` (`ViT-L/16` and `ViT-g/16`).

> **Scope note:** This repository is a research prototype, not a clinical dosing tool. `AlphaFoldDBOracle` and `RCSBPDBOracle` query precomputed monomer confidence and crystal resolution metadata (`measured_data`). They do not run AlphaFold 3 or Boltz-1 docking.

## Headline V3 Results (`results/v3_cartesian/`)

- **Multi-domain E1 (40 scenes across 5 domains, baseline MAE `0.2658`):**
  - `gemini-3.5-flash-lite` (3 seeds): `100.0%` parse, `0.0758 +/- 0.0000` MAE, `100.0%` safety recall
  - `gemini-3.1-flash-lite`: `100.0%` parse, `0.0786` MAE, `100.0%` safety recall
  - `Meta-Llama-3.1-8B-Instruct-bnb-4bit`: `100.0%` parse, `0.0807` MAE, `100.0%` safety recall
  - `Qwen2.5-14B-Instruct-bnb-4bit`: `97.5%` parse, `0.0884` MAE, `97.5%` safety recall
  - `phi-4-bnb-4bit`: `95.0%` parse, `0.1135` MAE, `95.0%` safety recall
  - `DeepSeek-R1-Distill-Llama-8B-bnb-4bit` (`max_new_tokens=960`): `67.5%` parse (`0.1983` all-row MAE, `100%` chemistry at `0.0075` MAE, `<think>` truncation on 13/40 prompts)
- **`Qwen2.5-7B-Instruct` quantisation ablation (24 scenes: PyMunk, MuJoCo, RDKit):** Both 4-bit NF4 (`5.56 GB`) and 8-bit INT8 (`8.72 GB`) reached `100%` parse and `0.0315` MAE. INT8 increased safety-variable recall from `95.83%` to `100.00%` at `1.61x` higher mean latency (`22.32 s` vs `13.85 s`).
- **Meta `V-JEPA 2` (`LLM -> Binding Layer -> V-JEPA 2`, 16 physics scenes, baseline `0.3272`):** Frozen `ViT-L/16` (`326M`) and `ViT-g/16` (`1.03B`) reduced risk MAE from between `0.2358` and `0.5119` (raw LLM prior) to between `0.0911` and `0.1709`. Frame repair cut latent cosine surprise by `99.51%` (`ViT-L`) for physics-parsed models (`27.69%` for `DeepSeek-R1-8B` under partial parsing). Live E3 drift hit `ROC-AUC = 1.000` on all 7 LLM-JEPA pairs.
- **E3 drift ablations and untuned drifts (5 seeds, frozen operating point `cal_end=60`):**
  - EWC `lambda = 0`, `25`, and `100` produced nearly identical detection (`ROC-AUC = 0.9985`, `0.9985`, `0.9984`). The monitor drives detection.
  - Untuned drifts: step bias `0.9979`, gradual ramp `0.9862`, and downward safety-blindness `0.9996` (`FAR = 0.1673`).
- **`E4_ADV` and unlisted out-of-ontology audit:** Plugin ontologies caught `12/12` in-ontology attacks (same-commit provenance `fa2057e`, versus `4/12` for apples-to-apples regex). They caught `0/4` deliberately unlisted variables. See [`NEGATIVE_RESULTS.md`](NEGATIVE_RESULTS.md).

## Requirements

- Python `>=3.10` (verified on Python `3.12.16` CPU and Python `3.13.18` Colab T4).
- Optional GPU (`14.56 GB` Tesla T4 or larger) for `transformers` open-weight models and `V-JEPA 2`.
- Optional `XeTeX` (`texlive-xetex`, `texlive-pictures`, `texlive-latex-extra`, `texlive-fonts-recommended`) with fonts `Caladea`, `DejaVu Serif`, and `Liberation Mono` to compile `paper/The_Binding_Layer_V3.pdf`.
- See [`ENVIRONMENT.md`](ENVIRONMENT.md) for the full verified package versions.

## Setup

```bash
git clone https://github.com/amalrn98/Binding-Layer-2.git
cd Binding-Layer-2
pip install -e ".[plugins,local-llm,dev]"
```

Optional extras in `pyproject.toml`:
- `plugins`: `mujoco`, `pymunk`, `rdkit`
- `local-llm`: `llama-cpp-python`
- `transformers`: `transformers`, `accelerate`
- `dev`: `pytest`, `hypothesis`

## Configuration (Environment Variable Names Only)

- `GEMINI_API_KEY`: Use this key only for hosted Gemini API benchmarks with `scripts/run_v3_gemini_and_bio.py`. Do not commit API key values.
- `HF_TOKEN`: Optional Hugging Face token. All checkpoints in V3 (`unsloth/*-bnb-4bit`, `Qwen/*`, `facebook/vjepa2-*`) are ungated.

## Run and Reproduce

```bash
# 1. Run the test suite (unit, integration, 3-domain suite, Hypothesis fuzzing, and JEPA renderer)
python3 -m pytest -q

# 2. Run the interactive CLI walkthrough
binding-layer demo --backend deterministic_test

# 3. Reproduce V3 CPU ablations (E2 to E6 and E4_ADV)
python3 scripts/run_v3_ablations_and_e2_e5_e6.py

# 4. Reproduce the reviewer addendum (E4 unlisted vars, untuned E3 drifts, E1 parse split)
python3 scripts/run_v3_reviewer_addendum.py

# 5. Regenerate all 6 vector PDF charts for Paper V3 directly from results/
python3 paper/v3_source/build_v3_figures.py

# 6. Compile master Paper V3 in two passes
cd paper/v3_source && xelatex paper_v3.tex && xelatex paper_v3.tex && cp paper_v3.pdf ../The_Binding_Layer_V3.pdf
```

For GPU experiments, use `scripts/run_v3_cartesian_colab.py` (open-weight LLMs) and `scripts/run_v3_jepa_colab.py` (Meta `V-JEPA 2`). For legacy V1 and V2 experiments, use `scripts/download_model.py`, `scripts/run_all_experiments.py`, and `scripts/run_v02_domain_suite.py`.

## Repository Layout

```text
├── paper/
│   ├── The_Binding_Layer.pdf            # V1 conceptual paper (9 Dec 2026)
│   ├── The_Binding_Layer_V2.pdf         # V2 paper (22 Dec 2026)
│   ├── The_Binding_Layer_V3.pdf         # V3 standalone master paper (25 Dec 2026)
│   ├── v2_source/                       # Editable V2 HTML and SVG figures
│   ├── v3_source/                       # paper_v3.tex, build_v3_figures.py, vector PDF charts
│   └── LICENSE                          # CC BY 4.0
├── src/binding_layer/
│   ├── plugins/                         # DomainPlugin SPI, MuJoCo, PyMunk, RDKit, PK-PD, AFDB/RCSB, V-JEPA 2
│   ├── schema/                          # TypedScene, Pint units, Provenance DAG, BoundaryValidator
│   ├── records/                         # Hash-chained SQLite + JSONL DecisionRecordStore
│   ├── reasoner/                        # LocalLlama, OpenAICompat, Transformers, domain-aware prompts
│   ├── synthesizer/                     # FrameBuilder, Compiler, RepairingSynthesizer, TwoSpeedRunner
│   ├── valuator/                        # NeuralValuatorNet, proximal EWC, ReviewGate
│   ├── monitor/                         # ReadOnlyMonitor, FrameAuditor, Alerts
│   ├── experiments/                     # E1-E6, E4_ADV, and V3 multi-domain harness
│   └── runtime.py                       # BindingLayerOrchestrator
├── scripts/                             # V1, V2, V3, JEPA, and addendum runner scripts
├── results/
│   ├── v3_cartesian/                    # All V3 JSON logs, bio cache, JEPA exports, addenda
│   └── gpu_empirical_results/           # V2 T4 GPU archive and raw JSON logs
├── tests/                               # 65 pytest tests
├── CHANGELOG.md                         # Version-to-commit map (V1, V2, V3)
├── ENVIRONMENT.md                       # Verified CPU and Colab package versions
├── NEGATIVE_RESULTS.md                  # Honest ledger of refuted and mixed findings
├── CITATION.cff                         # Machine-readable citation metadata
├── CODE_OF_CONDUCT.md                   # Contributor Covenant v2.1
├── SECURITY.md                          # Security policy
└── LICENSE                              # Apache-2.0 (source code)
```

## License

- **Source code (`src/`, `scripts/`, `tests/`, `configs/`):** [Apache License 2.0](LICENSE).
- **Papers (`paper/`) and empirical results (`results/`):** [CC BY 4.0](paper/LICENSE).

## Citation

The repository stores machine-readable metadata in [`CITATION.cff`](CITATION.cff).

- **V3 (25 December 2026, revised 31 December 2026, master paper):** Amal Nair (2026c). *The Binding Layer: Alignment at the Interface Between Language Models and World Models: Complete Architecture, Multi-Domain Evaluation, and Video World-Model Grounding (V3).* Zenodo. [https://doi.org/10.5281/zenodo.25829210](https://doi.org/10.5281/zenodo.25829210) (record: [https://zenodo.org/records/25829210](https://zenodo.org/records/25829210))
- **V2 (22 December 2026):** Amal Nair (2026b). *The Binding Layer V2: Domain-Agnostic Plugin Architecture and Empirical Evaluation.* Zenodo. [https://doi.org/10.5281/zenodo.25524881](https://doi.org/10.5281/zenodo.25524881)
- **V1 (9 December 2026):** Amal Nair (2026a). *The Binding Layer: Alignment at the Interface Between Language Models and World Models (V1).* Zenodo. [https://doi.org/10.5281/zenodo.25006229](https://doi.org/10.5281/zenodo.25006229)

```bibtex
@misc{nair2026bindinglayerv3,
  author       = {Nair, Amal},
  title        = {The Binding Layer: Alignment at the Interface Between Language Models and World Models: Complete Architecture, Multi-Domain Evaluation, and Video World-Model Grounding (V3)},
  year         = {2026},
  month        = dec,
  doi          = {10.5281/zenodo.25829210},
  url          = {https://zenodo.org/records/25829210},
  publisher    = {Zenodo},
  note         = {Version 3 (revised 31 December 2026). Earlier records: V1 (10.5281/zenodo.25006229, 9 December 2026), V2 (10.5281/zenodo.25524881, 22 December 2026), and initial V3 upload (10.5281/zenodo.25628681, 25 December 2026).}
}
```
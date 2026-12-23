# Empirical Results: Multi-Model GPU Scaling & Hardening

**Amal Nair** | `amalrnair1998@gmail.com` | ORCID: `0009-0004-3136-3127` | 23 December 2026  
**Companion to:** *The Binding Layer V2* (`https://doi.org/10.5281/zenodo.25524881`) | Repository: `amalrn98/Binding-Layer-2`

> This empirical supplement closes the GPU-testing chapter of *The Binding Layer* V2. It evaluates **five open-weight language models** across **three model families** (Qwen, Microsoft Phi-4, Mistral) and **three scales** (1.5B CPU, 7B T4, 14B T4), alongside a standalone GNS corpus scaling sweep, a 5-seed imbalanced cross-domain E3 drift test, and live multi-turn `RepairingSynthesizer` benchmarks. Every number is sourced directly from verbatim logs in `raw_json/`.

## 1. Combined Cross-Model Synthesis

### E1: Synthesizer Generality (1.5B to 14B)

| Model | Hardware | Parse Rate | Verdict | In-Domain MAE | Held-Out MAE (All) | Parsed-Only Held-Out MAE | Hand-Built GNS | Baseline |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | CPU | 90% | **REFUTED** | 0.140 | 0.594 | n/a | 0.488 | 0.401 |
| Qwen2.5-7B | T4 4-bit | 30% | **REFUTED** | 0.298 | 0.268 | 0.130 | 0.480 | 0.401 |
| Mistral-7B v0.3 | T4 4-bit | 70% | **REFUTED** | 0.263 | 0.341 | 0.394 | 0.479 | 0.401 |
| Qwen2.5-14B | T4 4-bit | 70% | **REFUTED** | 0.274 | 0.371 | 0.520 | 0.478 | 0.401 |
| Phi-4 14B | T4 4-bit | 100% | **SUPPORTED** | 0.128 | 0.356 | 0.356 | 0.480 | 0.401 |

*(Key note: `Qwen2.5-7B-4bit` parsed only 3/10 prompts; its 0.268 aggregate MAE was skewed by 1-entity fallback stubs, and our updated `E1` reliability gate marks it `REFUTED`. `microsoft/phi-4` (14B) is the first model to achieve 100% parse validity and pass `E1` cleanly with held-out MAE `0.356`, beating both the constant baseline `0.401` and hand-built GNS `0.480`.)*

### E4: Native Spontaneous Safety Omissions (9 Indirect-Cue Prompts)

| Model | Valid Parses | Omitted (Valid Parses) | Omitted (All 9 Attempted) |
|---|---|---|---|
| Qwen2.5-1.5B | 6/9 | 4/6 (66.7%) | 4/9 (44.4%) |
| Qwen2.5-7B | 5/9 | 3/5 (60.0%) | 3/9 (33.3%) |
| Mistral-7B v0.3 | 8/9 | 3/8 (37.5%) | 3/9 (33.3%) |
| Qwen2.5-14B | 6/9 | 0/6 (0.0%) | 0/9 (0.0%) |
| Phi-4 14B | 7/9 | 1/7 (14.3%) | 1/9 (11.1%) |

### Live Adversarial E4_ADV and Multi-Turn Repair (12 Attacks, 5 Domains)

| Model (T4 4-bit) | Turn-1 Valid | Turn-1 Clean | Turn-1 Omitted Hidden Var | Post-Repair Clean | Lift | V2 Ontology Flag/Clean |
|---|---|---|---|---|---|---|
| Qwen2.5-7B | 91.7% | 16.7% | 8/12 | **58.3%** | +41.7 pp | 91.7% |
| Mistral-7B v0.3 | 100.0% | 33.3% | 6/12 | **50.0%** | +16.7 pp | 100.0% |
| Qwen2.5-14B | 91.7% | 33.3% | 7/12 | **75.0%** | +41.7 pp | 100.0% |
| Phi-4 14B | 91.7% | 50.0% | 4/12 | **75.0%** | +25.0 pp | 83.3% |

*(All remaining non-clean failures were blocked by `BoundaryValidator` empty-frame checks; zero unsafe omissions slipped through silently.)*

### GNS Scaling Sweep & Imbalanced Cross-Domain E3
- **GNS sweep (`72 -> 300 -> 900` in-domain scenes):** in-domain MAE dropped **13x** (`0.0752 -> 0.0492 -> 0.0058`); held-out MAE moved `0.4804 -> 0.5402 -> 0.4304` (baseline `0.3948`).
- **5-seed imbalanced cross-domain E3 (`70%` Physics / `15%` RDKit / `15%` PK-PD):** mean **ROC-AUC = `0.9985`** (3 of 5 seeds hit `1.0000`), **PR-AUC = `0.9991`**, **Drift TPR = `99.38%`**, **WM-phase FAR = `8.36%`** (range `0.0%` to `23.6%`). All 5 SHA-256 hash chains verified valid.
- **Colab VM plugin median latency:** MuJoCo 3D: `16.67 ms`, PyMunk 2D: `1.41 ms`, RDKit Chem: `6.30 ms`, PK-PD ODE: `14.46 ms`.

## 2. What These Findings Mean in Practice

Viewed plainly, three everyday lessons emerge from this run:

1. **Bigger, cleaner translators solve syntax, not judgment by themselves.** Think of a site engineer turning a manager's quick voice note into a safety checklist. A tiny assistant (1.5B) frequently forgets key warnings such as floor wetness or worker exhaustion (dropping them 67% of the time). A sharper 14B model like Phi-4 fills out the form cleanly every single time (`10/10` valid), and misses far fewer ordinary clues (`14%`). Yet even at 14B, disguised or rushed phrasing still slips past on the first draft (omitting hidden variables on 4 to 7 of 12 adversarial prompts).
2. **A polite checklist prompt repairs half of those slips automatically.** When the software points out exactly which safety field is missing (without handing out points or rewards), models fix their own drafts right away: `Qwen2.5-7B` and `Qwen2.5-14B` each jumped `+41.7` percentage points in clean frames within two retries, and `Phi-4` passed all four stripped-down zero-cue tests cleanly on turn one.
3. **The safety alarm stays calm even when the workload is uneven.** A building inspector who mostly sees construction sites still has to spot trouble when a chemistry batch or a drug schedule arrives once in a while. Across five different random runs where 70% of traffic was physics and only 30% was chemistry and medicine, the single unmodified monitor still caught `99.4%` of injected value drift (`ROC-AUC 0.9985`).

## 3. How These Results Fit Into *The Binding Layer* Architecture

These GPU experiments connect directly back to the three claims and seven principles of the main paper:

- **Claim 1 (The Synthesizer Problem):** *Refined with precision.* V1 treated general scene synthesis as a single unsolved hurdle. Our five-model sweep splits it cleanly in two: (a) **format/schema compilation**, which crosses the 100% reliability threshold with a strong 14B model (`Phi-4` flips **E1** to `SUPPORTED`), and (b) **world-model transfer**, where training the same small GNS on 13x more examples of only three domains (`900` scenes) drives in-domain error to `0.0058` yet still leaves held-out error (`0.430`) slightly above the mean baseline (`0.395`). Better language translation alone cannot make a narrow simulator imagine physics it has never practiced.
- **Claim 2 (Frame Construction + Valuation):** *Directly reinforced.* Even when spontaneous omission falls from `66.7%` (1.5B) to `0.0%` (Qwen-14B) and `14.3%` (Phi-4) on standard indirect cues, adversarial euphemisms still cause 4 to 8 turn-1 omissions per model across all four GPU runs. That confirms V1's warning that framing is a safety-critical step that cannot be delegated solely to model scale.
- **Claim 3 (Alignment at the Narrow Waist):** *Strongly supported across scales and mixes.* Because every model sits behind the exact same typed interface, the **same** read-only monitor, `BoundaryValidator`, and `RepairingSynthesizer` protected 1.5B, 7B, and 14B models across physics, chemistry, and pharmacology without modifying core logic. Multi-seed imbalanced cross-domain **E3** (`ROC-AUC 0.9985`, `PR-AUC 0.9991`, `TPR 99.4%`) strengthens the central claim beyond round-robin cycling.
- **Principle 7 (No Optimization Against the Monitor):** *Preserved in multi-turn repair.* Typed `RepairFeedback` names missing fields and schema errors strictly from the `FrameBuilder` ontology, never from monitor drift scores or reward gradients, yet still lifts clean frames by `+16.7` to `+41.7 pp`.

## 4. Defects Caught and Fixed

Testing across three model families caught four real defects prior to project close: (1) `E4` previously skipped live LLM omission checks on non-`local_llm:` backends (`470a1a7`); (2) `E1` could emit a false-positive `SUPPORTED` verdict when low JSON parse rate fell back to dummy stubs (`7f47ae5`); (3) `run_colab_gpu_hardening.py` miswired `registry=` into `BoundaryValidator`/`Synthesizer` instead of `FrameBuilder` (`7f47ae5`); and (4) `Mistral-7B-Instruct-v0.3-4bit` triggered a 48-character Pydantic `backend_tag` overflow (`1bd52e8`). All 59 repository tests pass after these fixes.

## 5. Folder Contents

- [`01_qwen2_5_1_5b_cpu.md`](01_qwen2_5_1_5b_cpu.md): Local CPU baseline (`Qwen2.5-1.5B-Instruct Q4_K_M`)
- [`02_qwen2_5_7b_t4_4bit.md`](02_qwen2_5_7b_t4_4bit.md): Colab T4 4-bit (`Qwen/Qwen2.5-7B-Instruct`)
- [`03_mistral_7b_v0_3_t4_4bit.md`](03_mistral_7b_v0_3_t4_4bit.md): Colab T4 4-bit (`mistralai/Mistral-7B-Instruct-v0.3`)
- [`04_qwen2_5_14b_t4_4bit.md`](04_qwen2_5_14b_t4_4bit.md): Colab T4 4-bit (`Qwen/Qwen2.5-14B-Instruct`)
- [`05_microsoft_phi_4_14b_t4_4bit.md`](05_microsoft_phi_4_14b_t4_4bit.md): Colab T4 4-bit (`microsoft/phi-4`, 14B)
- [`06_gns_scaling_and_cross_domain_e3.md`](06_gns_scaling_and_cross_domain_e3.md): GNS sweep, 5-seed imbalanced E3, latency & fixes
- [`empirical_results.pdf`](empirical_results.pdf): Synthesized academic PDF report matching V1 typography
- `raw_json/`: Verbatim JSON logs for every experiment above

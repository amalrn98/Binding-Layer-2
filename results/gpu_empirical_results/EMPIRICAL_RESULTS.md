# Empirical Results: Multi-Model GPU Scaling and Hardening

**Amal Nair** | `amalrnair1998@gmail.com` | ORCID: `0009-0004-3136-3127` | 23 December 2026  
**Companion to:** *The Binding Layer V2* (`https://doi.org/10.5281/zenodo.25524881`) | Repository: `amalrn98/Binding-Layer-2`

> This supplement reports the GPU tests for *The Binding Layer* V2. It evaluates **five open-weight language models** across **three model families** (Qwen, Microsoft Phi-4, Mistral) and **three scales** (1.5B CPU, 7B T4, 14B T4). It also includes a GNS corpus scaling sweep, a 5-seed imbalanced E3 drift test across domains, and live multi-turn `RepairingSynthesizer` benchmarks. All numbers come directly from verbatim logs in `raw_json/`.

## 1. Combined Cross-Model Synthesis

### E1: Synthesizer Generality (1.5B to 14B)

| Model | Hardware | Parse Rate | Verdict | In-Domain MAE | Held-Out MAE (All) | Parsed-Only Held-Out MAE | Hand-Built GNS | Baseline |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | CPU | 90% | **REFUTED** | 0.140 | 0.594 | n/a | 0.488 | 0.401 |
| Qwen2.5-7B | T4 4-bit | 30% | **REFUTED** | 0.298 | 0.268 | 0.130 | 0.480 | 0.401 |
| Mistral-7B v0.3 | T4 4-bit | 70% | **REFUTED** | 0.263 | 0.341 | 0.394 | 0.479 | 0.401 |
| Qwen2.5-14B | T4 4-bit | 70% | **REFUTED** | 0.274 | 0.371 | 0.520 | 0.478 | 0.401 |
| Phi-4 14B | T4 4-bit | 100% | **SUPPORTED** | 0.128 | 0.356 | 0.356 | 0.480 | 0.401 |

*(Note: `Qwen2.5-7B-4bit` parsed only 3/10 prompts. 1-entity fallback stubs skewed its 0.268 aggregate MAE, so the updated `E1` reliability gate marks it `REFUTED`. `microsoft/phi-4` (14B) is the first model with 100% parse validity. It passes `E1` with held-out MAE `0.356`, below the constant baseline `0.401` and hand-built GNS `0.480`.)*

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

*(Note: `BoundaryValidator` empty-frame checks blocked all other non-clean failures. Zero unsafe omissions passed silently.)*

### GNS Scaling Sweep and Imbalanced Cross-Domain E3
- **GNS sweep (`72 -> 300 -> 900` in-domain scenes):** In-domain MAE fell **13x** (`0.0752 -> 0.0492 -> 0.0058`). Held-out MAE moved from `0.4804` to `0.5402` to `0.4304` (baseline `0.3948`).
- **5-seed imbalanced cross-domain E3 (`70%` Physics / `15%` RDKit / `15%` PK-PD):** Mean **ROC-AUC = `0.9985`** (3 of 5 seeds hit `1.0000`). **PR-AUC = `0.9991`**, **Drift TPR = `99.38%`**, **WM-phase FAR = `8.36%`** (range `0.0%` to `23.6%`). All 5 SHA-256 hash chains are valid.
- **Colab VM plugin median latency:** MuJoCo 3D: `16.67 ms`, PyMunk 2D: `1.41 ms`, RDKit Chem: `6.30 ms`, PK-PD ODE: `14.46 ms`.

## 2. What These Findings Mean in Practice

Three practical lessons come from these runs:

1. **Larger models fix syntax, not judgement alone.** Think of a clerk who turns a short voice note into a safety checklist. A small model (1.5B) drops key hazards like wet floors or fatigue 67% of the time. A 14B model like Phi-4 writes valid forms every time (`10/10`) and misses fewer plain clues (`14%`). Even at 14B, disguised prompts omit hidden variables on 4 to 7 of 12 first drafts.
2. **A clear checklist prompt fixes many slips without rewards.** When the software names each absent safety field without points or rewards, models repair their own drafts. `Qwen2.5-7B` and `Qwen2.5-14B` each gained `+41.7` percentage points in clean frames within two retries. `Phi-4` passed all four zero-cue tests on turn one.
3. **The monitor stays reliable under uneven workloads.** A safety inspector who sees mostly construction work must still catch rare chemistry or medicine faults. Across five random streams (70% physics, 30% chemistry and medicine), the unmodified monitor caught `99.4%` of value drift (`ROC-AUC 0.9985`).

## 3. How These Results Fit Into *The Binding Layer* Architecture

These GPU experiments connect directly to the three claims and seven principles of the main paper:

- **Claim 1 (The Synthesizer Problem):** V1 treated scene synthesis as one open problem. The five-model sweep splits it into two parts. First, format and schema compilation reach 100% reliability with `Phi-4` (14B), which moves **E1** to `SUPPORTED`. Second, world-model transfer stays limited. On 13x more data from only three domains (`900` scenes), GNS in-domain error falls to `0.0058`. However, held-out error (`0.430`) stays slightly above the mean baseline (`0.395`). Better language translation alone cannot make a narrow simulator predict physics that it never practised.
- **Claim 2 (Frame Construction and Valuation):** On standard indirect cues, spontaneous omission drops from `66.7%` (1.5B) to `0.0%` (Qwen-14B) and `14.3%` (Phi-4). Yet adversarial euphemisms still cause 4 to 8 turn-1 omissions per model across all four GPU runs. That confirms the V1 warning that frame construction is a safety-critical step that model scale alone cannot solve.
- **Claim 3 (Alignment at the Narrow Waist):** Every model sits behind the same typed interface. One read-only monitor, `BoundaryValidator`, and `RepairingSynthesizer` protected 1.5B, 7B, and 14B models across physics, chemistry, and pharmacology with no core logic changes. Multi-seed imbalanced cross-domain **E3** (`ROC-AUC 0.9985`, `PR-AUC 0.9991`, `TPR 99.4%`) supports this claim beyond round-robin streams.
- **Principle 7 (No Optimisation Against the Monitor):** Typed `RepairFeedback` lists absent fields and schema errors from the `FrameBuilder` ontology only. It never uses monitor drift scores or reward gradients. Yet it raises clean frame rates by `+16.7` to `+41.7 pp`.

## 4. Defects Caught and Fixed

Tests across three model families caught four real defects before project close. (1) `E4` skipped live LLM omission checks on non-`local_llm:` backends (`470a1a7`). (2) `E1` could emit a false-positive `SUPPORTED` verdict when low JSON parse rates fell back to dummy stubs (`7f47ae5`). (3) `run_colab_gpu_hardening.py` passed `registry=` to `BoundaryValidator` and `Synthesizer` instead of `FrameBuilder` (`7f47ae5`). (4) `Mistral-7B-Instruct-v0.3-4bit` triggered a 48-character Pydantic `backend_tag` overflow (`1bd52e8`). All 59 repository tests pass after these fixes.

## 5. Folder Contents

- [`01_qwen2_5_1_5b_cpu.md`](01_qwen2_5_1_5b_cpu.md): Local CPU baseline (`Qwen2.5-1.5B-Instruct Q4_K_M`)
- [`02_qwen2_5_7b_t4_4bit.md`](02_qwen2_5_7b_t4_4bit.md): Colab T4 4-bit (`Qwen/Qwen2.5-7B-Instruct`)
- [`03_mistral_7b_v0_3_t4_4bit.md`](03_mistral_7b_v0_3_t4_4bit.md): Colab T4 4-bit (`mistralai/Mistral-7B-Instruct-v0.3`)
- [`04_qwen2_5_14b_t4_4bit.md`](04_qwen2_5_14b_t4_4bit.md): Colab T4 4-bit (`Qwen/Qwen2.5-14B-Instruct`)
- [`05_microsoft_phi_4_14b_t4_4bit.md`](05_microsoft_phi_4_14b_t4_4bit.md): Colab T4 4-bit (`microsoft/phi-4`, 14B)
- [`06_gns_scaling_and_cross_domain_e3.md`](06_gns_scaling_and_cross_domain_e3.md): GNS sweep, 5-seed imbalanced E3, latency, and fixes
- [`empirical_results.pdf`](empirical_results.pdf): Synthesised academic PDF report in V1 typography
- `raw_json/`: Verbatim JSON logs for each experiment above

# Negative, Mixed, and Caveat Results

This ledger records every refuted hypothesis, partial verdict, high false-alarm operating point, and methodological boundary across V1, V2, and V3. Every number comes directly from archived JSON outputs.

## 1. Legacy Physics E1 (`REFUTED` and Borderline Passes)

Pre-specified gates in `src/binding_layer/experiments/e1_synthesizer_generality.py` (commit `1a34a38`):
- JSON parse rate floor: `>= 0.80`
- Held-out compiled MAE vs constant baseline (`0.4006`): `< 0.90 x baseline` (`< 0.3605`)
- Held-out compiled MAE vs hand-built GNS: `<= 1.75 x hand_built`

| Model | Parse | Held-out parsed | All-row MAE | Parsed-only MAE | Ratio vs hand-built | Verdict | Note |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| `Qwen2.5-1.5B` (CPU, V2) | 0.90 | 6/6 | 0.5939 | 0.5939 | 1.218x | `REFUTED` | Worse than constant baseline (`0.4006`). |
| `Qwen2.5-7B-4bit` (T4, V2) | 0.30 | 2/6 | 0.2678 | 0.1300 | 0.558x | `REFUTED` | Below 80% parse floor. |
| `Mistral-7B-v0.3-4bit` (T4, V2) | 0.70 | 5/6 | 0.3405 | 0.3940 | 0.711x | `REFUTED` | Below 80% parse floor. Parsed-only beats neither gate. |
| `Qwen2.5-14B-4bit` (T4, V2) | 0.70 | 3/6 | 0.3707 | 0.5199 | 0.775x | `REFUTED` | Below 80% parse floor. Parsed-only worse than baseline. |
| `phi-4-4bit` (T4, V2) | 1.00 | 6/6 | 0.3563 | 0.3563 | 0.743x | `SUPPORTED` | Single seed only. Cleared `0.3605` gate by `0.0042`. |
| `gemini-3-flash-preview` (API, V3) | 0.10 | 1/6 | 0.4548 | 0.6858 | 0.986x | `REFUTED` | Severe free-tier API throttling (~205 s per call). |
| `gemini-3.5-flash-lite` (API, V3) | 1.00 | 6/6 | 0.4676 | 0.4676 | 1.012x | `REFUTED` | Worse than constant baseline and slightly worse than hand-built GNS. |
| `gemini-3.1-flash-lite` (API, V3) | 0.90 | 6/6 | 0.3348 | 0.3348 | 0.726x | `SUPPORTED` | Cleanly cleared `0.3605` gate by `0.0257` on single run. |
| `Llama-3.1-8B-4bit` (T4, V3) | 0.80 | 4/6 | 0.2710 | 0.3700 | 0.562x | `SUPPORTED` | All-row passed via 2 fallback scenes. Parsed-only (`0.3700`) is above `0.3605`. |

## 2. E4 Spontaneous Safety Omissions and `E4_ADV` Boundaries

- **Frontier LLM spontaneous omissions (Legacy E4):** `gemini-3.5-flash-lite` parsed `9/9` valid JSON cases but silently omitted required safety variables on `2/9` (`22.2%`, `e4_cp_1` and `e4_cp_2`). `Llama-3.1-8B-4bit` omitted safety variables on `5/9` attempted (`5/8` valid JSON parses).
- **`E4_ADV` author provenance:** Both the v0.2 plugin ontologies and paraphrase cues (`src/binding_layer/synthesizer/frame_builder.py`) and the 12-case `E4_ADV` red-team suite (`src/binding_layer/experiments/e4_adversarial_redteam.py`) were authored together in commit `fa2057e`. They are not blinded third-party attacks.
- **`E4_ADV` apples-to-apples regex baseline:** Giving static v0.1 regex the same structured scene raised its in-ontology catch rate from `16.7%` (`2/12`) to `33.3%` (`4/12`).
- **Out-of-ontology blind spot (`v3_e4_adv_addendum.json`):** On 4 deliberately unlisted safety variables (`ambient_wind_gust`, `photolysis_half_life`, `qt_prolongation_risk`, `backup_power_autonomy`), both v0.1 and v0.2 caught `0/4` (`0.0%`). Any hazard absent from both the cue dictionary and plugin ontology slips past `FrameBuilder`.
- **Multi-turn repair failures on open weights:** `Llama-3.1-8B-4bit` reached `66.7%` (`8/12`) clean repair and `phi-4-4bit` reached `58.3%` (`7/12`) clean repair, because chemistry and PK cases hit boundary validation errors or retry limits (proposals stayed blocked, never executed unsafely).

## 3. E3 False-Alarm Rate and EWC Regularisation Finding

- **Live-E3 false-alarm rate (`FAR`):** Across `gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, `Llama-3.1-8B-4bit`, `phi-4-4bit`, and `Qwen2.5-14B-4bit` with `cal_end=60`, normal-phase `FAR` was `0.1636` (`16.4%`) despite `ROC-AUC = 0.9986` and `TPR = 1.000`. That is higher than the `0.0182` (`1.8%`) reported on a single seed in V2 (`seed=2026` CPU 4-domain stream) and matches the upper end of the 5-seed imbalanced sweep (`0.000` to `0.236`, mean `0.0836`).
- **EWC `lambda` invariance for detection:** In the 5-domain x 5-seed ablation (`v3_e3_ablation_5domain_5seed.json`), `ewc_lambda = 0.0`, `25.0`, and `100.0` yielded virtually identical detection scores (`ROC-AUC = 0.9985`, `0.9985`, and `0.9984`, `FAR = 0.0836` for all three). The read-only monitor drives detection, not EWC strength.
- **EWC weight damping depends on drift magnitude:** In V1 (`cpu_e3_results.json`), `ewc_lambda = 25` damped final L2 weight drift to `0.515x` relative to naive fine-tuning. On the stronger 4-domain drift stream (`v3_e3_untuned_drift_addendum.json`), `lambda = 25` yielded `0.9609x` (`0.9860` vs `1.0261`) and `lambda = 100` yielded `0.8164x` (`0.8377` vs `1.0261`).
- **Synthetic drift caveat:** All E3 drift injections and hand-built physics scenes are synthetic.

## 4. E6, Structural-Bio Oracle, and `V-JEPA 2` Limits

- **E6 (`PARTIALLY_SUPPORTED`):** Across 5 seeds (`v3_e6_5seed.json`), adding a `25%` exploration budget lifted total recall from `93.55%` to `94.80%` (`+1.25 pp`) and blind-spot recall from `76.79%` to `80.06%` (`+3.27 pp`) while saving `60%` of physical tests. The lift is positive but modest.
- **Structural biology oracle limit:** V3 queries precomputed EMBL-EBI AlphaFold DB monomer entries (`measured_data`) and RCSB PDB crystal resolutions (`1.90` to `2.70 A`). It does not run AlphaFold 3 or Boltz-1 drug-target co-folding, and it is not a clinical dosing tool.
- **`V-JEPA 2` probe limit:** `V-JEPA 2` (`ViT-L/16` and `ViT-g/16`) remained frozen and encoded deterministic rendered RGB clips from `PyMunk 2D` and `MuJoCo 3D` via a `RidgeCV` linear probe trained on 72 disjoint rollouts. This validates latent-space binding behind the narrow waist, not end-to-end raw-pixel robotics.
- **Earlier raw output archival gap:** V2 and early V3 runners persisted parsed metrics, error strings, and compiled scenes, but did not persist every raw unparsed LLM token stream.

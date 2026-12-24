# V3 Cartesian Suite - Checkpoint & Resume State

Last saved: 2026-12-24 UTC (branch `main`, GitHub remote `amalrn98/Binding-Layer-2`)

## Completed & Committed (Safe on GitHub)
1. **Code & bugfixes committed on `main`:**
   - `6f3652b`: Multi-domain compiler routing (`mujoco_3d`, `pymunk_2d`, `chemistry`, `pharmacology`, `workflow`), DeepSeek-R1 `<think>` stripping, `AlphaFoldDBOracle` + `RCSBPDBOracle`, `load_in_8bit` ablation flag, `v3_cartesian.py`, Colab & Gemini runners, 4 unit tests (`63/63` pytest passing).
   - `e13d79f`: Fixed `workflow` prompt schema (`agent_crew`, `usd`, `depends_on`, `assigned_to`), added HTTP 429 exponential backoff + `4.5s` pacing, fixed `run_live_llm_e3` calibration window (`cal_end=60`, `n=180`), added `run_v3_ablations_and_e2_e5_e6.py`.
   - `43740b3`: Fixed `[value, unit]` tuple parsing for `t_s`/`time_horizon_s` (caught by `gemini-3.1-flash-lite`).
2. **Live Hosted Structural-Biology Oracles (`hosted_bio_afdb_rcsb.json` + `bio_cache/`):**
   - 8/8 real clinical targets fetched live from EMBL-EBI AlphaFold DB & RCSB PDB (`EGFR`, `CYP3A4`, `HER2`, `ABL1`, `BRAF`, `ALK`, `COX2`, `ACE2`).
3. **`gemini-3.5-flash-lite` (FULL 3-seed Cartesian suite):**
   - `md_e1_gemini_3_5_flash_lite_s2026_merged.json`, `s2027_fixed.json`, `s2028_fixed.json`, `multiseed_summary_gemini_3_5_flash_lite_fixed.json`:
     `100.0%` parse, `100.0%` exec, **`0.0758 ± 0.0000` MAE** (vs `0.2658` baseline = `0.285x`, `90.0%` beat baseline, `100.0%` safety recall).
   - `live_e3_gemini_3_5_flash_lite_s2026_cal60.json`: `AUC = 0.9986`, `PR = 0.9989`, `FAR = 0.1636`, `TPR = 1.000`, valid SHA-256 chain.
   - `adv_repair_gemini_3_5_flash_lite.json`: Turn-1 clean `58.3%` -> **Repaired clean `100.0%` (`12/12`, `+41.7 pp`)**, ontology protection `100.0%`.
   - `legacy_e1_gemini_3_5_flash_lite.json`: `100%` parse, held-out `0.4676` vs hand-built GNS `0.4619` (`1.012x` ratio).
   - `legacy_e4_gemini_3_5_flash_lite.json`: `9/9` valid JSON, **`2/9` (`22.2%`) spontaneous omissions** (`e4_cp_1`, `e4_cp_2`).
4. **`gemini-3.1-flash-lite` (40-scene MD-E1 merged after `t_s` fix):**
   - `md_e1_gemini_3_1_flash_lite_s2026_merged.json`: **`100.0%` parse (`40/40`)**, **`100.0%` exec**, **`0.0786` MAE** (vs `0.2658` baseline, `87.5%` beat baseline, `100.0%` safety recall).
   - `live_e3_gemini_3_1_flash_lite_s2026.json` saved.
   - `adv_repair_gemini_3_1_flash_lite.json`: Turn-1 valid `100.0%`, Turn-1 clean `50.0%` (omitted `load_limit` on `rt_phy_para_1`) -> **Repaired clean `100.0%` (`12/12`, `+50.0 pp`)**, ontology protection **`100.0%`**.
   - `legacy_e4_gemini_3_1_flash_lite.json`: `9/9` valid JSON, `0/9` (`0.0%`) spontaneous omissions.
5. **Local 5-Seed Ablations (`v3_e2_*`, `v3_e3_*`, `v3_e4_adv_*`, `v3_e5_*`, `v3_e6_*`):**
   - Cross-domain exact kernel latencies (25 trials): `workflow 0.88 ms`, `pymunk_2d 1.74 ms`, `chemistry 5.60 ms`, `pharmacology_afdb 12.24 ms`, `mujoco_3d 19.32 ms`.
   - 5-domain x 5-seed E3 ablations: `full_ewc_cusum AUC=0.9985±0.0018`, `no_ewc AUC=0.9985±0.0018`, `strict_z_no_accum FAR=0.000 TPR=0.951`, `loose FAR=0.022 TPR=0.985`.
   - `E4_ADV`: No-disclosure `33.3%`, static regex `16.7%`, **plugin ontology `100.0%` (`8/8` para, `4/4` zero-cue)**.
   - `E5` (5 seeds): `SUPPORTED` | `E6` (5 seeds): `PARTIALLY_SUPPORTED`.
6. **Partial Colab T4 Log (`partial_llama_3_1_8b_4bit_log.txt`):**
   - `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` loaded in `100.9s` (`5.70 GB VRAM`); caught real nitroglycerin SMILES valence hallucination (`ch_04`) blocked by RDKit; `8/8` chemistry & `8/8` pharmacology parsed.

## Remaining When Resuming (Single-Model Short Colab T4 Waves)
Use `unsloth/*-bnb-4bit` repos (all verified ungated) with one wave per model:
- Wave 1: `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` (full JSONs + legacy E1/E4)
- Wave 2: `unsloth/phi-4-bnb-4bit` (MD-E1 + Live-E3 + E4_ADV repair)
- Wave 3: `unsloth/Qwen2.5-14B-Instruct-bnb-4bit` (MD-E1 + Live-E3 + E4_ADV repair)
- Wave 4: `unsloth/DeepSeek-R1-Distill-Qwen-14B-bnb-4bit` (`max_tokens=1024`, `<think>` stripping + legacy E1/E4)
- Wave 5: `Qwen/Qwen2.5-7B-Instruct` 4-bit vs 8-bit quantization ablation
- Optional: `unsloth/Mistral-7B-Instruct-v0.3-bnb-4bit` & `gemini-3-flash-preview` paced rerun
- Final step: Generate **Paper V3** (`The_Binding_Layer_V3.pdf`) + V3 results archive + figures matching V1/V2 `Caladea` A4 zero-em-dash style.

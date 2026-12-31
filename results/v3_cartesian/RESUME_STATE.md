# V3 Cartesian Suite Status

Status: **COMPLETE** (25 December 2026, repository `amalrn98/Binding-Layer-2`, branch `main`). No Colab sessions remain active.

## Completed Deliverables
1. **Hosted structural-biology oracles (`hosted_bio_afdb_rcsb.json` and `bio_cache/`):** Fetched 8/8 real clinical targets live from EMBL-EBI AlphaFold DB (`measured_data`) and RCSB PDB.
2. **Gemini API (`gemini-3.5-flash-lite` 3-seed and `gemini-3.1-flash-lite`):** MD-E1 (40 scenes), Live-E3 (`cal_end=60`), `E4_ADV` repair, legacy E1 and E4.
3. **Open-weight Colab T4 waves:**
   - `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit`: MD-E1 (40/40, `0.0807` MAE), Live-E3, `E4_ADV` repair, legacy E1 and E4.
   - `unsloth/phi-4-bnb-4bit`: MD-E1 (40/40, `0.1135` MAE), Live-E3 (`cal_end=60`), `E4_ADV` repair, JEPA physics export.
   - `unsloth/Qwen2.5-14B-Instruct-bnb-4bit`: MD-E1 (40/40, `0.0884` MAE), Live-E3 (`cal_end=60`), JEPA physics export.
   - `unsloth/DeepSeek-R1-Distill-Llama-8B-bnb-4bit` (`max_new_tokens=960`): MD-E1 (40/40, `67.5%` parse, `100%` chemistry), Live-E3 (`cal_end=60`), JEPA physics export.
   - `Qwen2.5-7B-Instruct` 4-bit NF4 versus 8-bit INT8 ablation (24 shared scenes): both gave `0.0315` MAE. INT8 increased safety recall from `95.83%` to `100.00%`.
4. **Meta `V-JEPA 2` (`LLM -> Binding Layer -> JEPA`):** 7 complete LLM-JEPA pairs (`ViT-L/16` across 6 LLMs and `ViT-g/16` on `gemini-3.5-flash-lite`), `J1` to `J4`.
5. **CPU 5-seed ablations and reviewer addenda:** `v3_e2` to `v3_e6`, `v3_e4_adv_addendum.json` (unlisted out-of-ontology and apples-to-apples regex), `v3_e3_untuned_drift_addendum.json` (3 untuned drift families and EWC L2 check), `v3_e1_split_summary.json`.
6. **Master Paper V3:** `paper/The_Binding_Layer_V3.pdf` (24-page A4 standalone master copy, XeLaTeX, TikZ, 6 vector PDF figures, and acronym glossary). Published on Zenodo with DOI [`10.5281/zenodo.25829210`](https://doi.org/10.5281/zenodo.25829210) (record [`https://zenodo.org/records/25829210`](https://zenodo.org/records/25829210), revised 31 December 2026). Prior records: V1 (9 December 2026) DOI `10.5281/zenodo.25006229`, V2 (22 December 2026) DOI `10.5281/zenodo.25524881`, initial V3 (25 December 2026) DOI `10.5281/zenodo.25628681`.

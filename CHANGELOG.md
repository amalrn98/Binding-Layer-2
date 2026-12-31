# Changelog

All notable versions of *The Binding Layer* repository map directly to git commits and Zenodo DOIs.

## V3 / `v0.3.0` (25 December 2026, revised 31 December 2026)
- **Zenodo DOI (current V3 revision, 31 December 2026):** `10.5281/zenodo.25829210` (`https://doi.org/10.5281/zenodo.25829210`, record: `https://zenodo.org/records/25829210`)
- **Prior V3 Zenodo record (25 December 2026):** `10.5281/zenodo.25628681`
- **V3 errata and full claim audit (`6346952`, `0b61cde`):** Fixed legacy E1 failure count (`6 of 9`), clarified Section 7 `cross_e3_imbalanced_5seed.json` provenance, updated abstract/conclusion model count (`ten` distinct models), corrected `Qwen2.5-7B` 8-bit latency (`22.32 s` vs `13.85 s`, `1.61x`), added Legacy E4 valid-parse counts, clarified `Live-E3` and `J4` `residual_z_threshold = 2.2`, fixed `J3` friction range and partial-parse note, updated `Llama-3.1-8B` `ch_04` and `DeepSeek-R1-8B` failed-call timing, and aligned `v2_ontology_protection_rate`, Figure 2, Table 8 footnote, and `317.2 ms` rounding with code and logs.
- **Paper:** `paper/The_Binding_Layer_V3.pdf` (standalone master edition covering V1, V2, and V3).
- **Multi-domain compiler and oracle fixes (`6f3652b`, `e13d79f`, `43740b3`):**
  - Expanded `_ALLOWED_DOM_FAMILIES` so `pymunk_2d`, `mujoco_3d`, `chemistry`, `pharmacology`, and `workflow` route to their exact plugins. They no longer coerce to `physics`.
  - Added `DOMAIN_SYSTEM_PROMPTS` and fixed the `workflow` prompt schema (`agent_crew`, `usd`, `depends_on`, `assigned_to`).
  - Added `<think>...</think>` stripping for reasoning models (`DeepSeek-R1-Distill`).
  - Added live `AlphaFoldDBOracle` (EMBL-EBI monomer confidence, `OriginClass.MEASURED_DATA`) and `RCSBPDBOracle` (experimental crystal resolution metadata). These are precomputed database lookups, not AlphaFold 3 docking runs.
- **V3 empirical suite (`results/v3_cartesian/`):**
  - Checked hosted structural-biology oracles across 8 real clinical targets (`EGFR`, `CYP3A4`, `HER2`, `ABL1`, `BRAF`, `ALK`, `COX2`, `ACE2`).
  - Ran Gemini API suites (`gemini-3.5-flash-lite` 3-seed MD-E1, `gemini-3.1-flash-lite` MD-E1, Live-E3, `E4_ADV` repair, legacy E1 and E4).
  - Completed open-weight Colab T4 runs: `Meta-Llama-3.1-8B-Instruct-bnb-4bit` (`9de5bd2`, `a00ef2f`), `phi-4-bnb-4bit` (`d7c6224`, `e9c941b`, `011b773`, `204e345`), and `Qwen2.5-14B-Instruct-bnb-4bit` (`373edcc`, `f51ca5b`, `57831a4`, `87e789e`, `4914e71`). Also completed `DeepSeek-R1-Distill-Llama-8B-bnb-4bit` and the `Qwen2.5-7B-Instruct` 4-bit versus 8-bit ablation.
  - **`LLM -> Binding Layer -> Meta V-JEPA 2`** (`e334b9b`, `a00ef2f`): Used frozen `facebook/vjepa2-vitl-fpc64-256` (`326M`) and `facebook/vjepa2-vitg-fpc64-256` (`1.03B`) encoders. Applied motion-aware 4-slice pooling (`[early, late, late-early, std]`) and zero-leakage `RidgeCV` risk probes.
  - Reviewer addendum (`44b6633`, `ebb3917`): Added an unlisted out-of-ontology `E4_ADV` check and an apples-to-apples regex comparison on the same structured scene. Added 3 untuned E3 drift families with a frozen operating point, an EWC weight-drift check by `lambda`, and an E1 parse-versus-accuracy split.

## V2 / `v0.2.0` (22 December 2026)
- **Zenodo DOI:** `10.5281/zenodo.25524881` (`https://doi.org/10.5281/zenodo.25524881`)
- **Paper:** `paper/The_Binding_Layer_V2.pdf` (`ab0c964`, `d8bcb7d`, `3dd1c65`).
- **Core and plugins (`fa2057e`, `bb6d4aa`, `16a6a9f`):**
  - Added the domain-agnostic `DomainPlugin` SPI (`MuJoCo 3D`, `PyMunk 2D`, `RDKit` chemistry, `PK-PD ODE` with a structural-oracle hook, and an analytic baseline).
  - Replaced fixed physics slots with signed SHA-256 feature hashing. Added `RepairingSynthesizer`, Hypothesis fuzzing, the 12-case `E4_ADV` red-team suite, and the 30-test three-domain suite.
- **V2 Colab GPU empirical archive (`470a1a7`, `88194da`, `7f47ae5`, `1bd52e8`, `f5e571a`):**
  - Tested `Qwen2.5-7B-Instruct-4bit`, `Mistral-7B-Instruct-v0.3-4bit`, `Qwen2.5-14B-Instruct-4bit`, and `phi-4-4bit` on legacy physics E1, E4, and `E4_ADV` repair.
  - Fixed false-positive E1 verdicts when the JSON parse rate dropped below 80% (`7f47ae5`). Fixed the `backend_tag` 48-character overflow (`1bd52e8`).
  - Added the GNS scaling sweep (72, 300, and 900 scenes) and the imbalanced 5-seed cross-domain E3 suite.

## V1 (9 December 2026)
- **Zenodo DOI:** `10.5281/zenodo.25006229` (`https://doi.org/10.5281/zenodo.25006229`)
- **Paper:** `paper/The_Binding_Layer.pdf` (conceptual architecture proposal, 7 design principles, 6 falsifiable experiments).
- **Initial implementation (`01c1130`, `1a34a38`, `68e48e3`):**
  - Implemented typed contracts, a hash-chained SQLite decision record store, the EWC valuator, and the read-only drift monitor. Added the local CPU `Qwen2.5-1.5B-Instruct` reasoner and E1 to E6 experiment scripts.

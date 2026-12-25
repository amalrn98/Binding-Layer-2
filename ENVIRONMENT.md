# Runtime Environments

Every package version below comes directly from `importlib.metadata` on the execution hosts (`results/v3_cartesian/colab_v3_environment.json` and the local CPU host check on 25 December 2026).

## 1. Local CPU Host (Tests, Addenda, and Paper V3 Build)
- **OS:** Ubuntu 24.04 Linux
- **Python:** `3.12.16`
- **Core packages:**
  - `torch`: `2.16.0+cpu`
  - `numpy`: `2.5.5`
  - `scipy`: `1.18.1`
  - `pydantic`: `2.14.3`
  - `pint`: `0.26.2`
  - `mujoco`: `4.2.0`
  - `pymunk`: `7.4.0`
  - `rdkit`: `2026.9.3`
  - `scikit-learn`: `1.10.0`
  - `hypothesis`: `6.177.3`
  - `pytest`: `9.2.0` (`65/65` passed)
  - `llama-cpp-python`: `0.3.38`
- **Typesetting:** `XeTeX` (`texlive-xetex`, `texlive-pictures`, `texlive-latex-extra`, `texlive-fonts-recommended`). Required fonts are `Caladea`, `DejaVu Serif`, and `Liberation Mono`. PDF tools come from `poppler-utils` (`pdftoppm`, `pdftotext`).

## 2. Google Colab GPU Host (V3 Open-Weight and `V-JEPA 2` Runs)
- **GPU:** `Tesla T4` (`14.56 GB` VRAM)
- **CUDA:** `13.0`
- **Python:** `3.13.18`
- **Core packages:**
  - `torch`: `2.14.1+cu130`
  - `transformers`: `5.24.1`
  - `bitsandbytes`: `0.51.0`
  - `accelerate`: `1.16.0`
  - `huggingface-hub`: `1.33.0`
  - `numpy`: `2.4.6`
  - `scipy`: `1.16.3`
  - `pydantic`: `2.14.4`
  - `pint`: `0.26.2`
  - `mujoco`: `4.2.0`
  - `pymunk`: `7.4.0`
  - `rdkit`: `2026.9.3`
  - `scikit-learn`: `1.6.1`

## 3. Environment Variable Names (Do Not Commit Values)
- `GEMINI_API_KEY`: Google AI Studio OpenAI-compatible endpoint (`generativelanguage.googleapis.com/v1beta/openai/`) for `gemini-3.5-flash-lite` and `gemini-3.1-flash-lite`.
- `HF_TOKEN`: Optional Hugging Face token. It is not required because all `unsloth/*-bnb-4bit`, `Qwen/*`, and `facebook/vjepa2-*` checkpoints in V3 are ungated.

## 4. API Model Sampling Settings and Dates
- **Gemini runs:** Dates: 24 to 25 December 2026. Settings: `temperature = 0.0` (seed `2026`), `temperature = 0.3` (seeds `2027`, `2028`), `max_tokens = 2048`, `min_interval_s = 4.5`, exponential backoff `max_retries = 5`.
- **Open-weight Colab runs:** Date: 25 December 2026. Settings: `temperature = 0.0`, seed `2026`, `max_new_tokens = 480` (standard instruct models) or `960` (`DeepSeek-R1-Distill-Llama-8B`).
- **Live biology oracles:** EMBL-EBI AlphaFold DB API (`alphafold.ebi.ac.uk/api/prediction/{uniprot_id}`) and RCSB PDB REST API. The cache path is `results/v3_cartesian/bio_cache/`.

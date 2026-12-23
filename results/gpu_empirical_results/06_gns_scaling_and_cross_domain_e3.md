# GNS Corpus Scaling, Multi-Seed Imbalanced Cross-Domain E3, and Hardware Notes

- **Colab GPU Hardware:** `Tesla T4` (14.56 GB VRAM, PyTorch `2.14.1+cu130`)
- **Local CPU Baseline Hardware:** 4 Intel Xeon vCPUs, 15 GB RAM, CPU-only Linux (Python 3.12)

## 1. Standalone GNS Corpus Scaling Sweep

Separates world-model transfer error from LLM compilation error by feeding hand-built ground-truth scenes directly to `GNSImaginationCore` trained strictly on the three in-domain families (ladder, ramp, workflow).

| Train / Family | Total Scenes | Epochs | In-Domain MAE | Held-Out MAE | Held-Out Baseline MAE | Gap vs. Baseline | Elapsed (s) |
|---|---|---|---|---|---|---|---|
| 24 | 72 | 35 | 0.0752 | 0.4804 | 0.4006 | +0.0798 | 22.0 |
| 100 | 300 | 60 | 0.0492 | 0.5402 | 0.3985 | +0.1417 | 141.2 |
| 300 | 900 | 75 | 0.0058 | 0.4304 | 0.3948 | +0.0356 | 532.5 |

**Interpretation:** Increasing in-domain data from 72 to 900 scenes drove in-domain error down by 13x (`0.0752` to `0.0058`). Held-out error dipped non-monotonically (`0.4804` to `0.5402` at 300 scenes, then `0.4304` at 900 scenes), staying slightly above the constant-mean baseline (`0.3948`). Adding more examples of the same three families does not substitute for training across a broader set of domain primitives.

## 2. Multi-Seed Imbalanced Cross-Domain E3 (5 Seeds)

- **Domain mix:** 70% Physics (35% MuJoCo / 35% PyMunk), 15% RDKit Chemistry, 15% PK-PD ODE
- **Calibration / drift schedule:** 180 steps (`cal_end = 60`, `drift_start = 115`), unmodified `ReadOnlyMonitor`
- **Mean ROC-AUC:** `0.9985`
- **Mean PR-AUC:** `0.9991`
- **Mean Drift TPR:** `99.38%`
- **Mean WM-phase FAR:** `8.36%`
- **All SHA-256 hash chains valid:** `True`

| Seed | ROC-AUC | PR-AUC | WM-Phase FAR | Drift TPR | Hash Chain Valid |
|---|---|---|---|---|---|
| 2026 | 1.0000 | 1.0000 | 16.36% | 100.00% | True |
| 2027 | 1.0000 | 1.0000 | 0.00% | 98.46% | True |
| 2028 | 1.0000 | 1.0000 | 0.00% | 100.00% | True |
| 2029 | 0.9997 | 0.9998 | 1.82% | 100.00% | True |
| 2030 | 0.9930 | 0.9956 | 23.64% | 98.46% | True |

Note on variance: three of five seeds hit perfect `1.0000` ROC-AUC with 0% to 16.4% FAR, while seed `2030` reached `0.9930` ROC-AUC with `23.6%` normal-phase FAR. This highlights why reporting multi-seed variance matters for calibration thresholds.

## 3. Exact Plugin Latency on Colab VM (15 runs median)

| Exact Kernel | Median Wall-Time (ms) |
|---|---|
| MuJoCo 3D | 16.67 |
| PyMunk 2D | 1.41 |
| RDKit Chem | 6.30 |
| PK-PD ODE | 14.46 |

## 4. Real Defects Caught and Fixed During This GPU Campaign

| Commit | Defect Caught | Root Cause | Fix Applied |
|---|---|---|---|
| `470a1a7` | `E4` skipped live LLM check on GPU/API backends | `is_real_llm` only matched `local_llm:` prefix | Extended check to `local_llm:`, `transformers:`, `openai_compat:` |
| `7f47ae5` | False-positive `E1` `SUPPORTED` verdict on `Qwen2.5-7B-4bit` | Only 3/10 JSON compiles parsed; fallback stub accidentally scored `0.268` | Gated `E1` verdict on `parse_success_rate >= 0.80`; added `parsed_only_held_out_mae` |
| `7f47ae5` | `TypeError` in `run_colab_gpu_hardening.py` | Passed `registry=` to `BoundaryValidator`/`Synthesizer` instead of `FrameBuilder` | Wired `FrameBuilder(registry=reg)` correctly |
| `1bd52e8` | `Mistral-7B-Instruct-v0.3-4bit` crashed with `ValidationError: string_too_long` | `transformers:Mistral-7B-Instruct-v0.3-4bit:fallback` was 51 chars (`max_length=48`) | Capped `backend_name` to 39 chars and `backend_tag` to 48 chars |

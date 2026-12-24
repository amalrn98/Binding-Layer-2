#!/usr/bin/env python3
"""V3 Full Cartesian GPU Benchmark Runner for Google Colab T4.

Tests open-weight models across ALL 5 domains (pymunk_2d, mujoco_3d, chemistry,
pharmacology + live AlphaFold DB target metadata, workflow), plus:
  - Reasoning model (`deepseek-ai/DeepSeek-R1-Distill-Qwen-14B`) with `<think>` stripping
  - Llama 3.1 family (`NousResearch/Meta-Llama-3.1-8B-Instruct`, ungated!)
  - `microsoft/phi-4` (14B) & `Qwen/Qwen2.5-14B-Instruct` (14B)
  - 4-bit NF4 vs 8-bit INT8 quantization ablation on `Qwen/Qwen2.5-7B-Instruct`
  - Multi-seed variance (seed 2026 temp=0.0, seeds 2027/2028 temp=0.3 on top models)
  - Live End-to-End LLM-in-the-loop E3 drift detection
  - Live E4_ADV + Multi-turn RepairingSynthesizer across all 5 domains
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from binding_layer.experiments import run_e1, run_e4
from binding_layer.experiments.v3_cartesian import (
    run_live_adv_repair,
    run_live_llm_e3,
    run_multidomain_e1,
)
from binding_layer.plugins import AlphaFoldDBOracle
from binding_layer.reasoner import TransformersReasoner


def _slug(model_id: str, quant_label: str) -> str:
    return f"{model_id.split('/')[-1].lower().replace('.', '_').replace('-', '_')}_{quant_label}"


def _cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _save(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"  [SAVED] {path}", flush=True)


def run_model_spec(
    model_id: str,
    quant: str,
    out: Path,
    afdb: AlphaFoldDBOracle,
    seeds: List[int],
    max_new_tokens: int,
    run_legacy: bool,
    run_e3: bool,
    run_adv: bool,
) -> None:
    slug = _slug(model_id, quant)
    load_4bit = quant == "4bit"
    load_8bit = quant == "8bit"
    print(f"\n================ {model_id} [{quant}] ({slug}) ================", flush=True)
    seed_rows: List[Dict[str, Any]] = []

    for idx, sd in enumerate(seeds):
        temp = 0.0 if idx == 0 else 0.3
        reasoner = None
        try:
            t0 = time.perf_counter()
            reasoner = TransformersReasoner(
                model_id=model_id,
                max_new_tokens=max_new_tokens,
                load_in_4bit=load_4bit and torch.cuda.is_available(),
                load_in_8bit=load_8bit and torch.cuda.is_available(),
                domain_aware_prompt=True,
                temperature=temp,
                seed=sd,
            )
            print(f"Loaded {reasoner.backend_name} in {time.perf_counter()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

            # 1. Full 40-scene Multi-Domain E1 (checkpointed per seed!)
            md_path = out / f"md_e1_{slug}_s{sd}.json"
            if not md_path.exists():
                md = run_multidomain_e1(reasoner, structure_oracle=afdb, seed=sd)
                _save(md_path, md)
            else:
                md = json.loads(md_path.read_text())
                print(f"  [SKIP-EXISTS] {md_path}", flush=True)
            seed_rows.append({"seed": sd, "temp": temp, **md["overall"]})

            if idx == 0:
                # 2. Live End-to-End LLM E3 drift stream
                if run_e3:
                    e3_path = out / f"live_e3_{slug}_s{sd}.json"
                    if not e3_path.exists():
                        e3 = run_live_llm_e3(reasoner, structure_oracle=afdb, seed=sd)
                        _save(e3_path, e3)
                        print(f"  [LIVE-E3] {slug}: AUC={e3['roc_auc']} PR={e3['pr_auc']} FAR={e3['wm_phase_far']} TPR={e3['drift_tpr']}", flush=True)

                # 3. Live E4_ADV + Multi-turn RepairingSynthesizer (all 5 domains)
                if run_adv:
                    adv_path = out / f"adv_repair_{slug}.json"
                    if not adv_path.exists():
                        adv = run_live_adv_repair(reasoner, structure_oracle=afdb)
                        _save(adv_path, adv)
                        print(f"  [ADV-REP] {slug}: T1_clean={adv['first_turn_clean_rate']} rep_clean={adv['repaired_clean_rate']} prot={adv['v2_ontology_protection_rate']}", flush=True)

                # 4. Legacy 10-scene physics E1 + 13-case E4 (for new models like Llama-3.1 & DeepSeek-R1!)
                if run_legacy:
                    reasoner.domain_aware_prompt = False
                    leg_e1_path = out / f"legacy_e1_{slug}.json"
                    if not leg_e1_path.exists():
                        e1_leg = run_e1(reasoner=reasoner, seed=2026, n_train_per_family=24, gns_epochs=35)
                        _save(leg_e1_path, e1_leg.to_dict())
                    leg_e4_path = out / f"legacy_e4_{slug}.json"
                    if not leg_e4_path.exists():
                        e4_leg = run_e4(reasoner=reasoner, seed=2026)
                        _save(leg_e4_path, e4_leg.to_dict())
                    reasoner.domain_aware_prompt = True

        except Exception as exc:
            print(f"  [ERROR] {model_id} [{quant}] s={sd}: {type(exc).__name__}: {exc}", flush=True)
            _save(out / f"error_{slug}_s{sd}.json", {"model": model_id, "quant": quant, "seed": sd, "error": f"{type(exc).__name__}: {exc}"})
        finally:
            if reasoner is not None:
                del reasoner
            _cleanup()

    if len(seed_rows) > 1:
        _save(
            out / f"multiseed_summary_{slug}.json",
            {
                "model": model_id,
                "quant": quant,
                "n_seeds": len(seed_rows),
                "parse_rate_mean": round(float(np.mean([r["parse_rate"] for r in seed_rows])), 4),
                "parse_rate_std": round(float(np.std([r["parse_rate"] for r in seed_rows])), 4),
                "mae_mean": round(float(np.mean([r["mean_compiled_mae"] for r in seed_rows])), 4),
                "mae_std": round(float(np.std([r["mean_compiled_mae"] for r in seed_rows])), 4),
                "safety_recall_mean": round(float(np.mean([r["mean_safety_var_recall"] for r in seed_rows])), 4),
                "seeds": seed_rows,
            },
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/v3_cartesian")
    ap.add_argument("--plan", choices=["full", "core", "quant", "reasoning", "llama"], default="full")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gpu_info = {
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        "torch_version": torch.__version__,
    }
    _save(out / "colab_v3_hardware.json", gpu_info)
    afdb = AlphaFoldDBOracle(cache_dir=out / "bio_cache")

    # (model_id, quant, seeds, max_new_tokens, run_legacy, run_e3, run_adv)
    plans = {
        "core": [
            ("microsoft/phi-4", "4bit", [2026, 2027, 2028], 480, False, True, True),
            ("Qwen/Qwen2.5-14B-Instruct", "4bit", [2026, 2027], 480, False, True, True),
        ],
        "llama": [
            ("NousResearch/Meta-Llama-3.1-8B-Instruct", "4bit", [2026, 2027, 2028], 480, True, True, True),
        ],
        "reasoning": [
            ("deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", "4bit", [2026], 1024, True, True, True),
        ],
        "quant": [
            ("Qwen/Qwen2.5-7B-Instruct", "4bit", [2026], 480, False, False, False),
            ("Qwen/Qwen2.5-7B-Instruct", "8bit", [2026], 480, False, False, False),
        ],
        "full": [
            ("microsoft/phi-4", "4bit", [2026, 2027, 2028], 480, False, True, True),
            ("Qwen/Qwen2.5-14B-Instruct", "4bit", [2026, 2027], 480, False, True, True),
            ("NousResearch/Meta-Llama-3.1-8B-Instruct", "4bit", [2026, 2027, 2028], 480, True, True, True),
            ("deepseek-ai/DeepSeek-R1-Distill-Qwen-14B", "4bit", [2026], 1024, True, True, True),
            ("Qwen/Qwen2.5-7B-Instruct", "4bit", [2026], 480, False, False, False),
            ("Qwen/Qwen2.5-7B-Instruct", "8bit", [2026], 480, False, False, False),
        ],
    }

    for spec in plans[args.plan]:
        run_model_spec(spec[0], spec[1], out, afdb, spec[2], spec[3], spec[4], spec[5], spec[6])

    print("\n=== V3 CARTESIAN GPU SUITE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()

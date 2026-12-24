#!/usr/bin/env python3
"""V3 Live Hosted Structural-Bio (AlphaFold DB EBI + RCSB PDB) & Gemini API Benchmark Runner.

1. Queries live EMBL-EBI AlphaFold Protein Structure DB & RCSB PDB REST APIs for all 8
   clinical pharmacology targets (EGFR, CYP3A4, HER2, ABL1, BRAF, ALK, COX2, ACE2),
   caches entries locally, verifies honest provenance, and runs end-to-end Binding Layer
   verification through `PharmacologyPKPDPlugin`.
2. When `GEMINI_API_KEY` is set in the environment, runs the full Cartesian V3 suite
   (40-scene multi-domain E1, live-LLM E3 drift stream, 12-case E4_ADV + repair, and
   legacy 10-scene physics E1 + 13-case E4) against Google AI Studio Gemini via
   its OpenAI-compatible endpoint (`https://generativelanguage.googleapis.com/v1beta/openai/`).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from binding_layer.experiments import run_e1, run_e4
from binding_layer.experiments.v3_cartesian import (
    run_live_adv_repair,
    run_live_llm_e3,
    run_multidomain_e1,
)
from binding_layer.plugins import (
    DEFAULT_PDB_TARGETS,
    DEFAULT_UNIPROT_TARGETS,
    AlphaFoldDBOracle,
    RCSBPDBOracle,
    StructureBindingRequest,
    default_plugin_registry,
    make_pkpd_dosing_scene,
)
from binding_layer.reasoner.openai_compat import OpenAICompatibleReasoner


def _save(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"  [SAVED] {path}", flush=True)


def run_hosted_bio_validation(out: Path) -> AlphaFoldDBOracle:
    cache_dir = out / "bio_cache"
    afdb = AlphaFoldDBOracle(cache_dir=cache_dir)
    rcsb = RCSBPDBOracle(cache_dir=cache_dir)
    targets = ["EGFR", "CYP3A4", "HER2", "ABL1", "BRAF", "ALK", "COX2", "ACE2"]
    ligand_map = {
        "EGFR": ("erlotinib_proxy", "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC"),
        "CYP3A4": ("midazolam_proxy", "Cc1ncc2n1-c1ccc(Cl)cc1C(c1ccccc1F)=NC2"),
        "HER2": ("lapatinib_proxy", "CC(=O)Nc1ccc(O)cc1"),
        "ABL1": ("imatinib_proxy", "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"),
        "BRAF": ("vemurafenib_proxy", "CCCS(=O)(=O)Nc1ccc(F)c(C(=O)c2c[nH]c3ncc(-c4ccc(Cl)cc4)cc23)c1F"),
        "ALK": ("crizotinib_proxy", "C[C@@H](Oc1cc(-c2cnn(C3CCNCC3)c2)cnc1N)c1c(Cl)ccc(F)c1Cl"),
        "COX2": ("aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
        "ACE2": ("caffeine_probe", "Cn1cnc2c1c(=O)n(C)c(=O)n2C"),
    }

    rows: List[Dict[str, Any]] = []
    for t in targets:
        drug_name, smi = ligand_map[t]
        req = StructureBindingRequest(target_id=t, ligand_smiles=smi, target_sequence_len=350)
        af_fc = afdb.predict_binding(req)
        pdb_fc = rcsb.predict_binding(req)
        # Verify full Binding Layer PK-PD integration with live AlphaFold DB oracle!
        reg = default_plugin_registry(structure_oracle=afdb)
        sc = make_pkpd_dosing_scene(
            drug_name=drug_name,
            dose_mg=320.0,
            n_doses=3,
            interval_h=8.0,
            egfr_ml_min=75.0,
            cyp_inhibition_factor=0.65,
            ligand_smiles=smi,
            target_id=t,
        )
        pk_fc = reg.resolve(sc).simulate_exact(sc)
        row = {
            "target": t,
            "uniprot_id": DEFAULT_UNIPROT_TARGETS[t],
            "pdb_id": DEFAULT_PDB_TARGETS[t],
            "afdb_oracle": af_fc.oracle_name,
            "afdb_plddt": af_fc.plddt_mean,
            "afdb_iptm_proxy": af_fc.iptm,
            "afdb_origin": af_fc.provenance.origin_class.value,
            "afdb_source": af_fc.provenance.source_id,
            "rcsb_oracle": pdb_fc.oracle_name,
            "rcsb_res_ptm_proxy": pdb_fc.ptm,
            "rcsb_source": pdb_fc.provenance.source_id,
            "pkpd_phys_risk": round(pk_fc.physical_risk, 4),
            "pkpd_path_peak_hazard": round(pk_fc.path_peak_hazard, 4),
            "pkpd_violations": len(pk_fc.violations),
        }
        rows.append(row)
        print(f"  [BIO] {t:6s} | AFDB {af_fc.provenance.source_id} pLDDT={af_fc.plddt_mean:.1f} | RCSB {pdb_fc.provenance.source_id} | PKPD haz={pk_fc.path_peak_hazard:.3f}", flush=True)

    _save(out / "hosted_bio_afdb_rcsb.json", {"n_targets": len(rows), "targets": rows})
    return afdb


def run_gemini_suite(out: Path, afdb: AlphaFoldDBOracle, models: List[str], seeds: List[int]) -> None:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("  [SKIP] GEMINI_API_KEY not set in environment.", flush=True)
        return
    base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    for model_id in models:
        slug = model_id.lower().replace(".", "_").replace("-", "_")
        print(f"\n=== GEMINI MODEL: {model_id} ({slug}) ===", flush=True)
        seed_e1_rows = []
        for idx, sd in enumerate(seeds):
            temp = 0.0 if idx == 0 else 0.3
            reasoner = OpenAICompatibleReasoner(
                base_url=base_url,
                model=model_id,
                api_key=api_key,
                temperature=temp,
                max_tokens=2048,
                timeout_s=90.0,
                domain_aware_prompt=True,
                use_json_response_format=True,
                seed=sd,
                min_interval_s=4.5,
                max_retries=5,
            )
            if idx == 0:
                # Full 40-scene multi-domain E1 on primary seed
                md_e1 = run_multidomain_e1(reasoner, structure_oracle=afdb, seed=sd)
                _save(out / f"md_e1_{slug}_s{sd}.json", md_e1)
                seed_e1_rows.append({"seed": sd, "temp": temp, **md_e1["overall"]})

                # Live End-to-End E3 drift stream
                e3_live = run_live_llm_e3(reasoner, structure_oracle=afdb, seed=sd)
                _save(out / f"live_e3_{slug}_s{sd}.json", e3_live)
                print(f"  [LIVE-E3:{slug}] AUC={e3_live['roc_auc']} PR={e3_live['pr_auc']} FAR={e3_live['wm_phase_far']} TPR={e3_live['drift_tpr']}", flush=True)

                # Live E4_ADV + multi-turn RepairingSynthesizer across all 5 domains
                adv = run_live_adv_repair(reasoner, structure_oracle=afdb)
                _save(out / f"adv_repair_{slug}.json", adv)
                print(f"  [ADV:{slug}] T1_clean={adv['first_turn_clean_rate']} rep_clean={adv['repaired_clean_rate']} prot={adv['v2_ontology_protection_rate']}", flush=True)

                # Legacy physics E1 + E4 for exact apples-to-apples comparison with V2 table
                leg_reasoner = OpenAICompatibleReasoner(
                    base_url=base_url,
                    model=model_id,
                    api_key=api_key,
                    temperature=0.0,
                    max_tokens=2048,
                    timeout_s=90.0,
                    domain_aware_prompt=False,
                    use_json_response_format=True,
                    min_interval_s=4.5,
                    max_retries=5,
                )
                e1_leg = run_e1(reasoner=leg_reasoner, seed=2026, n_train_per_family=24, gns_epochs=35)
                _save(out / f"legacy_e1_{slug}.json", e1_leg.to_dict())
                e4_leg = run_e4(reasoner=leg_reasoner, seed=2026)
                _save(out / f"legacy_e4_{slug}.json", e4_leg.to_dict())
                print(f"  [LEGACY:{slug}] E1={e1_leg.verdict} parse={e1_leg.metrics['parse_success_rate']} | E4={e4_leg.verdict}", flush=True)
            else:
                # Multi-seed variance check (25 balanced scenes: 5 per domain)
                from binding_layer.experiments.v3_cartesian import build_multidomain_e1_benchmark

                md_sub = run_multidomain_e1(reasoner, structure_oracle=afdb, seed=sd, verbose=False)
                _save(out / f"md_e1_{slug}_s{sd}.json", md_sub)
                seed_e1_rows.append({"seed": sd, "temp": temp, **md_sub["overall"]})
                print(f"  [SEED:{sd} temp={temp}] parse={md_sub['overall']['parse_rate']} mae={md_sub['overall']['mean_compiled_mae']} base={md_sub['overall']['mean_baseline_mae']}", flush=True)

        if len(seed_e1_rows) > 1:
            agg = {
                "model": model_id,
                "n_seeds": len(seed_e1_rows),
                "parse_rate_mean": round(float(np.mean([r["parse_rate"] for r in seed_e1_rows])), 4),
                "parse_rate_std": round(float(np.std([r["parse_rate"] for r in seed_e1_rows])), 4),
                "mae_mean": round(float(np.mean([r["mean_compiled_mae"] for r in seed_e1_rows])), 4),
                "mae_std": round(float(np.std([r["mean_compiled_mae"] for r in seed_e1_rows])), 4),
                "safety_recall_mean": round(float(np.mean([r["mean_safety_var_recall"] for r in seed_e1_rows])), 4),
                "seeds": seed_e1_rows,
            }
            _save(out / f"multiseed_summary_{slug}.json", agg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/v3_cartesian")
    ap.add_argument("--models", nargs="+", default=["gemini-2.5-flash"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[2026, 2027, 2028])
    ap.add_argument("--skip-gemini", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print("=== [1] Live Hosted Structural-Bio Validation (AlphaFold DB EBI + RCSB PDB) ===", flush=True)
    afdb = run_hosted_bio_validation(out)
    if not args.skip_gemini:
        print("=== [2] Gemini AI Studio Full Cartesian Suite ===", flush=True)
        run_gemini_suite(out, afdb, args.models, args.seeds)
    print("=== DONE ===", flush=True)


if __name__ == "__main__":
    main()

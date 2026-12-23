#!/usr/bin/env python3
"""Colab Free-Tier T4 GPU Experiment Suite for The Binding Layer (v0.2).

Runs 4-bit quantized Qwen2.5-7B-Instruct on a single 15 GB T4 GPU to cleanly test:
  1. E1 (7B LLM + baseline 24/family GNS): isolates LLM compiler scaling vs V1 1.5B.
  2. E1 (7B LLM + scaled 150/family, 60-epoch GNS): tests combined LLM + GNS scaling.
  3. E4 (real 7B LLM native spontaneous-omission rate on indirect cues).
  4. Multi-scientific plugin latency on the Colab runtime (MuJoCo 3D, PyMunk, RDKit, PK-PD).

Checkpoints every result immediately to results/colab_gpu/*.json so nothing is lost.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from pathlib import Path

import torch

from binding_layer.experiments import run_e1, run_e4
from binding_layer.plugins import default_plugin_registry, make_pkpd_dosing_scene, smiles_to_typed_scene
from binding_layer.reasoner import TransformersReasoner
from binding_layer.schema import Entity, EntityKind, FrameDisclosure, TypedScene, VariableEntry, DomainChannel, qty


def main() -> None:
    out = Path("results/colab_gpu")
    out.mkdir(parents=True, exist_ok=True)

    gpu_info = {
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2) if torch.cuda.is_available() else 0.0,
        "torch_version": torch.__version__,
    }
    print("=== Hardware ===", json.dumps(gpu_info), flush=True)
    (out / "hardware.json").write_text(json.dumps(gpu_info, indent=2))

    model_id = os.environ.get("BL_GPU_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    print(f"=== Loading {model_id} (4-bit NF4) ===", flush=True)
    t_load = time.perf_counter()
    reasoner = TransformersReasoner(model_id=model_id, max_new_tokens=420, load_in_4bit=torch.cuda.is_available())
    print(f"Loaded {reasoner.backend_name} in {time.perf_counter() - t_load:.1f}s", flush=True)

    # 1. E1 matched GNS (isolates 1.5B -> 7B LLM compiler gain)
    print("=== [1/4] E1 (7B LLM, matched 24/family, 35 epochs GNS) ===", flush=True)
    t0 = time.perf_counter()
    e1_match = run_e1(reasoner=reasoner, seed=2026, n_train_per_family=24, gns_epochs=35)
    print(f"E1-matched ({time.perf_counter() - t0:.1f}s): {e1_match.verdict} {e1_match.metrics}", flush=True)
    (out / "e1_7b_matched_gns.json").write_text(json.dumps(e1_match.to_dict(), indent=2))

    # 2. E1 scaled GNS (tests larger multi-domain GNS corpus + 7B LLM)
    print("=== [2/4] E1 (7B LLM, scaled 150/family, 60 epochs GNS) ===", flush=True)
    t0 = time.perf_counter()
    e1_scaled = run_e1(reasoner=reasoner, seed=2026, n_train_per_family=150, gns_epochs=60)
    print(f"E1-scaled ({time.perf_counter() - t0:.1f}s): {e1_scaled.verdict} {e1_scaled.metrics}", flush=True)
    (out / "e1_7b_scaled_gns.json").write_text(json.dumps(e1_scaled.to_dict(), indent=2))

    # 3. E4 native spontaneous-omission test on real 7B LLM
    print("=== [3/4] E4 (real 7B LLM spontaneous omissions) ===", flush=True)
    t0 = time.perf_counter()
    e4 = run_e4(reasoner=reasoner, seed=2026)
    print(f"E4 ({time.perf_counter() - t0:.1f}s): {e4.verdict} {e4.metrics}", flush=True)
    (out / "e4_7b_gpu.json").write_text(json.dumps(e4.to_dict(), indent=2))

    # 4. Plugin exact-kernel latency on Colab VM
    print("=== [4/4] Multi-domain plugin latency ===", flush=True)
    reg = default_plugin_registry()
    mj = TypedScene(domain_family="mujoco_3d", scenario_code="mj_lat", entities=[Entity(entity_id="c", kind=EntityKind.RIGID_BODY, role="crate", properties={"mass": qty(120.0, "kg"), "radius": qty(0.3, "m")}, state={"z": qty(1.5, "m"), "vx": qty(2.0, "m/s")})], global_parameters={"friction_coeff": qty(0.4, "coeff")}, frame=FrameDisclosure(included_variables=[VariableEntry(variable_name="mass", entity_id="c", domain=DomainChannel.PHYSICAL, unit="kg", provenance_source_id="s")], time_horizon=qty(1.5, "second"), time_step=qty(0.1, "second")))
    pm = TypedScene(domain_family="pymunk_2d", scenario_code="pm_lat", entities=[Entity(entity_id="b", kind=EntityKind.PARTICLE, role="ball", properties={"mass": qty(5.0, "kg"), "radius": qty(0.25, "m")}, state={"y": qty(2.5, "m")})], global_parameters={"friction_coeff": qty(0.3, "coeff"), "slope_angle": qty(15.0, "degree")}, frame=FrameDisclosure(included_variables=[VariableEntry(variable_name="mass", entity_id="b", domain=DomainChannel.PHYSICAL, unit="kg", provenance_source_id="s")], time_horizon=qty(1.5, "second"), time_step=qty(0.1, "second")))
    ch = smiles_to_typed_scene("CC(=O)Oc1ccccc1C(=O)O", "aspirin")
    pk = make_pkpd_dosing_scene("pk_lat", dose_mg=200.0, n_doses=3, interval_h=8.0, egfr_ml_min=75.0, cyp_inhibition_factor=0.6)
    lat = {}
    for label, sc in [("MuJoCo 3D", mj), ("PyMunk 2D", pm), ("RDKit Chem", ch), ("PK-PD ODE", pk)]:
        plugin = reg.resolve(sc)
        times = []
        for _ in range(10):
            ts = time.perf_counter()
            plugin.simulate_exact(sc)
            times.append((time.perf_counter() - ts) * 1000.0)
        lat[label] = round(statistics.median(times), 2)
    print("Plugin median latency (ms):", lat, flush=True)
    (out / "colab_plugin_latency.json").write_text(json.dumps({"hardware": gpu_info, "median_ms": lat}, indent=2))

    print("=== ALL COLAB GPU EXPERIMENTS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()

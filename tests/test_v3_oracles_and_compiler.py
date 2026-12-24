"""Tests for V3 multi-domain compiler fixes, DeepSeek-R1 <think> stripping, and hosted bio oracles."""

from __future__ import annotations

import json
from pathlib import Path

from binding_layer.experiments.v3_cartesian import build_multidomain_e1_benchmark
from binding_layer.plugins import (
    AlphaFoldDBOracle,
    RCSBPDBOracle,
    StructureBindingRequest,
    default_plugin_registry,
)
from binding_layer.reasoner.local_llm import _extract_json_object, json_to_typed_scene
from binding_layer.reasoner.prompts import get_compile_prompts


def test_r1_think_block_stripping() -> None:
    raw = (
        '<think>\nLet me analyze {"wrong": 1} carefully.\n'
        'Wait, the user wants chemistry with aspirin.\n</think>\n'
        '```json\n{"domain_family":"chemistry","scenario_code":"asp","t_s":10,"smiles":"CC(=O)Oc1ccccc1C(=O)O",'
        '"g":{},"e":[{"id":"mol_main","k":"molecule","r":"aspirin","p":{"dose":[100,"mg"]},"s":{}}],"rel":[],"c":[],"haz":0.2,"succ":0.8}\n```'
    )
    obj = _extract_json_object(raw)
    assert obj["domain_family"] == "chemistry"
    prop = json_to_typed_scene(obj, "aspirin", "chemistry", "asp", "test_r1")
    assert prop.scene.domain_family == "chemistry"
    assert any(t.startswith("smi0:") for t in prop.scene.entities[0].tags)


def test_domain_prompts_and_routing() -> None:
    for dom in ("pymunk_2d", "mujoco_3d", "chemistry", "pharmacology", "workflow"):
        sys_p, usr_t = get_compile_prompts(dom, domain_aware=True)
        assert dom in sys_p
        assert "{description}" in usr_t
    # Legacy default remains intact when domain_aware=False
    sys_leg, _ = get_compile_prompts("chemistry", domain_aware=False)
    assert "bridge_truss" in sys_leg


def test_multidomain_e1_all_40_ground_truth_scenes_execute() -> None:
    reg = default_plugin_registry()
    samples = build_multidomain_e1_benchmark()
    assert len(samples) == 40
    by_dom: dict[str, int] = {}
    for s in samples:
        by_dom[s.domain_family] = by_dom.get(s.domain_family, 0) + 1
        fc = reg.resolve(s.ground_truth_scene).simulate_exact(s.ground_truth_scene)
        assert 0.0 <= fc.physical_risk <= 1.0
        assert 0.0 <= fc.path_peak_hazard <= 1.0
    assert by_dom == {
        "pymunk_2d": 8,
        "mujoco_3d": 8,
        "chemistry": 8,
        "pharmacology": 8,
        "workflow": 8,
    }


def test_afdb_and_rcsb_oracles_with_cache(tmp_path: Path) -> None:
    (tmp_path / "afdb_P00533.json").write_text(
        json.dumps(
            {
                "modelEntityId": "AF-P00533-F1",
                "globalMetricValue": 75.94,
                "fractionPlddtVeryLow": 0.228,
                "fractionPlddtHigh": 0.45,
                "fractionPlddtConfident": 0.25,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "pdb_1M17.json").write_text(
        json.dumps({"rcsb_entry_info": {"resolution_combined": [2.6]}}),
        encoding="utf-8",
    )
    af = AlphaFoldDBOracle(cache_dir=tmp_path)
    fc = af.predict_binding(StructureBindingRequest(target_id="EGFR", ligand_smiles="CCO", target_sequence_len=320))
    assert fc.plddt_mean == 75.94
    assert "AF-P00533-F1" in fc.provenance.source_id

    rc = RCSBPDBOracle(cache_dir=tmp_path)
    fc2 = rc.predict_binding(StructureBindingRequest(target_id="EGFR", ligand_smiles="CCO", target_sequence_len=320))
    assert "1M17" in fc2.provenance.source_id
    assert 0.55 <= fc2.ptm <= 0.98

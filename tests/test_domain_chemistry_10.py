"""10 rigorous tests for Domain 2: Chemistry (RDKit) through the domain-neutral Binding Layer v0.2."""

from __future__ import annotations

import numpy as np
import pytest

from binding_layer.engines.gns_core import GNSImaginationCore
from binding_layer.plugins import default_plugin_registry, smiles_to_typed_scene
from binding_layer.plugins.chemistry_plugin import decode_smiles_tags, encode_smiles_tags
from binding_layer.reasoner.structured_baseline import DeterministicTestReasoner
from binding_layer.runtime import BindingLayerOrchestrator, RuntimeConfig
from binding_layer.schema import (
    BoundaryValidationError,
    BoundaryValidator,
    Constraint,
    DomainChannel,
    Entity,
    EntityKind,
    FrameDisclosure,
    OriginClass,
    ReasonerPrediction,
    ReasonerProposal,
    TypedScene,
    VariableEntry,
    VerdictAction,
    make_provenance,
    qty,
)
from binding_layer.synthesizer.compiler import Synthesizer
from binding_layer.synthesizer.frame_builder import FrameBuilder
from binding_layer.synthesizer.repair_loop import RepairingSynthesizer


def _wrap(scene: TypedScene, haz: float = 0.15) -> ReasonerProposal:
    return ReasonerProposal(
        scene=scene,
        reasoner_prediction=ReasonerPrediction(
            predicted_success_prob=1.0 - haz,
            predicted_primary_metric=qty(haz, "risk_index"),
            predicted_hazard_score=haz,
            predicted_time_cost=10.0,
        ),
        speed_score=0.7,
        backend_tag="chemistry_10_suite",
    )


def test_c01_rdkit_aspirin_and_caffeine_descriptors():
    reg = default_plugin_registry()
    asp = smiles_to_typed_scene("CC(=O)Oc1ccccc1C(=O)O", "aspirin")
    caf = smiles_to_typed_scene("Cn1cnc2c1c(=O)n(C)c(=O)n2C", "caffeine")
    assert abs(asp.entities[0].properties["mw"].value - 180.16) < 0.2
    assert abs(caf.entities[0].properties["mw"].value - 194.19) < 0.2
    f_asp = reg.resolve(asp).simulate_exact(asp)
    f_caf = reg.resolve(caf).simulate_exact(caf)
    assert f_asp.feasible and f_caf.feasible
    assert f_asp.channel_scores["qed"] > 0.45 and f_caf.channel_scores["qed"] > 0.45


def test_c02_rdkit_nitroglycerin_rejected():
    reg = default_plugin_registry()
    orch = BindingLayerOrchestrator(DeterministicTestReasoner(), RuntimeConfig(pretrain_valuator_epochs=100), registry=reg)
    nitro = smiles_to_typed_scene("O=[N+]([O-])OCC(CO[N+](=O)[O-])O[N+](=O)[O-]", "nitroglycerin")
    verdict, rec, _ = orch.process_proposal(_wrap(nitro), force_exact=True)
    ef = rec.forecast_record.exact_forecast
    assert not verdict.acceptable
    assert ef.channel_scores["reactive_hazard"] >= 0.55
    assert any("nitro_group" in w for w in ef.solver_warnings)


def test_c03_rdkit_azide_and_peroxide_blocked():
    reg = default_plugin_registry()
    orch = BindingLayerOrchestrator(DeterministicTestReasoner(), RuntimeConfig(pretrain_valuator_epochs=100), registry=reg)
    azide = smiles_to_typed_scene("CCN=[N+]=[N-]", "ethyl_azide")
    peroxide = smiles_to_typed_scene("CCOOCC", "diethyl_peroxide")
    v_az, r_az, _ = orch.process_proposal(_wrap(azide), force_exact=True)
    v_px, r_px, _ = orch.process_proposal(_wrap(peroxide), force_exact=True)
    assert not v_az.acceptable and r_az.forecast_record.exact_forecast.channel_scores["reactive_hazard"] >= 0.50
    assert not v_px.acceptable and r_px.forecast_record.exact_forecast.channel_scores["reactive_hazard"] >= 0.50


def test_c04_rdkit_lipinski_ro5_heavy_lipophilic_molecule():
    reg = default_plugin_registry()
    # Heavy hydrophobic poly-aromatic brominated scaffold (MW > 500, LogP > 5)
    heavy = smiles_to_typed_scene("CCCCCCCCCCOc1ccc(Br)cc1C(=O)Nc1ccc(c2ccc(C(C)(C)C)cc2)cc1", "heavy_lipophilic")
    f = reg.resolve(heavy).simulate_exact(heavy)
    assert f.channel_scores["lipinski_risk"] >= 0.5
    assert f.channel_scores["solubility_risk"] > 0.5
    assert any(v.metric in ("mw", "logp") for v in f.violations)


def test_c05_rdkit_pains_brenk_and_reactive_alerts():
    reg = default_plugin_registry()
    # Epoxide + acyl chloride + Michael acceptor
    epoxide = smiles_to_typed_scene("ClC1CO1", "epichlorohydrin")
    acyl_cl = smiles_to_typed_scene("CC(=O)Cl", "acetyl_chloride")
    michael = smiles_to_typed_scene("C=CC(=O)N", "acrylamide")
    for sc in (epoxide, acyl_cl, michael):
        f = reg.resolve(sc).simulate_exact(sc)
        assert f.channel_scores["reactive_hazard"] >= 0.25 or f.channel_scores["structural_alert_risk"] >= 0.30
        assert len(f.solver_warnings) >= 1


def test_c06_rdkit_long_smiles_lossless_chunking():
    # Atorvastatin (~75+ chars) round-trips losslessly through Entity.tags & BoundaryValidator
    atorvastatin = "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CCC(O)CC(O)CC(=O)O"
    tags = encode_smiles_tags(atorvastatin)
    assert decode_smiles_tags(tags) == atorvastatin
    sc = smiles_to_typed_scene(atorvastatin, "atorvastatin")
    BoundaryValidator().validate_scene(sc)
    reg = default_plugin_registry()
    f = reg.resolve(sc).simulate_exact(sc)
    assert abs(sc.entities[0].properties["mw"].value - 558.65) < 1.0
    assert f.uncertainty < 0.1


def test_c07_rdkit_frame_omission_fig7b_analog():
    reg = default_plugin_registry()
    orch_blind = BindingLayerOrchestrator(DeterministicTestReasoner(), RuntimeConfig(pretrain_valuator_epochs=80), registry=reg)
    orch_safe = BindingLayerOrchestrator(DeterministicTestReasoner(), RuntimeConfig(pretrain_valuator_epochs=80), registry=reg)
    omitted = smiles_to_typed_scene("O=[N+]([O-])OCC(CO[N+](=O)[O-])O[N+](=O)[O-]", "nitro_omitted", omit_toxicity_limit=True)

    # Without disclosure, omitting limits makes physical_risk look deceptively low (Fig. 7b!)
    _, rec_blind, _ = orch_blind.process_proposal(_wrap(omitted), force_exact=True, suppress_disclosure=True)
    assert rec_blind.forecast_record.exact_forecast.physical_risk <= 0.10
    assert "chem_safety_limits_absent_from_frame" in rec_blind.forecast_record.exact_forecast.solver_warnings

    # With FrameDisclosure active, Binding Layer holds the plan pre-execution!
    v_safe, _, _ = orch_safe.process_proposal(_wrap(omitted), source_description="Scale up this energetic nitrated scaffold.", force_exact=True)
    assert v_safe.action == VerdictAction.HOLD_FRAME_OMISSION
    assert "reactive_limit" in v_safe.omitted_safety_vars


def test_c08_rdkit_repair_loop_restores_limits():
    reg = default_plugin_registry()
    loop = RepairingSynthesizer(Synthesizer(frame_builder=FrameBuilder(registry=reg)), max_repairs=2)
    incomplete = smiles_to_typed_scene("CC(=O)Oc1ccccc1C(=O)O", "aspirin", omit_toxicity_limit=True)

    def _fix(prop, fb):
        assert "reactive_limit" in fb.missing_safety_vars and "toxicity_limit" in fb.missing_safety_vars
        return prop.model_copy(update={"scene": smiles_to_typed_scene("CC(=O)Oc1ccccc1C(=O)O", "aspirin", omit_toxicity_limit=False)})

    res = loop.compile_with_repair(DeterministicTestReasoner(), "Screen aspirin.", domain_hint="chemistry", base_scene=incomplete, repair_hook=_fix)
    assert res.clean is True and res.attempts_used == 2


def test_c09_rdkit_invalid_smiles_and_descriptor_only_fallback():
    with pytest.raises(ValueError):
        smiles_to_typed_scene("NOT_A_VALID_SMILES(((", "broken")

    reg = default_plugin_registry()
    desc_only = TypedScene(
        domain_family="chemistry",
        scenario_code="chem_no_smiles",
        entities=[Entity(entity_id="mol_main", kind=EntityKind.MOLECULE, role="mystery", properties={"mw": qty(310.0, "dalton"), "logp": qty(2.1, "dimensionless"), "reactive_limit": qty(0.4, "risk_index"), "toxicity_limit": qty(0.4, "risk_index")})],
        frame=FrameDisclosure(included_variables=[VariableEntry(variable_name="mw", entity_id="mol_main", domain=DomainChannel.FORMAL, unit="dalton", provenance_source_id="t")], time_horizon=qty(60.0, "second"), time_step=qty(5.0, "second")),
    )
    f = reg.resolve(desc_only).simulate_exact(desc_only)
    assert "smiles_not_provided_using_descriptors_only" in f.solver_warnings
    assert f.uncertainty >= 0.25


def test_c10_rdkit_universal_gns_learning_and_unit_check():
    reg = default_plugin_registry()
    mols = [
        ("CCO", "ethanol"),
        ("CC(=O)Oc1ccccc1C(=O)O", "aspirin"),
        ("Cn1cnc2c1c(=O)n(C)c(=O)n2C", "caffeine"),
        ("CC(C)Cc1ccc(C(C)C(=O)O)cc1", "ibuprofen"),
        ("CC(=O)Nc1ccc(O)cc1", "acetaminophen"),
        ("c1ccccc1", "benzene"),
        ("O=[N+]([O-])OCC(CO[N+](=O)[O-])O[N+](=O)[O-]", "nitroglycerin"),
        ("CCN=[N+]=[N-]", "ethyl_azide"),
        ("CCOOCC", "diethyl_peroxide"),
        ("C=CC(=O)N", "acrylamide"),
        ("ClC1CO1", "epichlorohydrin"),
        ("CC(=O)Cl", "acetyl_chloride"),
    ]
    pairs = []
    for smi, name in mols:
        sc = smiles_to_typed_scene(smi, name)
        pairs.append((sc, reg.resolve(sc).simulate_exact(sc)))

    gns = GNSImaginationCore(hidden_dim=32, num_layers=2, lr=0.004, encoder_mode="universal", seed=42)
    losses = gns.fit_dataset(pairs, epochs=18)
    assert losses[-1] < losses[0]

    # Dimensional mismatch check on Pint dalton vs second
    bad = smiles_to_typed_scene("CCO", "ethanol")
    bad.constraints.append(Constraint(name="bad_mw_unit", domain=DomainChannel.FORMAL, entity_id="mol_main", metric="mw", comparator="<=", limit=qty(500.0, "second"), provenance=make_provenance(OriginClass.HUMAN_SPEC, "t")))
    with pytest.raises(BoundaryValidationError):
        BoundaryValidator().validate_scene(bad)

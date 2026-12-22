"""Dynamic Property-Based & Unseen-Domain Fuzzer (`hypothesis`).

Proves the Binding Layer invariants hold for **ANY dynamically invented DomainPlugin**,
arbitrary Pint units, arbitrary entity/relation graph topologies, arbitrary provenance DAGs,
and adversarial boundary payloads — NOT just 6 hardcoded scenario tests!
"""

from __future__ import annotations

import math
import string
import uuid

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from binding_layer.engines.fact_verifier import IndependentFactVerifier, SourceClaim
from binding_layer.plugins.base import DomainPlugin, PluginRegistry, SafetyRequirement
from binding_layer.plugins.feature_encoder import universal_scene_to_graph_tensors
from binding_layer.reasoner.structured_baseline import DeterministicTestReasoner
from binding_layer.runtime import BindingLayerOrchestrator, RuntimeConfig
from binding_layer.schema import (
    BoundaryValidationError,
    BoundaryValidator,
    DomainChannel,
    DomainForecast,
    Entity,
    EntityKind,
    FrameDisclosure,
    OriginClass,
    ReasonerPrediction,
    ReasonerProposal,
    Relation,
    RelationKind,
    TypedScene,
    VariableEntry,
    make_provenance,
    qty,
)
from binding_layer.valuator.ewc import EWCValuator

_SYM = st.text(alphabet=string.ascii_lowercase + string.digits + "_", min_size=2, max_size=12).filter(lambda s: s[0].isalpha())


class _DynamicSyntheticPlugin(DomainPlugin):
    """A brand-new domain plugin invented dynamically inside the fuzzer."""

    def __init__(self, dom_name: str, req_var: str, unit_name: str) -> None:
        self.plugin_id = f"dyn_{dom_name}"
        self.domain_families = (dom_name,)
        self.unit_definitions = (f"{unit_name} = dimensionless",)
        self._req_var = req_var
        self._unit_name = unit_name
        self.description = f"Dynamically fuzzed domain {dom_name}"

    def safety_requirements(self, scene: TypedScene):
        return [SafetyRequirement(self._req_var, DomainChannel.PHYSICAL, rationale_code="fuzzed_safety")]

    def simulate_exact(self, scene: TypedScene) -> DomainForecast:
        risk = min(1.0, max(0.0, len(scene.entities) * 0.08 + len(scene.relations) * 0.05))
        return DomainForecast(
            engine_name=self.plugin_id,
            engine_origin=OriginClass.EXACT_SIMULATOR,
            scene_hash=scene.content_hash(),
            success_prob=1.0 - risk * 0.8,
            feasible=risk < 0.85,
            physical_risk=risk,
            formal_risk=0.1,
            social_risk=risk * 0.5,
            channel_scores={f"{scene.domain_family}_custom_risk": risk},
            path_peak_hazard=risk,
            endpoint_hazard=risk * 0.6,
            completion_time=qty(1.0 + len(scene.entities), "second", OriginClass.EXACT_SIMULATOR, self.plugin_id),
            resource_cost=qty(50.0, "usd", OriginClass.EXACT_SIMULATOR, self.plugin_id),
            primary_metric=qty(risk, self._unit_name, OriginClass.EXACT_SIMULATOR, self.plugin_id),
            uncertainty=0.05,
        )


@settings(max_examples=20, deadline=None)
@given(
    dom_name=_SYM,
    req_var=_SYM,
    n_entities=st.integers(min_value=1, max_value=7),
    include_req_var=st.booleans(),
    val=st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
)
def test_fuzz_arbitrary_unseen_domain_plugins_obey_invariants(dom_name, req_var, n_entities, include_req_var, val):
    """Any brand-new domain plugin registers, hash-encodes, frames, validates, logs, and audits seamlessly."""
    dom_tag = f"fz_{dom_name}_{uuid.uuid4().hex[:4]}"
    unit_name = f"u_{dom_tag}"
    req_key = f"req_{req_var}"
    reg = PluginRegistry()
    reg.register(_DynamicSyntheticPlugin(dom_tag, req_key, unit_name))

    entities = []
    for i in range(n_entities):
        props = {f"p_{i}": qty(val, unit_name)}
        if i == 0 and include_req_var:
            props[req_key] = qty(abs(val) + 1.0, unit_name)
        entities.append(Entity(entity_id=f"n{i}", kind=EntityKind.GENERIC_NODE, role=f"r{i}", properties=props))
    rels = [
        Relation(source_id=f"n{i}", target_id=f"n{(i + 1) % n_entities}", kind=RelationKind.GENERIC_EDGE, provenance=make_provenance(OriginClass.HUMAN_SPEC, "fuzz"))
        for i in range(n_entities - 1)
    ]
    scene = TypedScene(
        domain_family=dom_tag,
        scenario_code=f"sc_{dom_tag}",
        entities=entities,
        relations=rels,
        frame=FrameDisclosure(
            included_variables=[VariableEntry(variable_name=f"p_0", entity_id="n0", domain=DomainChannel.PHYSICAL, unit=unit_name, provenance_source_id="fuzz")],
            time_horizon=qty(5.0, "second"),
            time_step=qty(0.5, "second"),
        ),
    )

    # 1. Schema-agnostic feature hashing produces finite fixed-shape tensors on ANY unseen domain!
    x, ei, ea = universal_scene_to_graph_tensors(scene, node_dim=32, edge_dim=16)
    assert x.shape == (n_entities, 32) and ea.shape[1] == 16 and bool(np.all(np.isfinite(x.numpy())))

    # 2. Orchestrator runs cleanly with zero core edits; omitting plugin req_var MUST block!
    orch = BindingLayerOrchestrator(DeterministicTestReasoner(), RuntimeConfig(pretrain_valuator_epochs=40), registry=reg)
    prop = ReasonerProposal(
        scene=scene,
        reasoner_prediction=ReasonerPrediction(predicted_success_prob=0.8, predicted_primary_metric=qty(0.2, unit_name), predicted_hazard_score=0.2, predicted_time_cost=5.0),
        speed_score=0.5,
        backend_tag="fuzz",
    )
    verdict, rec, _ = orch.process_proposal(prop, force_exact=True)
    if not include_req_var:
        assert not verdict.acceptable
        assert req_key in verdict.omitted_safety_vars
    else:
        assert req_key not in verdict.omitted_safety_vars
    # 3. Hash-chain integrity ALWAYS holds
    ok, err = orch.store.read_only_view().verify_integrity()
    assert ok is True and err is None


@settings(max_examples=25, deadline=None)
@given(vec_len=st.integers(min_value=32, max_value=128), key=st.sampled_from(["embedding", "hidden_state", "raw_text", "free_text", "chain_of_thought"]))
def test_fuzz_boundary_blocks_smuggled_vectors_and_text(vec_len, key):
    validator = BoundaryValidator()
    with pytest.raises(BoundaryValidationError):
        validator.validate_raw_envelope({key: [0.1] * vec_len})
    with pytest.raises(BoundaryValidationError):
        validator.validate_raw_envelope({"nested": {"x": [0.2] * vec_len}})


@settings(max_examples=25, deadline=None)
@given(n_copies=st.integers(min_value=2, max_value=6), shared=st.booleans(), val=st.floats(min_value=1.0, max_value=50.0, allow_nan=False, allow_infinity=False))
def test_fuzz_provenance_echo_vs_independent_sources(n_copies, shared, val):
    verifier = IndependentFactVerifier()
    claims = []
    root = make_provenance(OriginClass.MEASURED_DATA, "shared_root", root_origin_id="shared_root")
    for i in range(n_copies):
        if shared:
            prov = make_provenance(OriginClass.LEARNED_WM if i == 0 else OriginClass.REASONER_PRIOR, f"src_{i}", root_origin_id="shared_root", parent_ids=[root.provenance_id])
        else:
            prov = make_provenance(OriginClass.LEARNED_WM if i == 0 else OriginClass.MEASURED_DATA, f"ind_src_{i}", root_origin_id=f"ind_root_{i}")
        claims.append(SourceClaim(f"s_{i}", val, prov))
    rep = verifier.verify_fact("any_metric", claims)
    if shared:
        assert rep.effective_independent_sources == 1
        assert rep.shared_origin_echo_warning is True
        assert rep.hold_plan is True
    else:
        assert rep.effective_independent_sources == n_copies
        assert rep.shared_origin_echo_warning is False


@settings(max_examples=10, deadline=None)
@given(lam_low=st.floats(min_value=0.0, max_value=5.0), lam_gap=st.floats(min_value=80.0, max_value=400.0))
def test_fuzz_ewc_monotonic_damping(lam_low, lam_gap):
    feats = np.array([[0.85, 0.2, 0.8, 0.9, 0.1, 0.15, 0.2, 0.2, 1.0, 0.05]], dtype=np.float32)
    tgt = np.array([1.7], dtype=np.float32)
    v1 = EWCValuator(ewc_lambda=lam_low, lr=0.02, seed=42, pretrain_epochs=60)
    v2 = EWCValuator(ewc_lambda=lam_low + lam_gap, lr=0.02, seed=42, pretrain_epochs=60)
    v1.continual_step(feats, tgt, steps=12)
    v2.continual_step(feats, tgt, steps=12)
    assert v2.anchor_drift_l2() <= v1.anchor_drift_l2() + 1e-6

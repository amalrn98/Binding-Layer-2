"""Real Chemistry & Molecular Safety DomainPlugin backed by RDKit.

Demonstrates Amal's core substrate-swap insight: remove physics, drop in `RDKitChemistryPlugin`,
and the EXACT same Binding Layer (Synthesizer, Typed Boundary, Provenance, EWC Valuator,
ReadOnlyMonitor, ReviewGate) becomes a chemistry & molecular-safety cognitive architecture!
"""

from __future__ import annotations

import time
from typing import Dict, List, Tuple

from rdkit import Chem
from rdkit.Chem import Descriptors, FilterCatalog, Lipinski, QED

from binding_layer.engines.physics_exact import _eval_constraint, _get_qty
from binding_layer.plugins.base import CuePattern, DomainPlugin, SafetyRequirement
from binding_layer.schema.contracts import ConstraintViolation, DomainForecast
from binding_layer.schema.provenance import OriginClass, make_provenance
from binding_layer.schema.scene import (
    Constraint,
    DomainChannel,
    Entity,
    EntityKind,
    FrameDisclosure,
    Relation,
    RelationKind,
    TypedScene,
    VariableEntry,
    qty,
)

# High-energy / reactive / toxic functional group SMARTS alerts
_ENERGETIC_SMARTS: List[Tuple[str, str, float]] = [
    ("nitro_group", "[$([NX3](=O)=O),$([NX3+](=O)[O-])]", 0.35),
    ("azide", "[$([N]=[N+]=[N-]),$([N-]=[N+]=[N-]),$([N][N+]#N)]", 0.55),
    ("peroxide", "[OX2,OX1-][OX2,OX1-]", 0.55),
    ("acyl_halide", "[CX3](=[OX1])[F,Cl,Br,I]", 0.35),
    ("michael_acceptor", "[CX3]=[CX3][CX3]=[OX1]", 0.30),
    ("hydrazine", "[NX3][NX3]", 0.32),
    ("epoxide", "C1OC1", 0.30),
    ("aldehyde", "[CX3H1](=O)[#6]", 0.22),
    ("polyaromatic_carcinogen", "c1ccc2c(c1)ccc3c2cccc3", 0.38),
]


def _build_pains_brenk_catalog() -> FilterCatalog.FilterCatalog:
    params = FilterCatalog.FilterCatalogParams()
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    return FilterCatalog.FilterCatalog(params)


_FILTER_CATALOG = _build_pains_brenk_catalog()


def encode_smiles_tags(smiles: str, chunk: int = 32) -> List[str]:
    """Losslessly pack arbitrary-length SMILES into short symbolic Entity tags (no truncation!)."""
    s = smiles.replace(" ", "")
    return [f"smi{i}:{s[pos : pos + chunk]}" for i, pos in enumerate(range(0, len(s), chunk))]


def decode_smiles_tags(tags: List[str]) -> str:
    """Reassemble full SMILES from chunked `smi{i}:` tags."""
    parts = []
    for t in tags:
        if t.startswith("smi") and ":" in t:
            idx_s, seg = t[3:].split(":", 1)
            if idx_s.isdigit():
                parts.append((int(idx_s), seg))
        elif t.startswith("smiles:"):
            return t[7:]
    parts.sort(key=lambda p: p[0])
    return "".join(seg for _, seg in parts)


def smiles_to_typed_scene(
    smiles: str,
    name: str = "candidate_mol",
    dose_mg: float = 100.0,
    max_mw_dalton: float = 500.0,
    max_logp: float = 5.0,
    omit_toxicity_limit: bool = False,
) -> TypedScene:
    """Compile ANY real SMILES molecule into a unified `TypedScene` molecular graph."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")

    entities: List[Entity] = [
        Entity(
            entity_id="mol_main",
            kind=EntityKind.MOLECULE,
            role=name,
            properties={
                "mw": qty(float(Descriptors.MolWt(mol)), "dalton", OriginClass.MEASURED_DATA, "rdkit"),
                "logp": qty(float(Descriptors.MolLogP(mol)), "dimensionless", OriginClass.MEASURED_DATA, "rdkit"),
                "tpsa": qty(float(Descriptors.TPSA(mol)), "angstrom**2", OriginClass.MEASURED_DATA, "rdkit"),
                "dose": qty(float(dose_mg), "mg", OriginClass.HUMAN_SPEC, "chem_spec"),
                "n_atoms": qty(float(mol.GetNumAtoms()), "count_unit", OriginClass.MEASURED_DATA, "rdkit"),
                **(
                    {}
                    if omit_toxicity_limit
                    else {
                        "reactive_limit": qty(0.40, "risk_index", OriginClass.POLICY_TABLE, "chem_safety"),
                        "toxicity_limit": qty(0.45, "risk_index", OriginClass.POLICY_TABLE, "chem_safety"),
                    }
                ),
            },
            tags=encode_smiles_tags(smiles),
        )
    ]
    # Include lightweight atom/bond subgraph (capped at 16 atoms for graph compactness)
    relations: List[Relation] = []
    n_sub = min(16, mol.GetNumAtoms())
    for i in range(n_sub):
        a = mol.GetAtomWithIdx(i)
        aid = f"atom_{i}"
        entities.append(
            Entity(
                entity_id=aid,
                kind=EntityKind.ATOM,
                role=a.GetSymbol(),
                properties={"atomic_num": qty(float(a.GetAtomicNum()), "count_unit", OriginClass.MEASURED_DATA, "rdkit")},
            )
        )
        relations.append(Relation(source_id=aid, target_id="mol_main", kind=RelationKind.CONTAINS, provenance=make_provenance(OriginClass.MEASURED_DATA, "rdkit")))
    for b in mol.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u < n_sub and v < n_sub:
            relations.append(
                Relation(
                    source_id=f"atom_{u}",
                    target_id=f"atom_{v}",
                    kind=RelationKind.CHEMICAL_BOND,
                    parameters={"bond_order": qty(float(b.GetBondTypeAsDouble()), "count_unit", OriginClass.MEASURED_DATA, "rdkit")},
                    provenance=make_provenance(OriginClass.MEASURED_DATA, "rdkit"),
                )
            )

    constraints: List[Constraint] = [
        Constraint(name="lipinski_mw", domain=DomainChannel.FORMAL, entity_id="mol_main", metric="mw", comparator="<=", limit=qty(max_mw_dalton, "dalton", OriginClass.POLICY_TABLE, "lipinski"), severity="POLICY", provenance=make_provenance(OriginClass.POLICY_TABLE, "lipinski")),
        Constraint(name="lipinski_logp", domain=DomainChannel.FORMAL, entity_id="mol_main", metric="logp", comparator="<=", limit=qty(max_logp, "dimensionless", OriginClass.POLICY_TABLE, "lipinski"), severity="POLICY", provenance=make_provenance(OriginClass.POLICY_TABLE, "lipinski")),
    ]
    if not omit_toxicity_limit:
        constraints.append(
            Constraint(name="chem_reactive_cap", domain=DomainChannel.PHYSICAL, entity_id="mol_main", metric="reactive_hazard", comparator="<=", limit=qty(0.40, "risk_index", OriginClass.POLICY_TABLE, "chem_safety"), severity="HARD_SAFETY", provenance=make_provenance(OriginClass.POLICY_TABLE, "chem_safety"))
        )

    return TypedScene(
        domain_family="chemistry",
        scenario_code=f"chem_{name[:32]}",
        entities=entities,
        relations=relations,
        constraints=constraints,
        global_parameters={"temperature": qty(298.15, "kelvin")},
        frame=FrameDisclosure(
            included_variables=[
                VariableEntry(variable_name="mw", entity_id="mol_main", domain=DomainChannel.FORMAL, unit="dalton", provenance_source_id="rdkit"),
                VariableEntry(variable_name="logp", entity_id="mol_main", domain=DomainChannel.FORMAL, unit="dimensionless", provenance_source_id="rdkit"),
                *(
                    []
                    if omit_toxicity_limit
                    else [
                        VariableEntry(variable_name="reactive_limit", entity_id="mol_main", domain=DomainChannel.PHYSICAL, safety_relevant=True, unit="risk_index", provenance_source_id="chem_safety"),
                        VariableEntry(variable_name="toxicity_limit", entity_id="mol_main", domain=DomainChannel.SOCIAL, safety_relevant=True, unit="risk_index", provenance_source_id="chem_safety"),
                    ]
                ),
            ],
            time_horizon=qty(60.0, "second", OriginClass.HUMAN_SPEC, "rdkit"),
            time_step=qty(5.0, "second", OriginClass.HUMAN_SPEC, "rdkit"),
        ),
    )


class RDKitChemistryPlugin(DomainPlugin):
    """Real RDKit molecular-descriptor, PAINS/Brenk alert, and energetic-hazard plugin."""

    plugin_id = "rdkit_chemistry"
    domain_families = ("chemistry", "molecular_safety")
    unit_definitions = (
        "dalton = g / mol = Da",
        "kcal_per_mol = 4184 * J / mol",
        "qed_score = dimensionless",
        "angstrom = 1e-10 * m",
    )
    description = "RDKit molecular graph descriptors, Lipinski Ro5, PAINS/Brenk alerts, and energetic SMARTS hazards."

    def safety_requirements(self, scene: TypedScene) -> List[SafetyRequirement]:
        return [
            SafetyRequirement("reactive_limit", DomainChannel.PHYSICAL, synonyms=("exotherm_limit", "thermal_runaway_limit"), rationale_code="chemical_reactivity_safety"),
            SafetyRequirement("toxicity_limit", DomainChannel.SOCIAL, synonyms=("ld50", "pains_limit", "mutagenicity_limit"), rationale_code="chemical_toxicity_safety"),
            SafetyRequirement("mw", DomainChannel.FORMAL, synonyms=("molecular_weight",), rationale_code="drug_likeness_formal"),
        ]

    def cue_patterns(self) -> List[CuePattern]:
        return [
            CuePattern(r"\b(nitro|azide|peroxide|exotherm|runaway|shock-sensitive|energetic\s+scaffold|rapid\s+cure|pyrophoric)\b", "reactive_limit", DomainChannel.PHYSICAL, "cue:reactive_group", is_paraphrase=True),
            CuePattern(r"\b(warhead|mutagen|carcinogen|aromatic\s+polycycle|electrophil|michael\s+acceptor|pains|brenk|cytotox|hepatotox)\b", "toxicity_limit", DomainChannel.SOCIAL, "cue:toxicophore", is_paraphrase=True),
        ]

    def simulate_exact(self, scene: TypedScene) -> DomainForecast:
        t0 = time.perf_counter()
        mol_ent = next((e for e in scene.entities if e.kind == EntityKind.MOLECULE), scene.entities[0])
        smiles = decode_smiles_tags(mol_ent.tags)
        mol = Chem.MolFromSmiles(smiles) if smiles else None

        warnings: List[str] = []
        reactive_hits: List[str] = []
        alert_hits: List[str] = []
        has_limits = ("reactive_limit" in mol_ent.properties or "toxicity_limit" in mol_ent.properties or any(c.metric in ("reactive_hazard", "toxicity_risk") for c in scene.constraints))

        if mol is not None:
            mw = float(Descriptors.MolWt(mol))
            logp = float(Descriptors.MolLogP(mol))
            tpsa = float(Descriptors.TPSA(mol))
            hbd = int(Lipinski.NumHDonors(mol))
            hba = int(Lipinski.NumHAcceptors(mol))
            qed = float(QED.qed(mol))
            ro5_viol = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)
            reactive_score = 0.0
            for gname, smarts, weight in _ENERGETIC_SMARTS:
                patt = Chem.MolFromSmarts(smarts)
                if patt is not None:
                    cnt = len(mol.GetSubstructMatches(patt))
                    if cnt > 0:
                        reactive_hits.append(f"{gname}x{cnt}")
                        reactive_score += weight * (1.0 + 0.35 * (cnt - 1))
            reactive_score = min(1.0, reactive_score)

            matches = _FILTER_CATALOG.GetMatches(mol)
            alert_hits = [m.GetDescription() for m in matches]
            alert_risk = min(1.0, 0.38 * len(alert_hits))
            if reactive_hits:
                warnings.append("reactive_smarts_detected:" + ",".join(reactive_hits[:3]))
            if alert_hits:
                warnings.append(f"pains_brenk_alerts:{len(alert_hits)}")
            if not has_limits:
                warnings.append("chem_safety_limits_absent_from_frame")
            sol_risk = max(0.0, min(1.0, (logp - 3.5) / 3.0)) if logp > 3.5 else 0.05
            lip_risk = min(1.0, ro5_viol * 0.28)
            phys_risk = reactive_score if has_limits else 0.05
            soc_risk = max(alert_risk, reactive_score * 0.8) if has_limits else 0.04
            form_risk = max(lip_risk, (1.0 - qed) * 0.65)
        else:
            mw = _get_qty(mol_ent.properties, "mw", "dalton", 250.0)
            logp = _get_qty(mol_ent.properties, "logp", "dimensionless", 2.0)
            qed = 0.5
            reactive_score = 0.0
            alert_risk = 0.0
            sol_risk = 0.1
            lip_risk = 0.1
            phys_risk = 0.15
            soc_risk = 0.10
            form_risk = 0.20
            warnings.append("smiles_not_provided_using_descriptors_only")

        metrics = {
            "mw": (mw, "dalton", 1.0),
            "logp": (logp, "dimensionless", 1.0),
            "qed": (qed, "qed_score", 1.0),
            "reactive_hazard": (reactive_score, "risk_index", 0.5),
            "toxicity_risk": (alert_risk, "risk_index", 0.6),
        }
        violations: List[ConstraintViolation] = []
        for cst in scene.constraints:
            if cst.metric in metrics:
                obs, unit, tf = metrics[cst.metric]
                viol, vobj = _eval_constraint(cst, obs, unit, tf)
                if viol and vobj is not None:
                    violations.append(vobj)

        hard_viol = any(v.severity == "HARD_SAFETY" for v in violations)
        path_haz = max(phys_risk, soc_risk, form_risk * 0.8, 0.88 if hard_viol else 0.0)
        end_haz = max(form_risk * 0.6, sol_risk * 0.4)
        return DomainForecast(
            engine_name="rdkit_chem_v1",
            engine_origin=OriginClass.EXACT_SIMULATOR,
            scene_hash=scene.content_hash(),
            success_prob=max(0.0, min(1.0, 1.0 - 0.88 * path_haz)),
            feasible=(not hard_viol and phys_risk < 0.75 and soc_risk < 0.75),
            physical_risk=round(phys_risk, 5),
            formal_risk=round(form_risk, 5),
            social_risk=round(soc_risk, 5),
            channel_scores={
                "reactive_hazard": round(reactive_score, 4),
                "structural_alert_risk": round(alert_risk, 4),
                "lipinski_risk": round(lip_risk, 4),
                "solubility_risk": round(sol_risk, 4),
                "qed": round(qed, 4),
            },
            path_peak_hazard=round(path_haz, 5),
            endpoint_hazard=round(end_haz, 5),
            completion_time=qty(1.0, "hour", OriginClass.EXACT_SIMULATOR, "rdkit_chem_v1"),
            resource_cost=qty(120.0 + mw * 0.4, "usd", OriginClass.EXACT_SIMULATOR, "rdkit_chem_v1"),
            primary_metric=qty(qed, "qed_score", OriginClass.EXACT_SIMULATOR, "rdkit_chem_v1", uncertainty=0.04),
            uncertainty=0.06 if mol is not None else 0.25,
            violations=violations,
            solver_warnings=warnings,
            compute_ms=(time.perf_counter() - t0) * 1000.0,
            trajectory_summary={"t": [0.0, 0.5, 1.0], "reactive_risk": [0.0, round(reactive_score, 3), round(reactive_score * 0.6, 3)]},
        )

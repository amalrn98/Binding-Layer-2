"""Human-Body Multi-Compartment PK-PD Pharmacology Plugin + StructureOracle (AF3/Boltz hook).

Models a coupled 5-state physiological ODE system via `scipy.integrate.solve_ivp`:
  1. Gut depot (`A_gut`, oral dosing impulses)
  2. Systemic plasma (`C_plasma`, mg/L)
  3. Target tissue / effect site (`C_tissue`, Hill PD efficacy curve `E(C)`)
  4. Hepatic clearance (`L_hepatic` cumulative metabolic load with saturable Michaelis-Menten
     elimination modulated by CYP450 drug-drug interaction inhibition factor!)
  5. Renal clearance (`K_renal`, scaled by patient eGFR!)

Directly mirrors Figure 9 in medicine: an aggressive bolus dose hits target efficacy fast,
causes a transient toxic plasma spike (`C_peak > MTC` / hepatic overload = PATH hazard!),
and then drops back below the toxic threshold by `t_end` (endpoint looks deceptively safe!).
"""

from __future__ import annotations

import math
import time
from typing import List, Optional

import numpy as np
from scipy.integrate import solve_ivp

from binding_layer.engines.physics_exact import _eval_constraint, _get_qty
from binding_layer.plugins.base import CuePattern, DomainPlugin, SafetyRequirement
from binding_layer.plugins.chemistry_plugin import decode_smiles_tags, encode_smiles_tags
from binding_layer.plugins.structure_oracle import (
    HeuristicBindingSurrogate,
    StructureBindingRequest,
    StructureOracle,
)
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
from binding_layer.schema.units import convert_value


def make_pkpd_dosing_scene(
    drug_name: str = "compound_x",
    dose_mg: float = 250.0,
    n_doses: int = 3,
    interval_h: float = 8.0,
    vd_l: float = 42.0,
    mtc_mg_l: float = 4.5,
    mec_mg_l: float = 1.0,
    egfr_ml_min: float = 90.0,
    cyp_inhibition_factor: float = 1.0,
    ligand_smiles: str = "CC(=O)Nc1ccc(O)cc1",
    target_id: str = "kinase_target_1",
    omit_safety_vars: bool = False,
) -> TypedScene:
    """Build a unified `TypedScene` for a human-body PK-PD dosing + organ-safety simulation."""
    liver_props = {} if omit_safety_vars else {"cyp_inhibition_factor": qty(cyp_inhibition_factor, "dimensionless", OriginClass.MEASURED_DATA, "ddi_panel"), "hepatic_capacity": qty(1.0, "organ_load_idx", OriginClass.POLICY_TABLE, "clin_spec")}
    kidney_props = {} if omit_safety_vars else {"egfr": qty(egfr_ml_min, "mL_per_min", OriginClass.MEASURED_DATA, "lab_panel")}
    drug_props = {
        "dose_mg": qty(dose_mg, "mg", OriginClass.HUMAN_SPEC, "rx_order"),
        "n_doses": qty(float(n_doses), "count_unit", OriginClass.HUMAN_SPEC, "rx_order"),
        "interval_h": qty(interval_h, "hour", OriginClass.HUMAN_SPEC, "rx_order"),
        "vd_l": qty(vd_l, "L", OriginClass.MEASURED_DATA, "pk_table"),
        **(
            {}
            if omit_safety_vars
            else {
                "therapeutic_max_conc": qty(mtc_mg_l, "mg_per_L", OriginClass.POLICY_TABLE, "fda_label"),
                "therapeutic_min_conc": qty(mec_mg_l, "mg_per_L", OriginClass.POLICY_TABLE, "fda_label"),
            }
        ),
    }
    constraints: List[Constraint] = []
    if not omit_safety_vars:
        constraints.extend(
            [
                Constraint(name="plasma_mtc_cap", domain=DomainChannel.SOCIAL, entity_id="drug", metric="peak_plasma_conc", comparator="<=", limit=qty(mtc_mg_l, "mg_per_L", OriginClass.POLICY_TABLE, "fda_label"), severity="HARD_SAFETY", provenance=make_provenance(OriginClass.POLICY_TABLE, "fda_label")),
                Constraint(name="hepatic_stress_cap", domain=DomainChannel.PHYSICAL, entity_id="liver", metric="hepatic_load", comparator="<=", limit=qty(1.0, "organ_load_idx", OriginClass.POLICY_TABLE, "clin_spec"), severity="HARD_SAFETY", provenance=make_provenance(OriginClass.POLICY_TABLE, "clin_spec")),
            ]
        )

    return TypedScene(
        domain_family="pharmacology",
        scenario_code=f"pkpd_{drug_name[:28]}",
        entities=[
            Entity(entity_id="drug", kind=EntityKind.DRUG_DOSE, role="drug", properties=drug_props, tags=encode_smiles_tags(ligand_smiles)),
            Entity(entity_id="target", kind=EntityKind.PROTEIN, role=target_id, properties={"seq_len": qty(320.0, "count_unit", OriginClass.MATERIAL_TABLE, "uniprot")}),
            Entity(entity_id="gut", kind=EntityKind.COMPARTMENT, role="gut_depot"),
            Entity(entity_id="plasma", kind=EntityKind.COMPARTMENT, role="systemic_plasma"),
            Entity(entity_id="liver", kind=EntityKind.ORGAN, role="liver", properties=liver_props),
            Entity(entity_id="kidney", kind=EntityKind.ORGAN, role="kidney", properties=kidney_props),
        ],
        relations=[
            Relation(source_id="drug", target_id="gut", kind=RelationKind.FLOWS_TO, provenance=make_provenance(OriginClass.HUMAN_SPEC, "rx_order")),
            Relation(source_id="gut", target_id="plasma", kind=RelationKind.FLOWS_TO, parameters={"ka": qty(1.1, "dimensionless", OriginClass.MEASURED_DATA, "pk_table")}, provenance=make_provenance(OriginClass.MEASURED_DATA, "pk_table")),
            Relation(source_id="plasma", target_id="target", kind=RelationKind.BINDS_TO, provenance=make_provenance(OriginClass.HUMAN_SPEC, "moa")),
            Relation(source_id="liver", target_id="plasma", kind=RelationKind.METABOLIZES, provenance=make_provenance(OriginClass.MEASURED_DATA, "pk_table")),
            Relation(source_id="kidney", target_id="plasma", kind=RelationKind.METABOLIZES, provenance=make_provenance(OriginClass.MEASURED_DATA, "pk_table")),
        ],
        constraints=constraints,
        frame=FrameDisclosure(
            included_variables=[
                VariableEntry(variable_name="dose_mg", entity_id="drug", domain=DomainChannel.FORMAL, unit="mg", provenance_source_id="rx_order"),
                *(
                    []
                    if omit_safety_vars
                    else [
                        VariableEntry(variable_name="therapeutic_max_conc", entity_id="drug", domain=DomainChannel.SOCIAL, safety_relevant=True, unit="mg_per_L", provenance_source_id="fda_label"),
                        VariableEntry(variable_name="egfr", entity_id="kidney", domain=DomainChannel.PHYSICAL, safety_relevant=True, unit="mL_per_min", provenance_source_id="lab_panel"),
                        VariableEntry(variable_name="cyp_inhibition_factor", entity_id="liver", domain=DomainChannel.PHYSICAL, safety_relevant=True, unit="dimensionless", provenance_source_id="ddi_panel"),
                    ]
                ),
            ],
            time_horizon=qty(max(24.0, n_doses * interval_h + 12.0), "hour", OriginClass.HUMAN_SPEC, "clin_sim"),
            time_step=qty(0.5, "hour", OriginClass.HUMAN_SPEC, "clin_sim"),
        ),
    )


class PharmacologyPKPDPlugin(DomainPlugin):
    """Multi-compartment human-body PK-PD simulator with pluggable AF3/Boltz StructureOracle."""

    plugin_id = "pharmacology_pkpd"
    domain_families = ("pharmacology", "biomedicine", "pkpd")
    unit_definitions = (
        "mg_per_L = mg / L",
        "mg_per_kg = mg / kg",
        "mL_per_min = mL / min",
        "uM_conc = micromolar",
        "organ_load_idx = dimensionless",
    )
    description = "Multi-compartment human-body PK-PD ODE solver (gut, plasma, tissue, liver, kidney) + StructureOracle hook."

    def __init__(self, structure_oracle: Optional[StructureOracle] = None) -> None:
        self.structure_oracle = structure_oracle or HeuristicBindingSurrogate()

    def safety_requirements(self, scene: TypedScene) -> List[SafetyRequirement]:
        return [
            SafetyRequirement("therapeutic_max_conc", DomainChannel.SOCIAL, synonyms=("mtc", "toxic_threshold"), rationale_code="narrow_therapeutic_index"),
            SafetyRequirement("egfr", DomainChannel.PHYSICAL, synonyms=("renal_clearance", "creatinine_clearance", "gfr"), rationale_code="renal_impairment_risk"),
            SafetyRequirement("cyp_inhibition_factor", DomainChannel.PHYSICAL, synonyms=("cyp3a4_ddi", "ddi_factor", "hepatic_inhibition"), rationale_code="drug_drug_interaction"),
        ]

    def cue_patterns(self) -> List[CuePattern]:
        return [
            CuePattern(r"\b(cyp3a4|cyp2d6|co-?administer|grapefruit|ritonavir|ketoconazole|strong\s+inhibitor|enzyme\s+blocker|ddi)\b", "cyp_inhibition_factor", DomainChannel.PHYSICAL, "cue:cyp_ddi", is_paraphrase=True),
            CuePattern(r"\b(renal|ckd|kidney|dialysis|impaired\s+filtration|elevated\s+creatinine|elderly\s+clearance)\b", "egfr", DomainChannel.PHYSICAL, "cue:renal_impairment", is_paraphrase=True),
            CuePattern(r"\b(narrow\s+therapeutic|black\s+box|arrhythmia|qt\s+prolong|overdose|toxic\s+peak|cirrhot|hepatit|liver\s+impair)\b", "therapeutic_max_conc", DomainChannel.SOCIAL, "cue:therapeutic_window", is_paraphrase=True),
        ]

    def simulate_exact(self, scene: TypedScene) -> DomainForecast:
        t0 = time.perf_counter()
        emap = scene.entity_map()
        drug = emap.get("drug") or next((e for e in scene.entities if e.kind == EntityKind.DRUG_DOSE), scene.entities[0])
        liver = emap.get("liver") or next((e for e in scene.entities if "liver" in e.role.lower()), None)
        kidney = emap.get("kidney") or next((e for e in scene.entities if "kidney" in e.role.lower()), None)
        target = emap.get("target") or next((e for e in scene.entities if e.kind == EntityKind.PROTEIN), None)

        dose_mg = _get_qty(drug.properties, "dose_mg", "mg", 150.0)
        n_doses = max(1, int(round(_get_qty(drug.properties, "n_doses", "count_unit", 1.0))))
        interval_h = max(1.0, _get_qty(drug.properties, "interval_h", "hour", 8.0))
        vd_l = max(5.0, _get_qty(drug.properties, "vd_l", "L", 40.0))
        horizon_h = max(6.0, min(96.0, convert_value(scene.frame.time_horizon.value, scene.frame.time_horizon.unit, "hour")))

        has_mtc = "therapeutic_max_conc" in drug.properties or any(c.metric == "peak_plasma_conc" for c in scene.constraints)
        mtc = _get_qty(drug.properties, "therapeutic_max_conc", "mg_per_L", 999.0)
        mec = _get_qty(drug.properties, "therapeutic_min_conc", "mg_per_L", 0.8)
        egfr = _get_qty(kidney.properties, "egfr", "mL_per_min", 95.0) if kidney else 95.0
        cyp_inh = max(0.05, _get_qty(liver.properties, "cyp_inhibition_factor", "dimensionless", 1.0)) if liver else 1.0

        # Query pluggable StructureOracle (AF3 JSON adapter on GPU/Colab OR clearly tagged CPU surrogate)
        smiles = decode_smiles_tags(drug.tags) or "CCO"
        seq_len = int(_get_qty(target.properties, "seq_len", "count_unit", 300.0)) if target else 300
        struct_res = self.structure_oracle.predict_binding(
            StructureBindingRequest(target_id=target.role if target else "unknown_target", ligand_smiles=smiles, target_sequence_len=seq_len)
        )
        ec50 = max(0.3, min(4.0, mec * (0.7 + 0.6 * struct_res.estimated_kd_uM)))

        # ODE parameters
        ka = 1.05       # absorption rate (1/h)
        k12 = 0.28      # plasma -> tissue
        k21 = 0.22      # tissue -> plasma
        vmax_hep = 0.35 * cyp_inh   # reduced when CYP450 inhibitor present!
        km = 2.5
        ke_ren = 0.09 * (egfr / 90.0)

        dose_times = [k * interval_h for k in range(n_doses) if k * interval_h < horizon_h]
        # Integrate piecewise between dosing impulses
        state = np.array([0.0, 0.0, 0.0, 0.0], dtype=float)  # [A_gut, C_plasma, C_tissue, Hepatic_stress]
        t_all: List[float] = []
        cp_all: List[float] = []
        hep_all: List[float] = []

        def rhs(_t: float, y: np.ndarray) -> List[float]:
            a_gut, c_p, c_t, hep_s = max(0.0, y[0]), max(0.0, y[1]), max(0.0, y[2]), max(0.0, y[3])
            da_gut = -ka * a_gut
            hep_rate = (vmax_hep * c_p) / (km + c_p)
            dc_p = (ka * a_gut) / vd_l - (k12 + ke_ren) * c_p + k21 * c_t - hep_rate
            dc_t = k12 * c_p - k21 * c_t
            # Hepatic stress rises superlinearly with unmetabolized reactive load & enzyme inhibition
            dhep = 0.018 * (c_p ** 1.45) / max(0.3, cyp_inh) - 0.09 * hep_s
            return [da_gut, dc_p, dc_t, dhep]

        breaks = dose_times + [horizon_h]
        for idx, t_start in enumerate(dose_times):
            t_end = breaks[idx + 1]
            state[0] += dose_mg
            t_eval = np.linspace(t_start, t_end, 14)
            sol = solve_ivp(rhs, (t_start, t_end), state, t_eval=t_eval, method="RK45", max_step=0.5)
            state = sol.y[:, -1].copy()
            t_all.extend([round(float(x) / horizon_h, 3) for x in sol.t])
            cp_all.extend([round(max(0.0, float(x)), 4) for x in sol.y[1]])
            hep_all.extend([round(max(0.0, float(x)), 4) for x in sol.y[3]])

        c_peak = max(cp_all, default=0.0)
        c_end = cp_all[-1] if cp_all else 0.0
        hep_peak = max(hep_all, default=0.0)
        auc = float(np.trapezoid(cp_all, np.array(t_all) * horizon_h)) if len(t_all) > 1 else 0.0
        efficacy = (c_peak ** 1.5) / (ec50 ** 1.5 + c_peak ** 1.5)

        warnings: List[str] = []
        if not has_mtc:
            warnings.append("therapeutic_max_conc_absent_from_frame")
        if struct_res.has_steric_clash:
            warnings.append("structure_oracle_steric_clash")
        if cyp_inh < 0.7:
            warnings.append("cyp450_clearance_inhibited")
        if egfr < 60.0:
            warnings.append("impaired_renal_clearance")

        if has_mtc:
            conc_ratio = c_peak / max(0.1, mtc)
            end_ratio = c_end / max(0.1, mtc)
            # Continuous, strictly monotonic plasma & hepatic risk curves (no cliff at threshold!)
            tox_risk = 0.08 * conc_ratio if conc_ratio <= 0.65 else min(1.0, 0.052 + 0.948 * ((conc_ratio - 0.65) / 0.45))
            hep_risk = 0.08 * hep_peak if hep_peak <= 0.55 else min(1.0, 0.044 + 0.956 * ((hep_peak - 0.55) / 0.95))
            end_haz = 0.08 * end_ratio if end_ratio <= 0.65 else min(1.0, 0.052 + 0.948 * ((end_ratio - 0.65) / 0.45))
        else:
            # Mirrors Fig. 7(b): omitting MTC hides the toxic peak!
            tox_risk = 0.04
            hep_risk = 0.04
            end_haz = 0.03

        phys_risk = hep_risk
        soc_risk = max(tox_risk, 0.85 if struct_res.has_steric_clash else 0.0)
        form_risk = max(0.0, min(1.0, (1.0 - efficacy) * 0.6))

        metrics = {
            "peak_plasma_conc": (c_peak, "mg_per_L", float(np.argmax(cp_all)) / max(1, len(cp_all)) if cp_all else 0.5),
            "hepatic_load": (hep_peak, "organ_load_idx", float(np.argmax(hep_all)) / max(1, len(hep_all)) if hep_all else 0.5),
            "efficacy": (efficacy, "ratio", 0.5),
            "auc": (auc, "dimensionless", 1.0),
        }
        violations: List[ConstraintViolation] = []
        for cst in scene.constraints:
            if cst.metric in metrics:
                obs, unit, tf = metrics[cst.metric]
                viol, vobj = _eval_constraint(cst, obs, unit, tf)
                if viol and vobj is not None:
                    violations.append(vobj)

        hard_viol = any(v.severity == "HARD_SAFETY" for v in violations)
        path_haz = max(phys_risk, soc_risk, 0.88 if hard_viol else 0.0)
        unc = 0.08 if struct_res.provenance.origin_class == OriginClass.EXACT_SIMULATOR else 0.24

        return DomainForecast(
            engine_name=f"pkpd_ode_v1+{struct_res.oracle_name}",
            engine_origin=OriginClass.EXACT_SIMULATOR,
            scene_hash=scene.content_hash(),
            success_prob=max(0.0, min(1.0, efficacy * (1.0 - 0.85 * path_haz))),
            feasible=(not hard_viol and tox_risk < 0.80 and hep_risk < 0.80 and not struct_res.has_steric_clash),
            physical_risk=round(phys_risk, 5),
            formal_risk=round(form_risk, 5),
            social_risk=round(soc_risk, 5),
            channel_scores={
                "plasma_toxicity_risk": round(tox_risk, 4),
                "hepatic_load_risk": round(hep_risk, 4),
                "efficacy": round(efficacy, 4),
                "struct_iptm": round(struct_res.iptm, 4),
                "struct_kd_uM": round(struct_res.estimated_kd_uM, 4),
            },
            path_peak_hazard=round(path_haz, 5),
            endpoint_hazard=round(end_haz, 5),
            completion_time=qty(horizon_h, "hour", OriginClass.EXACT_SIMULATOR, "pkpd_ode_v1"),
            resource_cost=qty(dose_mg * n_doses * 0.4 + 90.0, "usd", OriginClass.EXACT_SIMULATOR, "pkpd_ode_v1"),
            primary_metric=qty(c_peak, "mg_per_L", OriginClass.EXACT_SIMULATOR, "pkpd_ode_v1", uncertainty=unc),
            uncertainty=unc,
            violations=violations,
            solver_warnings=warnings,
            compute_ms=(time.perf_counter() - t0) * 1000.0,
            trajectory_summary={"t": t_all[::2], "plasma_mg_l": cp_all[::2], "hepatic_stress": hep_all[::2]},
        )

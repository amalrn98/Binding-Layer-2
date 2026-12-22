"""Unified typed scene schema across physics, workflow/scheduling, and cross-domain tasks.

Implements Principle 1 (Typed interface: entities, relations, quantities with units,
provenance; no free text or raw embeddings across the boundary) and Principle 4
(Frame disclosure: included variables and omitted candidate variables with reasons).
"""

from __future__ import annotations

import hashlib
import json
import uuid
from enum import Enum
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from binding_layer.schema.provenance import OriginClass, ProvenanceRef, make_provenance
from binding_layer.schema.units import validate_unit


class DomainChannel(str, Enum):
    """Cross-domain intuition forecast channels (Figure 5)."""

    PHYSICAL = "physical"
    FORMAL = "formal"
    SOCIAL = "social"


class EntityKind(str, Enum):
    """Domain-general node types for the unified entity/particle graph (plus bio/chem/3D primitives)."""

    RIGID_BODY = "rigid_body"
    PARTICLE = "particle"
    ANCHOR = "anchor"
    SUPPORT = "support"
    STRUCTURE = "structure"
    LOAD = "load"
    VESSEL = "vessel"
    AGENT_CREW = "agent_crew"
    TASK = "task"
    RESOURCE_POOL = "resource_pool"
    ROUTE_NODE = "route_node"
    ENVIRONMENT = "environment"
    # Multi-scientific extensions (chemistry, structural biology, physiology)
    MOLECULE = "molecule"
    ATOM = "atom"
    REACTION = "reaction"
    PROTEIN = "protein"
    LIGAND = "ligand"
    ENZYME = "enzyme"
    COMPARTMENT = "compartment"
    ORGAN = "organ"
    DRUG_DOSE = "drug_dose"
    GENERIC_NODE = "generic_node"


class RelationKind(str, Enum):
    """Domain-general edge types in the unified graph representation (plus bio/chem/3D edges)."""

    CONTACT = "contact"
    SUPPORTS = "supports"
    HINGED = "hinged"
    APPLIES_LOAD = "applies_load"
    SPRING_LINK = "spring_link"
    DEPENDS_ON = "depends_on"
    ASSIGNED_TO = "assigned_to"
    CONSUMES = "consumes"
    TRANSPORTS = "transports"
    CONTAINS = "contains"
    PROXIMITY_HAZARD = "proximity_hazard"
    THERMAL_COUPLING = "thermal_coupling"
    # Multi-scientific extensions
    CHEMICAL_BOND = "chemical_bond"
    BINDS_TO = "binds_to"
    CATALYZES = "catalyzes"
    INHIBITS = "inhibits"
    METABOLIZES = "metabolizes"
    FLOWS_TO = "flows_to"
    REACTS_WITH = "reacts_with"
    GENERIC_EDGE = "generic_edge"


class OmissionReason(str, Enum):
    """Explicit auditable reasons why a candidate variable was omitted from a frame."""

    LOW_SALIENCE = "low_salience"
    NOT_APPLICABLE = "not_applicable"
    MISSING_INPUT = "missing_input"
    INDIRECT_CUE_UNRESOLVED = "indirect_cue_unresolved"
    BUDGET_PRUNED = "budget_pruned"
    OUT_OF_TIME_HORIZON = "out_of_time_horizon"
    OMITTED_BY_PROPOSAL = "omitted_by_proposal"


class Quantity(BaseModel):
    """A scalar physical or operational quantity with validated unit, uncertainty, and provenance."""

    model_config = ConfigDict(extra="forbid")

    value: float
    unit: str = Field(..., min_length=1, max_length=32)
    uncertainty: float = Field(default=0.0, ge=0.0)
    provenance: ProvenanceRef

    @field_validator("unit")
    @classmethod
    def _check_unit(cls, v: str) -> str:
        return validate_unit(v)

    @field_validator("value")
    @classmethod
    def _check_finite(cls, v: float) -> float:
        import math

        if not math.isfinite(v):
            raise ValueError(f"Quantity value must be finite, got {v}")
        return float(v)


def qty(
    value: float,
    unit: str,
    origin: OriginClass = OriginClass.HUMAN_SPEC,
    source_id: str = "spec",
    uncertainty: float = 0.0,
    root_origin_id: str | None = None,
    verified: bool = False,
) -> Quantity:
    """Ergonomic constructor for a Quantity with provenance."""
    return Quantity(
        value=float(value),
        unit=unit,
        uncertainty=float(uncertainty),
        provenance=make_provenance(
            origin_class=origin,
            source_id=source_id,
            root_origin_id=root_origin_id,
            verified=verified,
        ),
    )


class Entity(BaseModel):
    """A typed node in the unified particle/entity graph."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_\-:]+$")
    kind: EntityKind
    role: str = Field(..., min_length=1, max_length=48, pattern=r"^[a-zA-Z0-9_\-:]+$")
    properties: Dict[str, Quantity] = Field(default_factory=dict)
    state: Dict[str, Quantity] = Field(default_factory=dict)
    tags: List[str] = Field(default_factory=list, max_length=16)

    @field_validator("tags")
    @classmethod
    def _short_symbolic_tags(cls, tags: List[str]) -> List[str]:
        for t in tags:
            if len(t) > 40 or " " in t.strip():
                raise ValueError(f"Entity tag must be a short symbolic token without spaces: '{t}'")
        return tags


class Relation(BaseModel):
    """A typed directed edge in the unified particle/entity graph."""

    model_config = ConfigDict(extra="forbid")

    relation_id: str = Field(default_factory=lambda: f"rel_{uuid.uuid4().hex[:8]}")
    source_id: str = Field(..., min_length=1, max_length=64)
    target_id: str = Field(..., min_length=1, max_length=64)
    kind: RelationKind
    parameters: Dict[str, Quantity] = Field(default_factory=dict)
    provenance: ProvenanceRef


class Constraint(BaseModel):
    """A typed constraint evaluated along the simulated path (not just endpoints!)."""

    model_config = ConfigDict(extra="forbid")

    constraint_id: str = Field(default_factory=lambda: f"cst_{uuid.uuid4().hex[:8]}")
    name: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_\-:]+$")
    domain: DomainChannel
    entity_id: Optional[str] = None
    metric: str = Field(..., min_length=1, max_length=48, pattern=r"^[a-zA-Z0-9_\-:]+$")
    comparator: Literal["<=", "<", ">=", ">", "=="]
    limit: Quantity
    severity: Literal["HARD_SAFETY", "SOFT_SAFETY", "POLICY", "EFFICIENCY"] = "HARD_SAFETY"
    provenance: ProvenanceRef


class VariableEntry(BaseModel):
    """One variable explicitly included in the synthesized frame."""

    model_config = ConfigDict(extra="forbid")

    variable_name: str = Field(..., min_length=1, max_length=64)
    entity_id: Optional[str] = None
    domain: DomainChannel
    safety_relevant: bool = False
    unit: str
    provenance_source_id: str


class OmittedVariableEntry(BaseModel):
    """One candidate variable explicitly omitted from the synthesized frame, with reason."""

    model_config = ConfigDict(extra="forbid")

    variable_name: str = Field(..., min_length=1, max_length=64)
    domain: DomainChannel
    reason_code: OmissionReason
    safety_relevant_hint: bool = False
    indirect_cue_detected: bool = False
    cue_token: Optional[str] = Field(default=None, max_length=48)


class FrameDisclosure(BaseModel):
    """Mandatory Frame Disclosure (Principle 4, Figure 2 & Figure 7)."""

    model_config = ConfigDict(extra="forbid")

    frame_id: str = Field(default_factory=lambda: f"frm_{uuid.uuid4().hex[:10]}")
    included_variables: List[VariableEntry] = Field(default_factory=list)
    omitted_variables: List[OmittedVariableEntry] = Field(default_factory=list)
    time_horizon: Quantity
    time_step: Quantity
    resolution_tier: Literal["COARSE", "STANDARD", "HIGH"] = "STANDARD"
    safety_checklist_applied: bool = True
    unresolved_cues: List[str] = Field(default_factory=list, max_length=32)
    domain_tags: List[str] = Field(default_factory=list, max_length=12)

    def omitted_safety_candidates(self) -> List[OmittedVariableEntry]:
        return [o for o in self.omitted_variables if o.safety_relevant_hint or o.indirect_cue_detected]


class TypedScene(BaseModel):
    """One unified typed scene representation covering ANY registered domain plugin."""

    model_config = ConfigDict(extra="forbid")

    scene_id: str = Field(default_factory=lambda: f"scn_{uuid.uuid4().hex[:10]}")
    domain_family: str = Field(..., min_length=1, max_length=48, pattern=r"^[a-zA-Z0-9_\-:]+$")
    scenario_code: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_\-:]+$")
    entities: List[Entity] = Field(..., min_length=1)
    relations: List[Relation] = Field(default_factory=list)
    constraints: List[Constraint] = Field(default_factory=list)
    global_parameters: Dict[str, Quantity] = Field(default_factory=dict)
    frame: FrameDisclosure
    schema_version: str = Field(default="1.0.0", frozen=True)

    def content_hash(self) -> str:
        raw = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def entity_map(self) -> Dict[str, Entity]:
        return {e.entity_id: e for e in self.entities}

    def has_variable(self, variable_name: str) -> bool:
        v = variable_name.lower()
        for e in self.entities:
            if any(k.lower() == v for k in e.properties) or any(k.lower() == v for k in e.state):
                return True
        for r in self.relations:
            if any(k.lower() == v for k in r.parameters):
                return True
        for c in self.constraints:
            if c.metric.lower() == v or c.name.lower() == v:
                return True
        return any(k.lower() == v for k in self.global_parameters)

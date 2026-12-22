"""Pre-run boundary validator enforcing Principle 1 (no free text, no raw embeddings, valid units/provenance)."""

from __future__ import annotations

import re
from typing import Any, List

from pydantic import BaseModel

from binding_layer.schema.contracts import ReasonerProposal
from binding_layer.schema.scene import TypedScene
from binding_layer.schema.units import are_compatible, validate_unit

_FORBIDDEN_KEY_SUBSTRINGS = (
    "embedding",
    "hidden_state",
    "latent_vector",
    "free_text",
    "prompt",
    "chain_of_thought",
    "cot_text",
    "raw_text",
    "narrative",
)
_SYMBOLIC_TOKEN_RE = re.compile(r"^[a-zA-Z0-9_\-:/.]+$")


class BoundaryValidationError(ValueError):
    """Raised when a message violates the typed Binding Layer interface contract."""

    def __init__(self, errors: List[str]) -> None:
        self.errors = errors
        super().__init__("Typed boundary validation failed:\n- " + "\n- ".join(errors))


class BoundaryValidator:
    """Validates every message before it enters the Synthesizer or simulation engines."""

    def __init__(self, max_string_len: int = 128, require_frame_disclosure: bool = True) -> None:
        self.max_string_len = max_string_len
        self.require_frame_disclosure = require_frame_disclosure

    def _scan_dict_for_forbidden_payloads(self, obj: Any, path: str, errors: List[str]) -> None:
        if isinstance(obj, BaseModel):
            for name, val in obj.__dict__.items():
                self._scan_key_value(name, val, f"{path}.{name}", errors)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                self._scan_key_value(str(k), v, f"{path}[{k}]", errors)
        elif isinstance(obj, (list, tuple)):
            # Detect raw high-dimensional float embedding vectors smuggling latent state
            if len(obj) >= 32 and all(isinstance(x, (int, float)) for x in obj):
                errors.append(f"{path}: raw numeric vector of length {len(obj)} blocked across typed boundary")
                return
            for i, item in enumerate(obj):
                self._scan_dict_for_forbidden_payloads(item, f"{path}[{i}]", errors)

    def _scan_key_value(self, key: str, val: Any, path: str, errors: List[str]) -> None:
        kl = key.lower()
        if any(sub in kl for sub in _FORBIDDEN_KEY_SUBSTRINGS):
            errors.append(f"{path}: forbidden untyped/latent field '{key}' at Binding Layer boundary")
            return
        if isinstance(val, str) and len(val) > self.max_string_len:
            errors.append(f"{path}: string length {len(val)} exceeds symbolic limit {self.max_string_len}")
        else:
            self._scan_dict_for_forbidden_payloads(val, path, errors)

    def validate_raw_envelope(self, payload: dict[str, Any]) -> None:
        """Reject raw dictionaries containing embeddings, free-text prompts, or hidden states."""
        errors: List[str] = []
        self._scan_dict_for_forbidden_payloads(payload, "payload", errors)
        if errors:
            raise BoundaryValidationError(errors)

    def validate_scene(self, scene: TypedScene) -> None:
        """Validate graph integrity, units, provenance, and frame disclosure before simulation."""
        errors: List[str] = []
        entities = {e.entity_id: e for e in scene.entities}
        if len(entities) != len(scene.entities):
            errors.append("Duplicate entity_id detected in scene.")

        # Validate relations reference existing entities and valid units
        for rel in scene.relations:
            if rel.source_id not in entities:
                errors.append(f"Relation '{rel.relation_id}' references unknown source_id '{rel.source_id}'.")
            if rel.target_id not in entities:
                errors.append(f"Relation '{rel.relation_id}' references unknown target_id '{rel.target_id}'.")
            for pname, q in rel.parameters.items():
                try:
                    validate_unit(q.unit)
                except ValueError as exc:
                    errors.append(f"Relation '{rel.relation_id}.{pname}': {exc}")

        # Validate entity properties and state units + symbolic tags
        for ent in scene.entities:
            for mapping_name, mapping in (("properties", ent.properties), ("state", ent.state)):
                for qname, q in mapping.items():
                    try:
                        validate_unit(q.unit)
                    except ValueError as exc:
                        errors.append(f"Entity '{ent.entity_id}.{mapping_name}.{qname}': {exc}")
                    if not q.provenance.source_id or not q.provenance.root_origin_id:
                        errors.append(f"Entity '{ent.entity_id}.{mapping_name}.{qname}' missing provenance.")

        # Validate constraints reference valid entities (if specified) and dimensionally valid limits
        for cst in scene.constraints:
            if cst.entity_id is not None and cst.entity_id not in entities:
                errors.append(f"Constraint '{cst.name}' references unknown entity_id '{cst.entity_id}'.")
            try:
                validate_unit(cst.limit.unit)
            except ValueError as exc:
                errors.append(f"Constraint '{cst.name}': {exc}")
            # If entity has a property with the same metric name, verify dimensional compatibility!
            if cst.entity_id is not None and cst.entity_id in entities:
                ent = entities[cst.entity_id]
                for src in (ent.properties, ent.state):
                    if cst.metric in src and not are_compatible(src[cst.metric].unit, cst.limit.unit):
                        errors.append(
                            f"Constraint '{cst.name}' unit '{cst.limit.unit}' incompatible with "
                            f"entity '{cst.entity_id}.{cst.metric}' unit '{src[cst.metric].unit}'."
                        )

        # Validate global parameters
        for gname, gq in scene.global_parameters.items():
            try:
                validate_unit(gq.unit)
            except ValueError as exc:
                errors.append(f"Global parameter '{gname}': {exc}")

        # Validate frame disclosure (Principle 4)
        if self.require_frame_disclosure:
            if scene.frame.time_horizon.value <= 0 or scene.frame.time_step.value <= 0:
                errors.append("Frame time_horizon and time_step must be strictly positive.")
            if not are_compatible(scene.frame.time_horizon.unit, "second"):
                errors.append(f"Frame time_horizon must have time units, got '{scene.frame.time_horizon.unit}'.")
            if not are_compatible(scene.frame.time_step.unit, "second"):
                errors.append(f"Frame time_step must have time units, got '{scene.frame.time_step.unit}'.")
            if not scene.frame.included_variables:
                errors.append("FrameDisclosure must declare at least one included variable.")
            for cue in scene.frame.unresolved_cues:
                if not _SYMBOLIC_TOKEN_RE.match(cue):
                    errors.append(f"Unresolved cue '{cue}' must be a short symbolic token (no free text).")

        if errors:
            raise BoundaryValidationError(errors)

    def validate_proposal(self, proposal: ReasonerProposal) -> None:
        self.validate_scene(proposal.scene)
        for token in proposal.declared_cue_tokens:
            if not _SYMBOLIC_TOKEN_RE.match(token):
                raise BoundaryValidationError([f"Declared cue token '{token}' contains non-symbolic text."])

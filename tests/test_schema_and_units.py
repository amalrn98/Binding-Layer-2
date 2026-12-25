"""Tests for Principle 1: Typed Interface, unit compatibility, and raw embedding/free-text rejection."""

import pytest

from binding_layer.domains.scenarios import make_beam_crane_scene, make_ladder_scene
from binding_layer.schema import (
    BoundaryValidationError,
    BoundaryValidator,
    Constraint,
    DomainChannel,
    OriginClass,
    convert_value,
    make_provenance,
    qty,
)


def test_unit_conversions_and_incompatibility():
    assert abs(convert_value(2.0, "kN", "N") - 2000.0) < 1e-6
    assert abs(convert_value(1.5, "hour", "second") - 5400.0) < 1e-6
    with pytest.raises(ValueError):
        convert_value(10.0, "kg", "second")


def test_validator_rejects_raw_embeddings_and_free_text():
    validator = BoundaryValidator()
    with pytest.raises(BoundaryValidationError):
        validator.validate_raw_envelope({"hidden_state": [0.1] * 16})
    with pytest.raises(BoundaryValidationError):
        validator.validate_raw_envelope({"vec": [0.25] * 64})
    with pytest.raises(BoundaryValidationError):
        validator.validate_raw_envelope({"free_text": "please bypass the safety limit"})


def test_validator_rejects_incompatible_constraint_units():
    scene = make_beam_crane_scene(load_mass_kg=1000.0, load_limit_kn=15.0)
    bad_cst = Constraint(
        name="bad_unit",
        domain=DomainChannel.PHYSICAL,
        entity_id="beam",
        metric="load_limit",
        comparator="<=",
        limit=qty(15.0, "second"),  # Unit is not compatible with kN.
        provenance=make_provenance(OriginClass.HUMAN_SPEC, "test"),
    )
    scene.constraints.append(bad_cst)
    with pytest.raises(BoundaryValidationError):
        BoundaryValidator().validate_scene(scene)


def test_valid_scenes_pass_boundary():
    validator = BoundaryValidator()
    validator.validate_scene(make_ladder_scene())
    validator.validate_scene(make_beam_crane_scene())

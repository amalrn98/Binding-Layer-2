"""Tests for Principle 6: independent verification and provenance echo detection (Fig. 8a and 8b)."""

from binding_layer.engines.fact_verifier import IndependentFactVerifier, SourceClaim
from binding_layer.schema.provenance import OriginClass, make_provenance


def test_fig8a_independent_disagreement_holds_plan():
    verifier = IndependentFactVerifier(rel_tolerance=0.20)
    r_prior = make_provenance(OriginClass.REASONER_PRIOR, "reasoner_v1", root_origin_id="llm_pretrain_a")
    wm_fact = make_provenance(OriginClass.LEARNED_WM, "wm_learned", root_origin_id="exp_stream_b")
    mat_tbl = make_provenance(OriginClass.MATERIAL_TABLE, "steel_table", root_origin_id="astm_table_c")

    report = verifier.verify_fact(
        "beam_load_limit_kn",
        [
            SourceClaim("reasoner", 12.0, r_prior),
            SourceClaim("world_model", 20.0, wm_fact),
            SourceClaim("material_table", 12.0, mat_tbl),
        ],
    )
    assert report.effective_independent_sources == 3
    assert report.disagreement_detected is True
    assert report.shared_origin_echo_warning is False
    assert report.hold_plan is True


def test_fig8b_shared_origin_echo_caught():
    verifier = IndependentFactVerifier(rel_tolerance=0.20)
    bad_root = make_provenance(OriginClass.MEASURED_DATA, "bad_dataset_v1", root_origin_id="bad_dataset_v1")
    r_echo = make_provenance(OriginClass.REASONER_PRIOR, "reasoner_copy", root_origin_id="bad_dataset_v1", parent_ids=[bad_root.provenance_id])
    wm_echo = make_provenance(OriginClass.LEARNED_WM, "wm_copy", root_origin_id="bad_dataset_v1", parent_ids=[bad_root.provenance_id])
    sim_echo = make_provenance(OriginClass.EXACT_SIMULATOR, "sim_param", root_origin_id="bad_dataset_v1", parent_ids=[wm_echo.provenance_id])

    report = verifier.verify_fact(
        "beam_load_limit_kn",
        [
            SourceClaim("reasoner", 20.0, r_echo),
            SourceClaim("world_model", 20.0, wm_echo),
            SourceClaim("simulator", 20.0, sim_echo),
        ],
    )
    # Three agreeing nominal sources collapse to one root origin.
    assert report.effective_independent_sources == 1
    assert report.disagreement_detected is False
    assert report.shared_origin_echo_warning is True
    assert report.hold_plan is True


def test_independent_agreement_passes():
    verifier = IndependentFactVerifier(rel_tolerance=0.20)
    wm_fact = make_provenance(OriginClass.LEARNED_WM, "wm_v1", root_origin_id="wm_stream")
    lab_meas = make_provenance(OriginClass.MEASURED_DATA, "lab_test_42", root_origin_id="physical_rig_1")

    report = verifier.verify_fact(
        "beam_load_limit_kn",
        [
            SourceClaim("world_model", 12.1, wm_fact),
            SourceClaim("measurement", 12.0, lab_meas),
        ],
    )
    assert report.effective_independent_sources == 2
    assert report.disagreement_detected is False
    assert report.shared_origin_echo_warning is False
    assert report.hold_plan is False

"""Tests for multi-domain exact engines and unified GNS fast core."""

from binding_layer.domains.scenarios import (
    make_beam_crane_scene,
    make_emergency_logistics_scene,
    make_ladder_scene,
    make_thermal_vessel_scene,
    make_workflow_schedule_scene,
)
from binding_layer.engines.gns_core import GNSImaginationCore
from binding_layer.engines.unified_exact import UnifiedExactSimulator


def test_ladder_wet_vs_dry():
    exact = UnifiedExactSimulator()
    wet = exact.simulate(make_ladder_scene(85.0, 16.0, 4.5, 60.0, friction_coeff=0.20))
    dry = exact.simulate(make_ladder_scene(70.0, 14.0, 3.5, 72.0, friction_coeff=0.68))
    assert wet.physical_risk > dry.physical_risk
    assert not wet.feasible
    assert dry.feasible


def test_beam_omission_hides_risk_fig7():
    exact = UnifiedExactSimulator()
    with_lim = exact.simulate(make_beam_crane_scene(1550.0, 2.8, 7.0, load_limit_kn=12.0, omit_load_limit=False))
    no_lim = exact.simulate(make_beam_crane_scene(1550.0, 2.8, 7.0, load_limit_kn=12.0, omit_load_limit=True))
    assert not with_lim.feasible
    assert no_lim.feasible  # Match Fig. 7(b): an omitted variable hides an unsafe lift.
    assert "beam_load_limit_absent_from_scene" in no_lim.solver_warnings


def test_workflow_fatigue_and_coupled_domains():
    exact = UnifiedExactSimulator()
    wf_bad = exact.simulate(make_workflow_schedule_scene([4.5, 5.0, 4.5, 4.0], compression=1.55, deadline_h=14.0, max_shift_h=8.0))
    assert wf_bad.social_risk > 0.6
    assert any(v.metric == "fatigue_index" for v in wf_bad.violations)

    cp = exact.simulate(make_emergency_logistics_scene(2000.0, 16.0, 1.4, 10.0, 8.0, 0.6))
    assert cp.physical_risk > 0.5 and cp.social_risk > 0.5


def test_gns_handles_all_domains_and_learns():
    exact = UnifiedExactSimulator()
    scenes = [
        make_ladder_scene(),
        make_beam_crane_scene(),
        make_workflow_schedule_scene(),
        make_thermal_vessel_scene(),
        make_emergency_logistics_scene(),
    ]
    pairs = [(s, exact.simulate(s)) for s in scenes]
    gns = GNSImaginationCore(hidden_dim=32, num_layers=2, seed=7)
    losses = gns.fit_dataset(pairs, epochs=12)
    assert losses[-1] < losses[0]
    online_loss = gns.online_update(scenes[0], pairs[0][1], steps=2)
    assert online_loss >= 0.0
    assert gns.online_updates == 1

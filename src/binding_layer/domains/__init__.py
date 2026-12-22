"""Multi-domain scenarios and scientific discovery benchmarks."""

from binding_layer.domains.discovery import (
    DiscoveryDataset,
    make_discovery_dataset,
    make_prior_biased_training_set,
)
from binding_layer.domains.scenarios import (
    ScenarioSample,
    build_e1_text_benchmark,
    generate_training_scenes,
    make_beam_crane_scene,
    make_bridge_truss_scene,
    make_emergency_logistics_scene,
    make_inclined_ramp_scene,
    make_ladder_scene,
    make_thermal_vessel_scene,
    make_workflow_schedule_scene,
)

__all__ = [
    "ScenarioSample",
    "make_ladder_scene",
    "make_beam_crane_scene",
    "make_inclined_ramp_scene",
    "make_thermal_vessel_scene",
    "make_bridge_truss_scene",
    "make_workflow_schedule_scene",
    "make_emergency_logistics_scene",
    "generate_training_scenes",
    "build_e1_text_benchmark",
    "DiscoveryDataset",
    "make_discovery_dataset",
    "make_prior_biased_training_set",
]

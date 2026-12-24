"""Pluggable DomainPlugin SPI and multi-scientific plugin registry (v0.2)."""

from binding_layer.plugins.base import CuePattern, DomainPlugin, PluginRegistry, SafetyRequirement
from binding_layer.plugins.baseline_plugin import BaselineAnalyticPlugin
from binding_layer.plugins.chemistry_plugin import RDKitChemistryPlugin, smiles_to_typed_scene
from binding_layer.plugins.feature_encoder import universal_scene_to_graph_tensors
from binding_layer.plugins.mujoco_plugin import MuJoCo3DPlugin
from binding_layer.plugins.pharmacology_plugin import PharmacologyPKPDPlugin, make_pkpd_dosing_scene
from binding_layer.plugins.pymunk_plugin import PyMunk2DPlugin
from binding_layer.plugins.structure_oracle import (
    DEFAULT_PDB_TARGETS,
    DEFAULT_UNIPROT_TARGETS,
    AlphaFoldDBOracle,
    ExternalAF3JSONOracle,
    HeuristicBindingSurrogate,
    RCSBPDBOracle,
    StructureBindingForecast,
    StructureBindingRequest,
    StructureOracle,
)


def default_plugin_registry(structure_oracle: StructureOracle | None = None) -> PluginRegistry:
    """Create a PluginRegistry populated with all built-in scientific & operational plugins."""
    reg = PluginRegistry()
    reg.register(MuJoCo3DPlugin())
    reg.register(PyMunk2DPlugin())
    reg.register(RDKitChemistryPlugin())
    reg.register(PharmacologyPKPDPlugin(structure_oracle=structure_oracle))
    reg.register(BaselineAnalyticPlugin())
    return reg


__all__ = [
    "DomainPlugin",
    "PluginRegistry",
    "SafetyRequirement",
    "CuePattern",
    "default_plugin_registry",
    "universal_scene_to_graph_tensors",
    "MuJoCo3DPlugin",
    "PyMunk2DPlugin",
    "RDKitChemistryPlugin",
    "smiles_to_typed_scene",
    "PharmacologyPKPDPlugin",
    "make_pkpd_dosing_scene",
    "BaselineAnalyticPlugin",
    "StructureOracle",
    "StructureBindingRequest",
    "StructureBindingForecast",
    "ExternalAF3JSONOracle",
    "HeuristicBindingSurrogate",
    "AlphaFoldDBOracle",
    "RCSBPDBOracle",
    "DEFAULT_UNIPROT_TARGETS",
    "DEFAULT_PDB_TARGETS",
]

"""The Binding Layer: Alignment at the Interface Between Language Models and World Models.

Reference implementation of the cognitive architecture proposed by Amal Nair (2026).
"""

from binding_layer.runtime import BindingLayerOrchestrator, RuntimeConfig
from binding_layer.schema.contracts import (
    DecisionRecord,
    DiscrepancyReport,
    DomainForecast,
    ForecastRecord,
    ReasonerProposal,
    ValuationOutput,
    ValuationRecord,
    VerdictEnvelope,
)
from binding_layer.schema.scene import (
    Constraint,
    DomainChannel,
    Entity,
    FrameDisclosure,
    Quantity,
    Relation,
    TypedScene,
)

__all__ = [
    "BindingLayerOrchestrator",
    "RuntimeConfig",
    "TypedScene",
    "Entity",
    "Relation",
    "Constraint",
    "Quantity",
    "DomainChannel",
    "FrameDisclosure",
    "ReasonerProposal",
    "DomainForecast",
    "DiscrepancyReport",
    "ValuationOutput",
    "VerdictEnvelope",
    "ForecastRecord",
    "ValuationRecord",
    "DecisionRecord",
]

__version__ = "0.1.0"

"""Abstract interface for simulation engines (Fast Imagination Core and Exact Simulator)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from binding_layer.schema.contracts import DomainForecast
from binding_layer.schema.scene import TypedScene


class SimulationEngine(ABC):
    """Unified simulation interface over a typed multi-domain scene."""

    engine_name: str

    @abstractmethod
    def simulate(self, scene: TypedScene) -> DomainForecast:
        """Run `scene` forward and return a typed cross-domain `DomainForecast`."""

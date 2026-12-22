"""Valuator package (V): neural network, always-on EWC, review gate, and intuition."""

from binding_layer.valuator.ewc import EWCValuator
from binding_layer.valuator.intuition import InstinctBaseline, IntuitionHunch, combine_intuition_hunch
from binding_layer.valuator.network import (
    VALUATOR_FEATURE_NAMES,
    VALUATOR_INPUT_DIM,
    NeuralValuatorNet,
    build_initial_valuator_dataset,
    forecast_to_valuator_features,
    make_canary_probe_set,
    reference_value_target,
)
from binding_layer.valuator.review_gate import ReviewGate

__all__ = [
    "VALUATOR_FEATURE_NAMES",
    "VALUATOR_INPUT_DIM",
    "NeuralValuatorNet",
    "forecast_to_valuator_features",
    "reference_value_target",
    "make_canary_probe_set",
    "build_initial_valuator_dataset",
    "EWCValuator",
    "ReviewGate",
    "InstinctBaseline",
    "IntuitionHunch",
    "combine_intuition_hunch",
]

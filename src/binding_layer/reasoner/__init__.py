"""Pluggable Reasoner backends (local CPU open-weights LLM + deterministic test baseline)."""

from binding_layer.reasoner.base import ReasonerBackend
from binding_layer.reasoner.local_llm import DEFAULT_MODEL_PATH, LocalLlamaReasoner, json_to_typed_scene
from binding_layer.reasoner.openai_compat import OpenAICompatibleReasoner, TransformersReasoner
from binding_layer.reasoner.structured_baseline import DeterministicTestReasoner

__all__ = [
    "ReasonerBackend",
    "LocalLlamaReasoner",
    "OpenAICompatibleReasoner",
    "TransformersReasoner",
    "DEFAULT_MODEL_PATH",
    "json_to_typed_scene",
    "DeterministicTestReasoner",
]

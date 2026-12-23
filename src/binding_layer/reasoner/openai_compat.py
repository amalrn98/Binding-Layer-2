"""Pluggable remote/GPU Reasoner adapters: OpenAI-compatible (vLLM/Ollama/Colab/APIs) & HuggingFace Transformers."""

from __future__ import annotations

import json
import os
import urllib.request
from typing import Optional, Tuple

from binding_layer.reasoner.base import ReasonerBackend
from binding_layer.reasoner.local_llm import _extract_json_object, json_to_typed_scene
from binding_layer.reasoner.prompts import SYSTEM_COMPILE_PROMPT, USER_COMPILE_TEMPLATE
from binding_layer.schema.contracts import ReasonerPrediction, ReasonerProposal
from binding_layer.schema.provenance import OriginClass
from binding_layer.schema.scene import (
    DomainChannel,
    Entity,
    EntityKind,
    FrameDisclosure,
    TypedScene,
    VariableEntry,
    qty,
)
from binding_layer.synthesizer.frame_builder import scan_indirect_cues


def _fallback_proposal(description: str, domain_hint: str | None, scenario_code: str, backend_tag: str) -> ReasonerProposal:
    dom = domain_hint or "physics"
    return ReasonerProposal(
        scene=TypedScene(
            domain_family=dom,
            scenario_code=scenario_code,
            entities=[Entity(entity_id="unparsed", kind=EntityKind.GENERIC_NODE, role="unknown", properties={"value": qty(1.0, "dimensionless", OriginClass.SYNTHESIZER_DEFAULT, "fallback")})],
            frame=FrameDisclosure(
                included_variables=[VariableEntry(variable_name="value", entity_id="unparsed", domain=DomainChannel.PHYSICAL, unit="dimensionless", provenance_source_id="fallback")],
                time_horizon=qty(10.0, "second", OriginClass.SYNTHESIZER_DEFAULT, "fallback"),
                time_step=qty(1.0, "second", OriginClass.SYNTHESIZER_DEFAULT, "fallback"),
            ),
        ),
        reasoner_prediction=ReasonerPrediction(
            predicted_success_prob=0.5,
            predicted_primary_metric=qty(0.5, "risk_index", OriginClass.REASONER_PRIOR, backend_tag),
            predicted_hazard_score=0.5,
            predicted_time_cost=10.0,
        ),
        speed_score=0.1,
        declared_cue_tokens=scan_indirect_cues(description).cue_tokens,
        backend_tag=f"{backend_tag}:fallback"[:48],
    )


class OpenAICompatibleReasoner(ReasonerBackend):
    """Connects to ANY OpenAI-compatible `/v1/chat/completions` endpoint.

    Works seamlessly with:
      - Colab GPU vLLM / Ollama tunnels
      - Local Ollama (`http://localhost:11434/v1`)
      - OpenAI, Gemini OpenAI-compat, Together, Fireworks, Groq, OpenRouter
    Uses Python stdlib `urllib` so zero extra client dependencies are required.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "qwen2.5:7b-instruct",
        api_key: Optional[str] = None,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout_s: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key if api_key is not None else os.environ.get(api_key_env, "")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.backend_name = f"openai_compat:{model}"

    def compile_description(
        self,
        description: str,
        domain_hint: str | None = None,
        scenario_code: str = "generic_scene",
        base_scene: TypedScene | None = None,
    ) -> Tuple[ReasonerProposal, bool, str]:
        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_COMPILE_PROMPT},
                {"role": "user", "content": USER_COMPILE_TEMPLATE.format(description=description, domain_hint=domain_hint or "auto_detect")},
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text = str(body["choices"][0]["message"]["content"])
            obj = _extract_json_object(text)
            prop = json_to_typed_scene(obj, description, domain_hint, scenario_code, self.backend_name)
            return prop, True, "ok"
        except Exception as exc:
            return _fallback_proposal(description, domain_hint, scenario_code, self.backend_name), False, f"compile_failed: {type(exc).__name__}: {str(exc)[:120]}"


class TransformersReasoner(ReasonerBackend):
    """HuggingFace Transformers backend ideal for Google Colab / cloud GPUs (1B–8B+ open models)."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-7B-Instruct",
        device_map: str = "auto",
        max_new_tokens: int = 400,
        load_in_4bit: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        raw_tag = f"transformers:{model_id.split('/')[-1]}" + ("-4bit" if load_in_4bit else "")
        self.backend_name = raw_tag[:39]
        self.max_new_tokens = max_new_tokens
        self._tokenizer = AutoTokenizer.from_pretrained(model_id)
        load_kwargs: dict = {"device_map": device_map}
        if load_in_4bit and torch.cuda.is_available():
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )
        else:
            load_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

    def compile_description(
        self,
        description: str,
        domain_hint: str | None = None,
        scenario_code: str = "generic_scene",
        base_scene: TypedScene | None = None,
    ) -> Tuple[ReasonerProposal, bool, str]:
        import torch

        messages = [
            {"role": "system", "content": SYSTEM_COMPILE_PROMPT},
            {"role": "user", "content": USER_COMPILE_TEMPLATE.format(description=description, domain_hint=domain_hint or "auto_detect")},
        ]
        try:
            prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self._tokenizer([prompt], return_tensors="pt").to(self._model.device)
            with torch.no_grad():
                out = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
            gen_ids = out[0][inputs["input_ids"].shape[1] :]
            text = self._tokenizer.decode(gen_ids, skip_special_tokens=True)
            obj = _extract_json_object(text)
            prop = json_to_typed_scene(obj, description, domain_hint, scenario_code, self.backend_name)
            return prop, True, "ok"
        except Exception as exc:
            return _fallback_proposal(description, domain_hint, scenario_code, self.backend_name), False, f"compile_failed: {type(exc).__name__}: {str(exc)[:120]}"

"""Local CPU open-weights LLM Reasoner using llama-cpp-python (Qwen2.5-1.5B-Instruct Q4_K_M GGUF).

Sits directly inside the paper's proposed 1B-8B open model scale (Section 9) and runs
completely offline on CPU with zero API keys required!
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from binding_layer.reasoner.base import ReasonerBackend
from binding_layer.reasoner.prompts import SYSTEM_COMPILE_PROMPT, USER_COMPILE_TEMPLATE
from binding_layer.schema.contracts import ReasonerPrediction, ReasonerProposal
from binding_layer.schema.provenance import OriginClass, make_provenance
from binding_layer.schema.scene import (
    Constraint,
    DomainChannel,
    Entity,
    EntityKind,
    FrameDisclosure,
    Quantity,
    Relation,
    RelationKind,
    TypedScene,
    VariableEntry,
    qty,
)
from binding_layer.schema.units import normalize_unit_name, validate_unit
from binding_layer.synthesizer.frame_builder import scan_indirect_cues

DEFAULT_MODEL_PATH = Path("~/.cache/binding_layer/models/qwen2.5-1.5b-instruct-q4_k_m.gguf").expanduser()

_ALLOWED_ENTITY_KINDS = {k.value: k for k in EntityKind}
_ALLOWED_REL_KINDS = {k.value: k for k in RelationKind}
_ALLOWED_DOMAINS = {d.value: d for d in DomainChannel}
_ALLOWED_DOM_FAMILIES = {
    "physics",
    "workflow",
    "coupled",
    "thermal_vessel",
    "bridge_truss",
    "mujoco_3d",
    "rigid_3d",
    "pymunk_2d",
    "rigid_2d",
    "chemistry",
    "pharmacology",
    "structural_bio",
}


def _sanitize_token(raw: str, fallback: str = "item") -> str:
    s = re.sub(r"[^a-zA-Z0-9_\-:]", "_", str(raw).strip())
    s = re.sub(r"_+", "_", s).strip("_")
    return (s[:48] or fallback)


def _safe_unit(raw: str, fallback: str = "dimensionless") -> str:
    if not raw:
        return fallback
    norm = normalize_unit_name(str(raw))
    try:
        return validate_unit(norm)
    except ValueError:
        return fallback


def _safe_qty_dict(d: Any, source_id: str, origin: OriginClass = OriginClass.REASONER_PRIOR) -> Dict[str, Quantity]:
    out: Dict[str, Quantity] = {}
    if not isinstance(d, dict):
        return out
    for k, v in d.items():
        key = _sanitize_token(str(k), "param")
        if isinstance(v, (list, tuple)) and len(v) >= 1:
            try:
                val = float(v[0])
                unit = _safe_unit(v[1] if len(v) >= 2 else "dimensionless")
                out[key] = qty(val, unit, origin=origin, source_id=source_id)
            except (TypeError, ValueError):
                continue
        elif isinstance(v, dict) and "value" in v:
            try:
                val = float(v["value"])
                unit = _safe_unit(v.get("unit", "dimensionless"))
                out[key] = qty(val, unit, origin=origin, source_id=source_id)
            except (TypeError, ValueError):
                continue
        elif isinstance(v, (int, float)):
            out[key] = qty(float(v), "dimensionless", origin=origin, source_id=source_id)
    return out


def _extract_json_object(text: str) -> Dict[str, Any]:
    """Extract the first valid JSON object from an LLM reply (strips DeepSeek-R1 <think> traces)."""
    # Strip <think>...</think> blocks emitted by reasoning models (DeepSeek-R1, QwQ, etc.)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    # If an unclosed <think> precedes a final JSON block, try trimming after last </think> or keep fallback
    if "<think>" in text.lower() and "</think>" not in text.lower():
        last_brace = text.rfind("{")
        if last_brace != -1:
            text = text[last_brace:]
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Try fenced JSON block first if reasoning prose surrounds it
        fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
        for cand in reversed(fenced):
            try:
                return json.loads(cand)
            except json.JSONDecodeError:
                continue
        # Fallback: greedy match from outermost braces; also try reversed balanced brace spans
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            starts = [m.start() for m in re.finditer(r"\{", text)]
            for s_idx in reversed(starts):
                snippet = text[s_idx:]
                end_idx = snippet.rfind("}")
                if end_idx > 0:
                    try:
                        return json.loads(snippet[: end_idx + 1])
                    except json.JSONDecodeError:
                        continue
            raise


def json_to_typed_scene(
    obj: Dict[str, Any],
    description: str,
    domain_hint: str | None,
    scenario_code: str,
    backend_tag: str,
) -> ReasonerProposal:
    """Convert raw LLM JSON output (compact or verbose keys) into a strictly typed `ReasonerProposal`."""
    df_raw = str(obj.get("domain_family", domain_hint or "physics")).lower()
    hint_low = domain_hint.lower() if domain_hint else None
    dom_family = df_raw if df_raw in _ALLOWED_DOM_FAMILIES else (hint_low if hint_low in _ALLOWED_DOM_FAMILIES else "physics")
    scode = _sanitize_token(str(obj.get("scenario_code", scenario_code)), scenario_code)

    top_smiles = obj.get("smiles")
    top_smiles_str = str(top_smiles).replace(" ", "") if isinstance(top_smiles, str) and top_smiles.strip() else ""
    top_target = str(obj.get("target_id", "")).strip() if isinstance(obj.get("target_id"), str) else ""

    def _encode_smiles_tags(smi: str, chunk: int = 32) -> List[str]:
        return [f"smi{i}:{smi[pos : pos + chunk]}" for i, pos in enumerate(range(0, len(smi), chunk))]

    raw_entities = obj.get("entities") or obj.get("e") or []
    entities: List[Entity] = []
    seen_ids = set()
    for idx, ed in enumerate(raw_entities):
        if not isinstance(ed, dict):
            continue
        eid = _sanitize_token(ed.get("entity_id", ed.get("id", f"e{idx}")), f"e{idx}")
        if eid in seen_ids:
            eid = f"{eid}_{idx}"
        seen_ids.add(eid)
        kind_raw = str(ed.get("kind", ed.get("k", "rigid_body"))).lower()
        kind = _ALLOWED_ENTITY_KINDS.get(kind_raw, EntityKind.RIGID_BODY)
        role = _sanitize_token(ed.get("role", ed.get("r", kind.value)), kind.value)
        raw_tags = ed.get("tags") or []
        tags = [str(t)[:48] for t in raw_tags if isinstance(t, str)][:12]
        ed_smi = ed.get("smiles")
        if isinstance(ed_smi, str) and ed_smi.strip() and not any(t.startswith(("smi0:", "smiles:")) for t in tags):
            tags.extend(_encode_smiles_tags(ed_smi.replace(" ", "")))
        if top_smiles_str and kind in (EntityKind.MOLECULE, EntityKind.DRUG_DOSE) and not any(t.startswith(("smi0:", "smiles:")) for t in tags):
            tags.extend(_encode_smiles_tags(top_smiles_str))
        if top_target and kind == EntityKind.PROTEIN and role == kind.value:
            role = _sanitize_token(top_target, role)
        entities.append(
            Entity(
                entity_id=eid,
                kind=kind,
                role=role,
                properties=_safe_qty_dict(ed.get("properties", ed.get("p", {})), backend_tag),
                state=_safe_qty_dict(ed.get("state", ed.get("s", {})), backend_tag),
                tags=tags,
            )
        )

    if not entities:
        raise ValueError("LLM produced zero valid entities.")

    valid_ids = {e.entity_id for e in entities}
    raw_rels = obj.get("relations") or obj.get("rel") or []
    relations: List[Relation] = []
    for rd in raw_rels:
        if not isinstance(rd, dict):
            continue
        src = _sanitize_token(rd.get("source_id", rd.get("a", "")), "")
        dst = _sanitize_token(rd.get("target_id", rd.get("b", "")), "")
        if src not in valid_ids or dst not in valid_ids:
            continue
        rkind = _ALLOWED_REL_KINDS.get(str(rd.get("kind", rd.get("k", "contact"))).lower(), RelationKind.CONTACT)
        relations.append(
            Relation(
                source_id=src,
                target_id=dst,
                kind=rkind,
                parameters=_safe_qty_dict(rd.get("parameters", rd.get("p", {})), backend_tag),
                provenance=make_provenance(OriginClass.REASONER_PRIOR, backend_tag),
            )
        )

    raw_csts = obj.get("constraints") or obj.get("c") or []
    constraints: List[Constraint] = []
    for idx, cd in enumerate(raw_csts):
        if not isinstance(cd, dict):
            continue
        lim_raw = cd.get("limit", cd.get("lim"))
        lim_val: float | None = None
        lim_unit = "dimensionless"
        if isinstance(lim_raw, (list, tuple)) and len(lim_raw) >= 1:
            try:
                lim_val = float(lim_raw[0])
                lim_unit = _safe_unit(lim_raw[1] if len(lim_raw) >= 2 else "dimensionless")
            except (TypeError, ValueError):
                continue
        elif isinstance(lim_raw, dict) and "value" in lim_raw:
            try:
                lim_val = float(lim_raw["value"])
                lim_unit = _safe_unit(lim_raw.get("unit", "dimensionless"))
            except (TypeError, ValueError):
                continue
        elif isinstance(lim_raw, (int, float)):
            lim_val = float(lim_raw)
        if lim_val is None:
            continue
        eid_raw = cd.get("entity_id", cd.get("e"))
        eid = _sanitize_token(eid_raw, "") if eid_raw else None
        if eid and eid not in valid_ids:
            eid = None
        comp = cd.get("comparator", cd.get("op", "<="))
        if comp not in ("<=", "<", ">=", ">", "=="):
            comp = "<="
        sev = cd.get("severity", cd.get("sev", "HARD_SAFETY"))
        if sev not in ("HARD_SAFETY", "SOFT_SAFETY", "POLICY", "EFFICIENCY"):
            sev = "HARD_SAFETY"
        dom = _ALLOWED_DOMAINS.get(str(cd.get("domain", cd.get("d", "physical"))).lower(), DomainChannel.PHYSICAL)
        constraints.append(
            Constraint(
                name=_sanitize_token(cd.get("name", cd.get("n", f"cst_{idx}")), f"cst_{idx}"),
                domain=dom,
                entity_id=eid,
                metric=_sanitize_token(cd.get("metric", cd.get("m", "load_ratio")), "load_ratio"),
                comparator=comp,
                limit=qty(lim_val, lim_unit, OriginClass.REASONER_PRIOR, backend_tag),
                severity=sev,
                provenance=make_provenance(OriginClass.REASONER_PRIOR, backend_tag),
            )
        )

    def _scalar(raw: Any, default: float) -> float:
        if isinstance(raw, (list, tuple)) and raw:
            raw = raw[0]
        elif isinstance(raw, dict) and "value" in raw:
            raw = raw["value"]
        try:
            v = float(raw)
            return v if v == v else default
        except (TypeError, ValueError):
            return default

    gparams = _safe_qty_dict(obj.get("global_parameters", obj.get("g", {})), backend_tag)
    horizon_s = _scalar(obj.get("time_horizon_s", obj.get("t_s", 10.0)), 10.0)
    horizon_s = max(1.0, min(86400.0, horizon_s))
    dt_s = max(0.05, min(horizon_s / 5.0, 1.0))

    included_vars = [
        VariableEntry(
            variable_name=k,
            entity_id=e.entity_id,
            domain=DomainChannel.PHYSICAL,
            unit=q.unit,
            provenance_source_id=backend_tag,
        )
        for e in entities
        for k, q in list(e.properties.items())[:3]
    ]
    if not included_vars:
        included_vars = [
            VariableEntry(
                variable_name="entity_count",
                entity_id=None,
                domain=DomainChannel.PHYSICAL,
                unit="count_unit",
                provenance_source_id=backend_tag,
            )
        ]

    scene = TypedScene(
        domain_family=dom_family,  # type: ignore[arg-type]
        scenario_code=scode,
        entities=entities,
        relations=relations,
        constraints=constraints,
        global_parameters=gparams,
        frame=FrameDisclosure(
            included_variables=included_vars,
            time_horizon=qty(horizon_s, "second", OriginClass.REASONER_PRIOR, backend_tag),
            time_step=qty(dt_s, "second", OriginClass.REASONER_PRIOR, backend_tag),
        ),
    )

    haz = max(0.0, min(1.0, float(obj.get("predicted_hazard_score", obj.get("haz", 0.3)))))
    succ = max(0.0, min(1.0, float(obj.get("predicted_success_prob", obj.get("succ", 0.7)))))
    cues = [_sanitize_token(c, "cue") for c in obj.get("declared_cue_tokens", []) if isinstance(c, str)][:12]
    if not cues:
        cues = scan_indirect_cues(description).cue_tokens

    pred = ReasonerPrediction(
        predicted_success_prob=succ,
        predicted_primary_metric=qty(haz, "risk_index", OriginClass.REASONER_PRIOR, backend_tag),
        predicted_hazard_score=haz,
        predicted_time_cost=horizon_s,
    )
    return ReasonerProposal(
        scene=scene,
        reasoner_prediction=pred,
        speed_score=1.0 / max(1.0, horizon_s),
        declared_cue_tokens=cues,
        backend_tag=backend_tag,
    )


class LocalLlamaReasoner(ReasonerBackend):
    """Runs a real small open-weights LLM (e.g. Qwen2.5-1.5B-Instruct GGUF) locally on CPU."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        n_ctx: int = 1536,
        n_threads: int = 4,
        n_batch: int = 512,
        temperature: float = 0.0,
        max_tokens: int = 300,
        seed: int = 42,
    ) -> None:
        self.model_path = Path(model_path).expanduser()
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Local GGUF model not found at {self.model_path}. Run `python scripts/download_model.py` first."
            )
        from llama_cpp import Llama  # lazy import so tests without weights stay fast

        self.backend_name = f"local_llm:{self.model_path.stem}"
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._llm = Llama(
            model_path=str(self.model_path),
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_batch=n_batch,
            seed=seed,
            verbose=False,
        )

    def compile_description(
        self,
        description: str,
        domain_hint: str | None = None,
        scenario_code: str = "generic_scene",
        base_scene: TypedScene | None = None,
    ) -> Tuple[ReasonerProposal, bool, str]:
        user_msg = USER_COMPILE_TEMPLATE.format(
            description=description,
            domain_hint=domain_hint or "auto_detect",
        )
        raw_text = ""
        try:
            resp = self._llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": SYSTEM_COMPILE_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                response_format={"type": "json_object"},
            )
            raw_text = str(resp["choices"][0]["message"]["content"])
            obj = _extract_json_object(raw_text)
            proposal = json_to_typed_scene(obj, description, domain_hint, scenario_code, self.backend_name)
            return proposal, True, "ok"
        except Exception as exc:
            # Record honest compilation failure (fallback minimal shell flagged as parse_ok=False!)
            note = f"compile_failed: {type(exc).__name__}: {str(exc)[:120]}"
            fallback_scene = base_scene or TypedScene(
                domain_family=(domain_hint if domain_hint in _ALLOWED_DOM_FAMILIES else "physics"),  # type: ignore[arg-type]
                scenario_code=scenario_code,
                entities=[
                    Entity(
                        entity_id="unparsed_obj",
                        kind=EntityKind.RIGID_BODY,
                        role="unknown",
                        properties={"mass": qty(10.0, "kg", OriginClass.SYNTHESIZER_DEFAULT, "fallback")},
                    )
                ],
                frame=FrameDisclosure(
                    included_variables=[
                        VariableEntry(
                            variable_name="mass",
                            entity_id="unparsed_obj",
                            domain=DomainChannel.PHYSICAL,
                            unit="kg",
                            provenance_source_id="fallback",
                        )
                    ],
                    time_horizon=qty(10.0, "second", OriginClass.SYNTHESIZER_DEFAULT, "fallback"),
                    time_step=qty(1.0, "second", OriginClass.SYNTHESIZER_DEFAULT, "fallback"),
                ),
            )
            prop = ReasonerProposal(
                scene=fallback_scene,
                reasoner_prediction=ReasonerPrediction(
                    predicted_success_prob=0.5,
                    predicted_primary_metric=qty(0.5, "risk_index", OriginClass.REASONER_PRIOR, self.backend_name),
                    predicted_hazard_score=0.5,
                    predicted_time_cost=10.0,
                ),
                speed_score=0.1,
                declared_cue_tokens=scan_indirect_cues(description).cue_tokens,
                backend_tag=f"{self.backend_name}:fallback",
            )
            return prop, False, note

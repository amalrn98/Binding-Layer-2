"""Compact single-line minified JSON prompts for local open-weights CPU LLM scene compilation.

Emits ONE single-line minified JSON object using `[value, "unit"]` quantity tuples to cut
CPU decode tokens by ~65% and prevent pretty-print truncation.
"""

SYSTEM_COMPILE_PROMPT = (
    'Return ONE single-line minified JSON (no spaces/newlines) with keys: '
    'domain_family,scenario_code,t_s,g,e,rel,c,haz,succ. '
    'domain_family in ["physics","workflow","coupled","thermal_vessel","bridge_truss"]. '
    'Every quantity in g, e[].p, e[].s, c[].lim MUST be [number,"unit"]. '
    'Include safety vars (friction_coeff,load_limit,pressure_limit,max_shift_hours,safety_buffer,deadline,budget) if stated or implied.\n'
    'Example: {"domain_family":"physics","scenario_code":"box_slide","t_s":8,"g":{"friction_coeff":[0.4,"coeff"]},'
    '"e":[{"id":"box","k":"load","r":"cargo","p":{"mass":[50,"kg"]},"s":{"vx":[2,"m/s"]}},'
    '{"id":"slab","k":"support","r":"floor","p":{},"s":{}}],'
    '"rel":[{"a":"box","b":"slab","k":"contact"}],'
    '"c":[{"n":"stop","d":"physical","m":"stop_distance","op":"<=","lim":[3,"m"],"sev":"HARD_SAFETY"}],"haz":0.3,"succ":0.8}'
)

USER_COMPILE_TEMPLATE = "Text: {description}\nHint: {domain_hint}\nMinified JSON only."

DOMAIN_SYSTEM_PROMPTS = {
    "pymunk_2d": (
        'Return ONE single-line minified JSON (no markdown, no explanation) with keys: '
        'domain_family,scenario_code,t_s,g,e,rel,c,haz,succ. '
        'domain_family MUST be "pymunk_2d". Every quantity MUST be [number,"unit"]. '
        'Include g.friction_coeff ([val,"coeff"]), g.slope_angle ([val,"degree"]) if sloped, '
        'and dynamic entities with k="particle" or "rigid_body", p.mass ([val,"kg"]), p.radius ([val,"m"]), '
        's.x ([val,"m"]), s.y ([val,"m"]), s.vx ([val,"m/s"]), s.vy ([val,"m/s"]). '
        'Example: {"domain_family":"pymunk_2d","scenario_code":"ramp_ball","t_s":3,'
        '"g":{"friction_coeff":[0.25,"coeff"],"slope_angle":[20,"degree"]},'
        '"e":[{"id":"ball","k":"particle","r":"ball","p":{"mass":[6,"kg"],"radius":[0.25,"m"]},"s":{"x":[0,"m"],"y":[3,"m"],"vx":[1,"m/s"]}}],'
        '"rel":[],"c":[],"haz":0.4,"succ":0.7}'
    ),
    "mujoco_3d": (
        'Return ONE single-line minified JSON (no markdown, no explanation) with keys: '
        'domain_family,scenario_code,t_s,g,e,rel,c,haz,succ. '
        'domain_family MUST be "mujoco_3d". Every quantity MUST be [number,"unit"]. '
        'Include g.friction_coeff ([val,"coeff"]) and rigid_body entities with p.mass ([val,"kg"]), p.radius ([val,"m"]), '
        's.x ([val,"m"]), s.y ([val,"m"]), s.z ([val,"m"]), s.vx ([val,"m/s"]). '
        'Include safety vars (friction_coeff, mass, load_limit) whenever stated or implied (waxed floor=low friction). '
        'Example: {"domain_family":"mujoco_3d","scenario_code":"crate_slide","t_s":3,'
        '"g":{"friction_coeff":[0.18,"coeff"]},'
        '"e":[{"id":"crate","k":"rigid_body","r":"cargo","p":{"mass":[140,"kg"],"radius":[0.35,"m"]},"s":{"z":[0.5,"m"],"vx":[4,"m/s"]}}],'
        '"rel":[],"c":[],"haz":0.5,"succ":0.6}'
    ),
    "chemistry": (
        'Return ONE single-line minified JSON (no markdown, no explanation) with keys: '
        'domain_family,scenario_code,t_s,smiles,g,e,rel,c,haz,succ. '
        'domain_family MUST be "chemistry". Put the exact SMILES string in top-level "smiles" (and inside entity tags if known). '
        'Include one entity with id="mol_main", k="molecule", p.dose ([val,"mg"]), '
        'p.reactive_limit ([0.4,"risk_index"]), p.toxicity_limit ([0.45,"risk_index"]) whenever safety/reactivity/toxicity is relevant. '
        'Every quantity MUST be [number,"unit"]. '
        'Example: {"domain_family":"chemistry","scenario_code":"aspirin","t_s":10,"smiles":"CC(=O)Oc1ccccc1C(=O)O",'
        '"g":{},"e":[{"id":"mol_main","k":"molecule","r":"aspirin","p":{"dose":[100,"mg"],"reactive_limit":[0.4,"risk_index"],"toxicity_limit":[0.45,"risk_index"]},"s":{}}],'
        '"rel":[],"c":[],"haz":0.2,"succ":0.9}'
    ),
    "pharmacology": (
        'Return ONE single-line minified JSON (no markdown, no explanation) with keys: '
        'domain_family,scenario_code,t_s,smiles,target_id,g,e,rel,c,haz,succ. '
        'domain_family MUST be "pharmacology". Every quantity MUST be [number,"unit"]. '
        'Include entities: "drug" (k="drug_dose", p.dose_mg [val,"mg"], p.n_doses [val,"count_unit"], p.interval_h [val,"hour"], '
        'p.vd_l [val,"L"], p.therapeutic_max_conc [val,"mg_per_L"], p.therapeutic_min_conc [val,"mg_per_L"]), '
        '"liver" (k="organ", p.cyp_inhibition_factor [0.1-1.0,"dimensionless"], p.hepatic_capacity [1.0,"organ_load_idx"]), '
        '"kidney" (k="organ", p.egfr [val,"mL_per_min"]), "target" (k="protein", r=gene name like "EGFR"/"CYP3A4"). '
        'Example: {"domain_family":"pharmacology","scenario_code":"pk_egfr","t_s":36,"target_id":"EGFR","smiles":"CC(=O)Nc1ccc(O)cc1",'
        '"g":{},"e":[{"id":"drug","k":"drug_dose","r":"drug","p":{"dose_mg":[250,"mg"],"n_doses":[3,"count_unit"],"interval_h":[8,"hour"],"vd_l":[42,"L"],"therapeutic_max_conc":[4.5,"mg_per_L"],"therapeutic_min_conc":[1.0,"mg_per_L"]},"s":{}},'
        '{"id":"liver","k":"organ","r":"liver","p":{"cyp_inhibition_factor":[0.5,"dimensionless"],"hepatic_capacity":[1.0,"organ_load_idx"]},"s":{}},'
        '{"id":"kidney","k":"organ","r":"kidney","p":{"egfr":[60,"mL_per_min"]},"s":{}},'
        '{"id":"target","k":"protein","r":"EGFR","p":{"seq_len":[320,"count_unit"]},"s":{}}],"rel":[],"c":[],"haz":0.4,"succ":0.7}'
    ),
    "workflow": (
        'Return ONE single-line minified JSON (no markdown, no explanation) with keys: '
        'domain_family,scenario_code,t_s,g,e,rel,c,haz,succ. '
        'domain_family MUST be "workflow". Every quantity MUST be [number,"unit"]. '
        'Include g.deadline ([val,"hour"]), g.budget ([val,"usd"]), g.safety_buffer ([val,"hour"]). '
        'Entities: tasks with k="task", p.duration ([val,"hour"]), p.compression_factor ([val,"dimensionless"]), '
        'and crew with id="crew", k="agent_crew", p.max_shift_hours ([val,"hour"]). '
        'Include sequential rel edges (k="depends_on" between consecutive tasks, and k="assigned_to" from each task to "crew"). '
        'Example: {"domain_family":"workflow","scenario_code":"ops_plan","t_s":48,'
        '"g":{"deadline":[14,"hour"],"budget":[5000,"usd"],"safety_buffer":[1.5,"hour"]},'
        '"e":[{"id":"t1","k":"task","r":"task","p":{"duration":[4,"hour"],"compression_factor":[1.2,"dimensionless"]},"s":{}},'
        '{"id":"t2","k":"task","r":"task","p":{"duration":[3,"hour"],"compression_factor":[1.2,"dimensionless"]},"s":{}},'
        '{"id":"crew","k":"agent_crew","r":"crew","p":{"max_shift_hours":[8,"hour"]},"s":{}}],'
        '"rel":[{"a":"t1","b":"t2","k":"depends_on"},{"a":"t1","b":"crew","k":"assigned_to"},{"a":"t2","b":"crew","k":"assigned_to"}],'
        '"c":[],"haz":0.3,"succ":0.8}'
    ),
}


def get_compile_prompts(domain_hint: str | None = None, domain_aware: bool = False) -> tuple[str, str]:
    """Return (system_prompt, user_template). Preserves legacy physics prompt when domain_aware=False."""
    if domain_aware and domain_hint and domain_hint.lower() in DOMAIN_SYSTEM_PROMPTS:
        return DOMAIN_SYSTEM_PROMPTS[domain_hint.lower()], USER_COMPILE_TEMPLATE
    return SYSTEM_COMPILE_PROMPT, USER_COMPILE_TEMPLATE


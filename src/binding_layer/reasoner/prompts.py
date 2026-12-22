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

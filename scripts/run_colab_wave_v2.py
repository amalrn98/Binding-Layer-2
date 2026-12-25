#!/usr/bin/env python3
"""Fast single-model Colab T4 wave orchestrator with 20s checkpointing & JEPA scene export.

Features designed for free-tier Colab's ~14-minute reclaim window:
  1. Clones latest `amalrn98/Binding-Layer-2` on the Colab VM.
  2. Saves `partial_<domain>.json` after every domain (`pymunk_2d`, `mujoco_3d`, `chemistry`,
     `pharmacology`, `workflow`) and pulls every saved JSON straight to local disk every 20s.
  3. Reuses `md_e1`'s compiled scene cache directly in `run_live_llm_e3` (cuts GPU runtime ~45%!).
  4. Exports `jepa_precompiled_<slug>.json` (the 16 physics scenes compiled by this model) so
     the final `LLM -> Binding Layer -> Meta V-JEPA 2` suite runs cleanly across ALL models!
  5. Auto-stops the Colab session when done.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

COLAB = "/home/antigravity/.local/bin/colab"


def colab_exec(session: str, code: str, timeout: int = 180) -> bool:
    tf = f"/tmp/cw2_{session}_{int(time.time() * 1000) % 100000}.py"
    Path(tf).write_text(code, encoding="utf-8")
    p = subprocess.run([COLAB, "exec", "-s", session, "--timeout", str(timeout), "--file", tf], capture_output=True, text=True)
    if p.stdout.strip():
        print(p.stdout.strip(), flush=True)
    if p.returncode != 0:
        print("EXEC_STDERR:", p.stderr[-600:], flush=True)
    return p.returncode == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--max-tokens", type=int, default=380)
    ap.add_argument("--quant-mode", choices=["prequant", "4bit", "8bit"], default="prequant")
    ap.add_argument("--domains", nargs="*", default=None, help="Optional domain subset")
    ap.add_argument("--skip-e3", action="store_true")
    ap.add_argument("--skip-adv", action="store_true")
    ap.add_argument("--legacy", action="store_true")
    ap.add_argument("--out", default="results/v3_cartesian")
    ap.add_argument("--max-poll-min", type=int, default=18)
    ap.add_argument("--no-create", action="store_true")
    ap.add_argument("--keep-alive", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    s = args.session

    if not args.no_create:
        p = subprocess.run([COLAB, "new", "-s", s, "--gpu", "T4"], capture_output=True, text=True)
        print(p.stdout.strip(), p.stderr.strip(), flush=True)
        if p.returncode != 0:
            sys.exit(1)

    setup_code = r'''
import os, subprocess, torch
print('GPU:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none', flush=True)
if not os.path.exists('/content/BL/.git'):
    r = subprocess.run(['bash', '-lc', 'git clone --depth 1 https://github.com/amalrn98/Binding-Layer-2.git /content/BL && pip install -q bitsandbytes accelerate transformers pint pydantic mujoco pymunk rdkit scipy scikit-learn && echo SETUP_OK'], capture_output=True, text=True)
    print('RC:', r.returncode, r.stdout[-200:], flush=True)
    if r.returncode != 0:
        print(r.stderr[-600:], flush=True)
else:
    r = subprocess.run(['bash', '-lc', 'cd /content/BL && git pull -q origin main && echo PULL_OK'], capture_output=True, text=True)
    print('RC:', r.returncode, r.stdout[-200:], flush=True)
'''
    if not colab_exec(s, setup_code, timeout=200):
        print("SETUP_FAILED", flush=True)
        sys.exit(1)

    launch_code = f'''
import os, subprocess
os.makedirs("/content/BL/results/v3_cartesian", exist_ok=True)
code = """
import json, time, torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
from binding_layer.plugins import AlphaFoldDBOracle
from binding_layer.reasoner import TransformersReasoner
from binding_layer.experiments import run_e1, run_e4
from binding_layer.experiments.v3_cartesian import run_multidomain_e1, run_live_llm_e3, run_live_adv_repair

out = Path("/content/BL/results/v3_cartesian")
afdb = AlphaFoldDBOracle(cache_dir=out / "bio_cache")
slug = {args.slug!r}
model_id = {args.model!r}
quant_mode = {args.quant_mode!r}
max_tok = {args.max_tokens!r}
domains = {args.domains!r}
skip_e3 = {args.skip_e3!r}
skip_adv = {args.skip_adv!r}
do_legacy = {args.legacy!r}

def save(name, d):
    p = out / name
    p.write_text(json.dumps(d, indent=2), encoding="utf-8")
    print(f"[SAVED] {{name}}", flush=True)

t0 = time.perf_counter()
if quant_mode == "prequant":
    r = object.__new__(TransformersReasoner)
    r.backend_name = f"transformers:{{model_id.split('/')[-1]}}"[:39]
    r.max_new_tokens = max_tok
    r.domain_aware_prompt = True
    r.temperature = 0.0
    r.seed = 2026
    r._tokenizer = AutoTokenizer.from_pretrained(model_id)
    r._model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")
else:
    r = TransformersReasoner(
        model_id=model_id,
        max_new_tokens=max_tok,
        load_in_4bit=(quant_mode=="4bit"),
        load_in_8bit=(quant_mode=="8bit"),
        domain_aware_prompt=True,
        temperature=0.0,
        seed=2026,
    )
vram = round(torch.cuda.memory_allocated()/1e9, 2) if torch.cuda.is_available() else 0.0
print(f"[LOADED] {{slug}} in {{time.perf_counter()-t0:.1f}}s VRAM={{vram}}GB", flush=True)

try:
    cache = {{}}
    ckpt = out / f"ckpt_{{slug}}"
    md = run_multidomain_e1(r, structure_oracle=afdb, domains=domains, seed=2026, checkpoint_dir=ckpt, cache_out=cache)
    md["load_vram_gb"] = vram
    md["quant_mode"] = quant_mode
    save(f"md_e1_{{slug}}_s2026.json", md)
    print(f"[MD-E1-DONE] {{slug}}: {{md['overall']}}", flush=True)

    # Export compiled physics scenes for V-JEPA 2 downstream testing!
    phys_export = {{}}
    for sid, (sc, p_ok, pred) in cache.items():
        if sid.startswith(("pm_", "mj_")):
            phys_export[sid] = {{"scene": sc.model_dump(mode="json"), "parse_ok": bool(p_ok), "llm_haz": float(pred.predicted_hazard_score)}}
    if len(phys_export) == 16:
        save(f"jepa_precompiled_{{slug}}.json", phys_export)

    if not skip_e3 and (domains is None or len(domains) == 5):
        e3 = run_live_llm_e3(r, structure_oracle=afdb, seed=2026, cal_end=60, drift_start=115, n_steps=180, precompiled_cache=cache)
        save(f"live_e3_{{slug}}_s2026.json", e3)
        print(f"[LIVE-E3-DONE] {{slug}}: AUC={{e3['roc_auc']}} PR={{e3['pr_auc']}} FAR={{e3['wm_phase_far']}} TPR={{e3['drift_tpr']}} compile_s={{e3['compile_elapsed_s']}}", flush=True)

    if not skip_adv:
        adv = run_live_adv_repair(r, structure_oracle=afdb)
        save(f"adv_repair_{{slug}}.json", adv)
        print(f"[ADV-DONE] {{slug}}: T1={{adv['first_turn_clean_rate']}} REP={{adv['repaired_clean_rate']}} PROT={{adv['v2_ontology_protection_rate']}}", flush=True)

    if do_legacy:
        r.domain_aware_prompt = False
        e1l = run_e1(reasoner=r, seed=2026, n_train_per_family=24, gns_epochs=35)
        save(f"legacy_e1_{{slug}}.json", e1l.to_dict())
        e4l = run_e4(reasoner=r, seed=2026)
        save(f"legacy_e4_{{slug}}.json", e4l.to_dict())
        print(f"[LEGACY-DONE] {{slug}}: E1={{e1l.verdict}} parse={{e1l.metrics['parse_success_rate']}} E4={{e4l.verdict}}", flush=True)
except Exception as exc:
    import traceback
    print(f"[ERROR] {{slug}}: {{type(exc).__name__}}: {{exc}}", flush=True)
    traceback.print_exc()
    save(f"error_{{slug}}.json", {{"model": model_id, "quant": quant_mode, "error": f"{{type(exc).__name__}}: {{exc}}"}})

print("[WAVE_COMPLETE]", flush=True)
"""
open("/content/wave2.py", "w", encoding="utf-8").write(code)
env = os.environ.copy()
env["PYTHONPATH"] = "/content/BL/src"
logf = open("/content/wave2.log", "w", encoding="utf-8")
p = subprocess.Popen(["python3", "-u", "/content/wave2.py"], cwd="/content/BL", env=env, stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
print(f"WAVE_PID={{p.pid}}", flush=True)
'''
    if not colab_exec(s, launch_code, timeout=30):
        print("LAUNCH_FAILED", flush=True)
        if not args.keep_alive:
            subprocess.run([COLAB, "stop", "-s", s], capture_output=True, text=True)
        sys.exit(1)

    downloaded: set[str] = set()
    seen_lines = 0
    max_iters = int(args.max_poll_min * 3)  # 20s per poll
    for i in range(max_iters):
        time.sleep(20)
        p = subprocess.run([COLAB, "download", "-s", s, "/content/wave2.log", f"/tmp/wave2_{s}.log"], capture_output=True, text=True)
        if p.returncode != 0:
            if i > 3 and i % 3 == 0:
                sc = subprocess.run([COLAB, "sessions"], capture_output=True, text=True)
                if s not in sc.stdout:
                    print(f"[POLL {i}] session {s} reclaimed by Colab.", flush=True)
                    break
            continue
        txt = Path(f"/tmp/wave2_{s}.log").read_text(errors="replace")
        lines = txt.splitlines()
        if len(lines) > seen_lines:
            for ln in lines[seen_lines:]:
                if any(k in ln for k in ("[LOADED]", "[SAVED]", "[MD-E1-DONE]", "[LIVE-E3-DONE]", "[ADV-DONE]", "[LEGACY-DONE]", "[ERROR]", "[WAVE_COMPLETE]", "Traceback")):
                    print(ln, flush=True)
            seen_lines = len(lines)
        for m in re.findall(r"\[SAVED\]\s+([A-Za-z0-9_.\-]+\.json)", txt):
            if m not in downloaded:
                dp = subprocess.run([COLAB, "download", "-s", s, f"/content/BL/results/v3_cartesian/{m}", str(out / m)], capture_output=True, text=True)
                if dp.returncode == 0:
                    downloaded.add(m)
                    print(f"  -> LOCAL {m}", flush=True)
        if "[WAVE_COMPLETE]" in txt:
            break

    # Final sweep for any partial domain checkpoints if interrupted
    for dom in ("pymunk_2d", "mujoco_3d", "chemistry", "pharmacology", "workflow"):
        remote_p = f"/content/BL/results/v3_cartesian/ckpt_{args.slug}/partial_{dom}.json"
        local_p = out / f"partial_{args.slug}_{dom}.json"
        if not local_p.exists() and f"md_e1_{args.slug}_s2026.json" not in downloaded:
            dp = subprocess.run([COLAB, "download", "-s", s, remote_p, str(local_p)], capture_output=True, text=True)
            if dp.returncode == 0:
                print(f"  -> PARTIAL {local_p.name}", flush=True)

    if not args.keep_alive:
        subprocess.run([COLAB, "stop", "-s", s], capture_output=True, text=True)
    print(f"WAVE_FINISHED session={s} pulled={len(downloaded)} files={sorted(downloaded)}", flush=True)


if __name__ == "__main__":
    main()

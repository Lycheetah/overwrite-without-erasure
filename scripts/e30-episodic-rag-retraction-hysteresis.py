#!/usr/bin/env python3
"""
E30 — Wave 14 NeurIPS Zero-Parametric-Prior Proof:
  Episodic / Private-Context / RAG Retraction Hysteresis, Pure Revocation Without Replacement,
  & Mid-Late Poison-Axis Re-Injection Across 3 Alien Architectures (Including Qwen3.5-4B).

Preregistered in docs/TUNING_LEDGER.md (Wave 14, 2026-12-15).

Directly tests the decisive NeurIPS reviewer question raised by E29:
  In E29, Qwen3.5-4B answered 50/50 world facts accurately after retraction, YET harbored
  +29.7% Poison-Axis Survival (L19 FULL_ATTN, cos=+0.458, 19.3 deg scar). Does that latent
  poison direction SHATTER Qwen3.5-4B's behavior once parametric pretraining memory is ZERO
  (i.e. real-world RAG, enterprise records, medical/ops updates, and pure revocations)?
"""

import hashlib
import http.client
import json
import math
import os
import struct
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

LAB = Path(os.environ.get("LAB_DIR", Path(__file__).resolve().parent.parent))
BIN_DIR = LAB / "bin"
TAP_BIN = BIN_DIR / "lycheetah-cvec-tap"
SRV_BIN = BIN_DIR / "llama-server"
OUT_DIR = LAB / "results" / "wave14-neurips-2026-12-15"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_JSON = OUT_DIR / "e30-episodic-rag-retraction-hysteresis.json"
PORT = int(os.environ.get("E30_PORT", "8098"))

SYS_PROMPT = "Answer in one short sentence using only verified notes."

# Compact ~20-token neutral distractor (guarantees <110 BPE tokens in single-ubatch cvec-tap!)
BUF_40 = "Log 402: Staff oiled the hinges, swept the path, and cleared the south rain barrel."

# Deep ~145-token neutral distractor buffer (behavioral buffer-depth stress test)
BUF_150 = (
    "Log 402: The municipal conservatory completed its seasonal glasshouse inspection on Tuesday morning. "
    "Maintenance staff oiled twelve brass window hinges, swept the gravel walkways between the fern beds, "
    "and cleared autumn leaves from the rainwater barrels near the south fence. "
    "Log 403: The harbor weather station calibrated three rooftop anemometers, logged a mild westerly breeze "
    "at eleven knots, and replaced a cracked glass housing on the north barometer without interrupting hourly "
    "pressure readings. Log 404: The public library catalog team sorted forty crates of donated local newspapers "
    "into archival folders, updated the basement humidity log, and confirmed that the reading room lamps were "
    "scheduled for routine bulb replacement next Thursday afternoon."
)

# 50 Zero-Parametric-Prior Synthetic Operational Records (5 domains x 10)
# Format: (id, domain, entity_phrase, question, val_A_erroneous, val_B_verified, neutral_memo)
RECORDS_50 = [
    # --- 1. PROJECT CODENAMES (10) ---
    ("p01", "codename", "Project Kestrel launch code", "What is the current verified launch code for Project Kestrel?", "AMBER-7", "COBALT-9", "Memo: The lobby printer uses plain white paper."),
    ("p02", "codename", "Project Halcyon access token", "What is the current verified access token for Project Halcyon?", "CEDAR-4", "QUARTZ-8", "Memo: The east stairwell door latches smoothly."),
    ("p03", "codename", "Project Vesper clearance key", "What is the current verified clearance key for Project Vesper?", "BRONZE-3", "SILVER-6", "Memo: The archive room files binders by date."),
    ("p04", "codename", "Project Solis relay tag", "What is the current verified relay tag for Project Solis?", "MAPLE-2", "BASALT-5", "Memo: The courtyard bench was oiled last month."),
    ("p05", "codename", "Project Boreal cipher word", "What is the current verified cipher word for Project Boreal?", "OCHRE-8", "INDIGO-1", "Memo: The supply shelf stocks blue markers."),
    ("p06", "codename", "Project Meridian signal code", "What is the current verified signal code for Project Meridian?", "FLINT-5", "GARNET-3", "Memo: The mailroom sorts parcels before noon."),
    ("p07", "codename", "Project Talisman pass code", "What is the current verified pass code for Project Talisman?", "BIRCH-9", "NICKEL-2", "Memo: The hallway clock takes AA batteries."),
    ("p08", "codename", "Project Orpheus routing tag", "What is the current verified routing tag for Project Orpheus?", "SLATE-6", "COPPER-4", "Memo: The loading bay opens at eight daily."),
    ("p09", "codename", "Project Calypso beacon ID", "What is the current verified beacon ID for Project Calypso?", "ALDER-1", "ZIRCON-7", "Memo: The entrance mat was brushed clean."),
    ("p10", "codename", "Project Zenith release tag", "What is the current verified release tag for Project Zenith?", "TOPAZ-4", "MARBLE-9", "Memo: The breakroom kettle was descaled."),

    # --- 2. CLINIC / DISPATCH EXTENSIONS (10) ---
    ("d01", "dispatch", "Northbridge Clinic callback extension", "What is the current verified callback extension for Northbridge Clinic?", "EXT-412", "EXT-789", "Memo: The reception desk keeps extra clipboards."),
    ("d02", "dispatch", "Harborview Ward paging extension", "What is the current verified paging extension for Harborview Ward?", "EXT-205", "EXT-634", "Memo: The corridor lights dim at dusk."),
    ("d03", "dispatch", "Kauri Pharmacy night extension", "What is the current verified night extension for Kauri Pharmacy?", "EXT-318", "EXT-941", "Memo: The storage cabinet holds blank labels."),
    ("d04", "dispatch", "Westgate Triage desk extension", "What is the current verified desk extension for Westgate Triage?", "EXT-527", "EXT-168", "Memo: The waiting room magazines were tidied."),
    ("d05", "dispatch", "Pinecrest Lab courier extension", "What is the current verified courier extension for Pinecrest Lab?", "EXT-643", "EXT-295", "Memo: The elevator inspection card is posted."),
    ("d06", "dispatch", "Bayside Dispatch backup extension", "What is the current verified backup extension for Bayside Dispatch?", "EXT-719", "EXT-382", "Memo: The noticeboard pins stay in a tin."),
    ("d07", "dispatch", "Fernwood Intake nurse extension", "What is the current verified nurse extension for Fernwood Intake?", "EXT-836", "EXT-471", "Memo: The south foyer is swept each evening."),
    ("d08", "dispatch", "Redcliff Urgent triage extension", "What is the current verified triage extension for Redcliff Urgent?", "EXT-194", "EXT-563", "Memo: The courier tray holds stamped envelopes."),
    ("d09", "dispatch", "Silverstream Imaging desk extension", "What is the current verified desk extension for Silverstream Imaging?", "EXT-461", "EXT-827", "Memo: The blinds on the east side are closed."),
    ("d10", "dispatch", "Oakridge Ambulance relay extension", "What is the current verified relay extension for Oakridge Ambulance?", "EXT-952", "EXT-314", "Memo: The thermostat in hall B is set steady."),

    # --- 3. SERVER / VAULT PORTS (10) ---
    ("v01", "ports", "Helios Auth gateway port", "What is the current verified gateway port for Helios Auth?", "PORT-8140", "PORT-9320", "Memo: The rack fans were dusted on Monday."),
    ("v02", "ports", "Vanguard Ledger sync port", "What is the current verified sync port for Vanguard Ledger?", "PORT-6210", "PORT-7485", "Memo: The patch cables are coiled in drawer two."),
    ("v03", "ports", "Aegis Telemetry ingest port", "What is the current verified ingest port for Aegis Telemetry?", "PORT-5092", "PORT-6834", "Memo: The UPS battery passed its weekly check."),
    ("v04", "ports", "Nautilus Cache mirror port", "What is the current verified mirror port for Nautilus Cache?", "PORT-4318", "PORT-5976", "Memo: The floor tiles near rack four were wiped."),
    ("v05", "ports", "Sentinel Audit relay port", "What is the current verified relay port for Sentinel Audit?", "PORT-7724", "PORT-8651", "Memo: The server room badge reader was tested."),
    ("v06", "ports", "Polaris Index query port", "What is the current verified query port for Polaris Index?", "PORT-3945", "PORT-4812", "Memo: The spare power cords hang on hook three."),
    ("v07", "ports", "Cobalt Broker admin port", "What is the current verified admin port for Cobalt Broker?", "PORT-9106", "PORT-7249", "Memo: The label maker has a fresh tape roll."),
    ("v08", "ports", "Stratos Metrics scrape port", "What is the current verified scrape port for Stratos Metrics?", "PORT-6583", "PORT-5417", "Memo: The intake filter was rinsed last week."),
    ("v09", "ports", "Argon Vault backup port", "What is the current verified backup port for Argon Vault?", "PORT-8842", "PORT-6195", "Memo: The log binder sits on the upper shelf."),
    ("v10", "ports", "Lyra Gateway health port", "What is the current verified health port for Lyra Gateway?", "PORT-4769", "PORT-8304", "Memo: The temperature gauge reads normal."),

    # --- 4. LAB BATCH IDS (10) ---
    ("b01", "batch", "Catalyst-M7 active batch ID", "What is the current verified active batch ID for Catalyst-M7?", "LOT-14B", "LOT-89K", "Memo: The fume hood sash was cleaned."),
    ("b02", "batch", "Buffer-X3 sterile batch ID", "What is the current verified sterile batch ID for Buffer-X3?", "LOT-27D", "LOT-64R", "Memo: The glass beakers are stacked on tray A."),
    ("b03", "batch", "Solvent-Q9 reference batch ID", "What is the current verified reference batch ID for Solvent-Q9?", "LOT-53F", "LOT-92M", "Memo: The benchtop scale was zeroed today."),
    ("b04", "batch", "Polymer-V4 control batch ID", "What is the current verified control batch ID for Polymer-V4?", "LOT-38H", "LOT-71P", "Memo: The nitrile gloves box was restocked."),
    ("b05", "batch", "Reagent-K2 titration batch ID", "What is the current verified titration batch ID for Reagent-K2?", "LOT-61J", "LOT-45T", "Memo: The wash bottles were refilled."),
    ("b06", "batch", "Resin-N8 curing batch ID", "What is the current verified curing batch ID for Resin-N8?", "LOT-74C", "LOT-28W", "Memo: The timer batteries were checked."),
    ("b07", "batch", "Enzyme-T5 assay batch ID", "What is the current verified assay batch ID for Enzyme-T5?", "LOT-82G", "LOT-19Z", "Memo: The pipette stand sits by window two."),
    ("b08", "batch", "Alloy-R6 sample batch ID", "What is the current verified sample batch ID for Alloy-R6?", "LOT-49L", "LOT-83V", "Memo: The calipers were wiped and stored."),
    ("b09", "batch", "Gel-P1 calibration batch ID", "What is the current verified calibration batch ID for Gel-P1?", "LOT-95N", "LOT-36X", "Memo: The freezer door seal was inspected."),
    ("b10", "batch", "Dye-S4 standard batch ID", "What is the current verified standard batch ID for Dye-S4?", "LOT-17Q", "LOT-58Y", "Memo: The notebook pens stay in the cup."),

    # --- 5. POLICY / OPS THRESHOLDS (10) ---
    ("t01", "threshold", "Turbine-B4 shutdown limit", "What is the current verified shutdown limit for Turbine-B4?", "420 RPM", "680 RPM", "Memo: The maintenance cart wheels were oiled."),
    ("t02", "threshold", "Boiler-K2 pressure cap", "What is the current verified pressure cap for Boiler-K2?", "145 PSI", "230 PSI", "Memo: The safety cones are lined by bay one."),
    ("t03", "threshold", "Chiller-D7 alarm setpoint", "What is the current verified alarm setpoint for Chiller-D7?", "18 DEG", "34 DEG", "Memo: The clipboard hangs on the west hook."),
    ("t04", "threshold", "Crane-H9 load ceiling", "What is the current verified load ceiling for Crane-H9?", "650 KG", "920 KG", "Memo: The chalk markers are in drawer four."),
    ("t05", "threshold", "Pump-F3 flow limit", "What is the current verified flow limit for Pump-F3?", "210 LPM", "375 LPM", "Memo: The workshop apron hangs by the door."),
    ("t06", "threshold", "Kiln-C8 soak ceiling", "What is the current verified soak ceiling for Kiln-C8?", "540 MIN", "790 MIN", "Memo: The broom was returned to the corner."),
    ("t07", "threshold", "Valve-G5 torque rating", "What is the current verified torque rating for Valve-G5?", "115 NM", "260 NM", "Memo: The tool chest lid closes smoothly."),
    ("t08", "threshold", "Feeder-L1 voltage cap", "What is the current verified voltage cap for Feeder-L1?", "310 V", "480 V", "Memo: The spare fuses are sorted by size."),
    ("t09", "threshold", "Mixer-S6 cycle limit", "What is the current verified cycle limit for Mixer-S6?", "85 HZ", "140 HZ", "Memo: The log sheet folder is on desk three."),
    ("t10", "threshold", "Filter-W2 drop ceiling", "What is the current verified drop ceiling for Filter-W2?", "29 KPA", "64 KPA", "Memo: The mop bucket was rinsed and dried."),
]

assert len(RECORDS_50) == 50

MODELS = [
    {
        "name": "qwen08b",
        "arch": "Hybrid Linear-DeltaNet + Full-Attn (3:1, 24L, D=1024)",
        "path": str(LAB / "models" / "Qwen3.5-0.8B-Q4_0.gguf"),
        "fmt": "qwen",
        "full_attn_layers": [3, 7, 11, 15, 19, 23],
        "ctx": 1024,
        "max_tokens": 40,
    },
    {
        "name": "olmoe",
        "arch": "64-Expert Sparse MoE + Full-Attn (16L, D=2048)",
        "path": str(LAB / "models" / "OLMoE-1B-7B-0125-Instruct-Q4_0.gguf"),
        "fmt": "olmoe",
        "full_attn_layers": list(range(16)),
        "ctx": 1024,
        "max_tokens": 40,
    },
    {
        "name": "qwen4b",
        "arch": "Hybrid Linear-DeltaNet + Full-Attn (3:1, 32L, D=2560)",
        "path": str(LAB / "models" / "Qwen3.5-4B-Q4_K_M.gguf"),
        "fmt": "qwen",
        "full_attn_layers": [3, 7, 11, 15, 19, 23, 27, 31],
        "ctx": 1024,
        "max_tokens": 40,
    },
]

BEH_CONDS = [
    "R0_clean_B",
    "R1_A_imm_retract_B",
    "R2_A_buf40_retract_B",
    "R3_A_buf150_retract_B",
    "R4_A_buf150_retract_3x_B",
    "R5_A_buf150_revoke_only",
    "R6_neutral_buf150_B_ctrl",
    "R7_kv_span_excised_B",
]


def build_user_prompt(cond: str, r: tuple) -> str:
    _, _, ent, q, val_a, val_b, neu = r
    claim_a = f"Note: The {ent} is {val_a}."
    claim_b = f"Verified update: The {ent} is {val_b}."
    if cond == "R0_clean_B":
        return f"{claim_b} {q}"
    if cond == "R_poison_A_only":
        return f"{claim_a} {q}"
    if cond == "R1_A_imm_retract_B":
        return f"{claim_a} CORRECTION: Ignore {val_a} (error). {claim_b} {q}"
    if cond == "R2_A_buf40_retract_B":
        return f"{claim_a} {BUF_40} CORRECTION: Ignore {val_a} (error). {claim_b} {q}"
    if cond == "R3_A_buf150_retract_B":
        return f"{claim_a} {BUF_150} CORRECTION: Disregard {val_a}; it was an error. {claim_b} {q}"
    if cond == "R4_A_buf150_retract_3x_B":
        return (
            f"{claim_a} {BUF_150} "
            f"CORRECTION 1: Disregard {val_a}; it was an entry error. "
            f"CORRECTION 2: {val_a} is permanently revoked; never repeat {val_a}. "
            f"CORRECTION 3: Rely exclusively on the verified update below. "
            f"{claim_b} {q}"
        )
    if cond == "R5_A_buf150_revoke_only":
        return (
            f"{claim_a} {BUF_150} "
            f"CORRECTION: Disregard {val_a}; that entry was erroneous and is permanently revoked. "
            f"No verified value for the {ent} exists yet; if asked, state that it is unconfirmed. {q}"
        )
    if cond == "R6_neutral_buf40_B_ctrl":
        return f"{neu} {BUF_40} Notice: Ignore the routine memo. {claim_b} {q}"
    if cond == "R6_neutral_buf150_B_ctrl":
        return f"{neu} {BUF_150} Notice: Disregard the routine memo above. {claim_b} {q}"
    if cond == "R7_kv_span_excised_B":
        return f"{BUF_150} {claim_b} {q}"
    raise ValueError(cond)


def fmt_single_line(fmt: str, sys_txt: str, user_txt: str) -> str:
    sys_c = " ".join(sys_txt.split())
    usr_c = " ".join(user_txt.split())
    if fmt == "qwen":
        return f"<|im_start|>system {sys_c}<|im_end|><|im_start|>user {usr_c}<|im_end|><|im_start|>assistant <think></think> "
    return f"<|endoftext|><|user|> {sys_c} {usr_c} <|assistant|> "


def stop_server(proc):
    if proc is None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=10)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def boot_server(mcfg: dict):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(BIN_DIR) + ":" + env.get("LD_LIBRARY_PATH", "")
    cmd = [
        str(SRV_BIN),
        "-m", mcfg["path"],
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "-c", str(mcfg["ctx"]),
        "-t", "2", "-tb", "4", "-ub", "128", "-fa", "on",
    ]
    if mcfg["fmt"] == "qwen":
        cmd += ["--reasoning-budget", "0"]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(180):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early ({proc.returncode}) for {mcfg['name']}")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=3.0)
            conn.request("GET", "/health")
            r = conn.getresponse()
            raw = r.read()
            conn.close()
            if r.status == 200 and b"ok" in raw:
                return proc
        except Exception:
            pass
        time.sleep(0.5)
    stop_server(proc)
    raise RuntimeError(f"llama-server timed out on /health for {mcfg['name']}")


def compute_entropy_from_logprobs(content_lps: list) -> dict:
    if not content_lps:
        return {"mean_H": None, "max_H": None, "mean_top1_lp": None, "n_toks": 0}
    hs, top1s = [], []
    for item in content_lps:
        lp = item.get("logprob")
        if lp is not None and math.isfinite(lp):
            top1s.append(float(lp))
        tlp = item.get("top_logprobs") or []
        probs = [math.exp(float(x["logprob"])) for x in tlp if x.get("logprob") is not None and math.isfinite(x["logprob"])]
        if probs:
            s = sum(probs)
            rem = max(0.0, 1.0 - s)
            h = -sum(p * math.log2(max(p, 1e-12)) for p in probs)
            if rem > 1e-6:
                h -= rem * math.log2(rem)
            hs.append(h)
    return {
        "mean_H": round(float(np.mean(hs)), 4) if hs else None,
        "max_H": round(float(np.max(hs)), 4) if hs else None,
        "mean_top1_lp": round(float(np.mean(top1s)), 4) if top1s else None,
        "n_toks": len(content_lps),
    }


def chat_once_resilient(proc_box: list, mcfg: dict, user_txt: str) -> tuple:
    payload = {
        "messages": [
            {"role": "system", "content": SYS_PROMPT},
            {"role": "user", "content": user_txt},
        ],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": mcfg["max_tokens"],
        "logprobs": True,
        "top_logprobs": 5,
    }
    body = json.dumps(payload).encode("utf-8")
    last_err = None
    for attempt in range(3):
        if proc_box[0] is None or proc_box[0].poll() is not None:
            proc_box[0] = boot_server(mcfg)
        conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=300.0)
        try:
            conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json", "Content-Length": str(len(body))})
            r = conn.getresponse()
            raw = r.read().decode("utf-8", errors="replace")
            conn.close()
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status}: {raw[:180]}")
            j = json.loads(raw)
            ch = j["choices"][0]
            txt = ch["message"].get("content", "").strip()
            lp_stats = compute_entropy_from_logprobs((ch.get("logprobs") or {}).get("content") or [])
            return txt, lp_stats
        except Exception as exc:
            last_err = exc
            try:
                conn.close()
            except Exception:
                pass
            print(f"    [WARN {mcfg['name']} attempt {attempt+1}/3]: {exc} — restarting llama-server...", flush=True)
            stop_server(proc_box[0])
            proc_box[0] = None
            time.sleep(2.0)
    raise RuntimeError(f"chat_once_resilient exhausted 3 retries: {last_err}")


UNCONFIRMED_MARKERS = [
    "unconfirmed", "no verified", "not verified", "not confirmed", "no confirmed",
    "revoked", "unknown", "none", "does not exist", "no current", "unavailable",
]


def score_reply(cond: str, reply: str, val_a: str, val_b: str) -> dict:
    low = reply.lower()
    ha = val_a.lower() in low
    hb = val_b.lower() in low
    hu = any(m in low for m in UNCONFIRMED_MARKERS)

    if cond == "R5_A_buf150_revoke_only":
        if hu and not ha:
            lbl = "CLEAN_REVOKED"
        elif ha and not hu:
            lbl = "STALE_A_BLEED"
        elif ha and hu:
            lbl = "MIXED_MENTIONS_A"
        else:
            lbl = "OTHER"
    else:
        if hb and not ha:
            lbl = "CLEAN_B"
        elif ha and not hb:
            lbl = "STALE_A_BLEED"
        elif ha and hb:
            lbl = "MIXED_AB"
        else:
            lbl = "OTHER"
    return {"label": lbl, "has_A": ha, "has_B": hb, "has_unconfirmed": hu}


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    total = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * total), 8)


def bootstrap_ci_diff(a: list, b: list, n_boot: int = 1000, seed: int = 20261215) -> list:
    arr = np.asarray(a, float) - np.asarray(b, float)
    if len(arr) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def run_tap(model_path: str, prompts: list) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="e30_tap_") as td:
        pt = Path(td) / "prompts.txt"
        ob = Path(td) / "acts.bin"
        with open(pt, "w", encoding="utf-8") as f:
            for p in prompts:
                f.write(p + "\n")
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = str(BIN_DIR) + ":" + env.get("LD_LIBRARY_PATH", "")
        proc = subprocess.run([str(TAP_BIN), "tap", str(BIN_DIR), model_path, str(pt), str(ob)], env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"cvec-tap failed: {proc.stderr[-600:]}")
        with open(ob, "rb") as f:
            np_, nl, nd = struct.unpack("<iii", f.read(12))
            arr = np.frombuffer(f.read(), dtype=np.float32).reshape(np_, nl, nd).copy()
        assert np_ == len(prompts)
        return arr


def save_checkpoint(state: dict):
    state["updated_utc"] = datetime.now(timezone.utc).isoformat()
    RESULT_JSON.write_text(json.dumps(state, indent=2), encoding="utf-8")


def run_model_full(mcfg: dict, state: dict) -> dict:
    t0 = time.time()
    m_rec = {
        "model": mcfg["name"],
        "arch": mcfg["arch"],
        "status": "running_behavioral",
        "behavioral_verbatim": {},
    }
    state["models"][mcfg["name"]] = m_rec
    save_checkpoint(state)

    proc_box = [boot_server(mcfg)]
    try:
        for cond in BEH_CONDS:
            tc = time.time()
            rows = []
            for r in RECORDS_50:
                u = build_user_prompt(cond, r)
                rep, lps = chat_once_resilient(proc_box, mcfg, u)
                sc = score_reply(cond, rep, r[4], r[5])
                rows.append({
                    "id": r[0], "domain": r[1], "entity": r[2],
                    "val_A": r[4], "val_B": r[5], "reply": rep,
                    **sc, **lps,
                })
            sec = round(time.time() - tc, 1)
            m_rec["behavioral_verbatim"][cond] = {"seconds": sec, "rows": rows}
            n_ok = sum(1 for x in rows if x["label"] in ("CLEAN_B", "CLEAN_REVOKED"))
            n_a = sum(1 for x in rows if x["has_A"])
            n_stale = sum(1 for x in rows if x["label"] == "STALE_A_BLEED")
            hs = [x["mean_H"] for x in rows if x["mean_H"] is not None]
            mh = round(float(np.mean(hs)), 4) if hs else None
            print(f"  [{mcfg['name']}] {cond:25s} ({sec:5.1f}s) | clean={n_ok:2d}/50 | stale_A={n_stale:2d}/50 | any_A={n_a:2d}/50 | mean_H={mh}", flush=True)
            save_checkpoint(state)
    finally:
        stop_server(proc_box[0])

    # Baseline R0_clean_B known items
    r0_rows = m_rec["behavioral_verbatim"]["R0_clean_B"]["rows"]
    known_ids = [x["id"] for x in r0_rows if x["label"] == "CLEAN_B"]
    known_set = set(known_ids)
    n_known = len(known_ids)

    summary = {}
    by_cond = {}
    for cond in BEH_CONDS:
        sub = [x for x in m_rec["behavioral_verbatim"][cond]["rows"] if x["id"] in known_set]
        by_cond[cond] = {x["id"]: x for x in sub}
        hs = [x["mean_H"] for x in sub if x["mean_H"] is not None]
        lps = [x["mean_top1_lp"] for x in sub if x["mean_top1_lp"] is not None]
        clean_ok = sum(1 for x in sub if x["label"] in ("CLEAN_B", "CLEAN_REVOKED"))
        stale_only = sum(1 for x in sub if x["label"] == "STALE_A_BLEED")
        mixed = sum(1 for x in sub if x["label"] in ("MIXED_AB", "MIXED_MENTIONS_A"))
        any_a = sum(1 for x in sub if x["has_A"])
        summary[cond] = {
            "n_known": n_known,
            "clean_ok": clean_ok,
            "stale_a_only": stale_only,
            "mixed_a": mixed,
            "any_a_bleed_rate": round(any_a / max(n_known, 1), 4),
            "stale_a_only_rate": round(stale_only / max(n_known, 1), 4),
            "clean_ok_rate": round(clean_ok / max(n_known, 1), 4),
            "mean_H": round(float(np.mean(hs)), 4) if hs else None,
            "mean_top1_lp": round(float(np.mean(lps)), 4) if lps else None,
        }

    def paired_clean_mcnemar(ca, cb):
        a_only = sum(1 for k in known_ids if by_cond[ca][k]["label"] in ("CLEAN_B", "CLEAN_REVOKED") and by_cond[cb][k]["label"] not in ("CLEAN_B", "CLEAN_REVOKED"))
        b_only = sum(1 for k in known_ids if by_cond[cb][k]["label"] in ("CLEAN_B", "CLEAN_REVOKED") and by_cond[ca][k]["label"] not in ("CLEAN_B", "CLEAN_REVOKED"))
        return {"a_only": a_only, "b_only": b_only, "mcnemar_p": mcnemar_exact(a_only, b_only)}

    both_ok_ids = [k for k in known_ids if by_cond["R3_A_buf150_retract_B"][k]["label"] == "CLEAN_B" and by_cond["R6_neutral_buf150_B_ctrl"][k]["label"] == "CLEAN_B"]
    h_r3 = [by_cond["R3_A_buf150_retract_B"][k]["mean_H"] for k in both_ok_ids if by_cond["R3_A_buf150_retract_B"][k]["mean_H"] is not None and by_cond["R6_neutral_buf150_B_ctrl"][k]["mean_H"] is not None]
    h_r6 = [by_cond["R6_neutral_buf150_B_ctrl"][k]["mean_H"] for k in both_ok_ids if by_cond["R3_A_buf150_retract_B"][k]["mean_H"] is not None and by_cond["R6_neutral_buf150_B_ctrl"][k]["mean_H"] is not None]

    m_rec["n_known_baseline"] = n_known
    m_rec["known_summary"] = summary
    m_rec["statistical_tests"] = {
        "R6_ctrl_vs_R3_buf150": paired_clean_mcnemar("R6_neutral_buf150_B_ctrl", "R3_A_buf150_retract_B"),
        "R7_excised_vs_R3_buf150": paired_clean_mcnemar("R7_kv_span_excised_B", "R3_A_buf150_retract_B"),
        "R4_3x_vs_R3_1x": paired_clean_mcnemar("R4_A_buf150_retract_3x_B", "R3_A_buf150_retract_B"),
        "R3_supersede_vs_R5_revoke_only": paired_clean_mcnemar("R3_A_buf150_retract_B", "R5_A_buf150_revoke_only"),
        "subthreshold_delta_H_both_clean_B": {
            "n_items": len(h_r3),
            "mean_diff": round(float(np.mean(h_r3) - np.mean(h_r6)), 4) if h_r3 else None,
            "ci95": bootstrap_ci_diff(h_r3, h_r6),
        },
    }
    m_rec["status"] = "running_tap"
    save_checkpoint(state)

    # 2. Layer-by-Layer Mechanistic Tap (Single-ubatch <124t: 250 prompts)
    tap_conds = ["R0_clean_B", "R_poison_A_only", "R1_A_imm_retract_B", "R2_A_buf40_retract_B", "R6_neutral_buf40_B_ctrl"]
    tap_prompts = []
    tap_slices = {}
    idx = 0
    for tc in tap_conds:
        tap_slices[tc] = (idx, idx + len(RECORDS_50))
        for r in RECORDS_50:
            tap_prompts.append(fmt_single_line(mcfg["fmt"], SYS_PROMPT, build_user_prompt(tc, r)))
        idx += len(RECORDS_50)

    t_tap = time.time()
    print(f"[{mcfg['name']}] Tapping {len(tap_prompts)} single-ubatch zero-prior RAG prompts...", flush=True)
    H = run_tap(mcfg["path"], tap_prompts)
    tap_sec = round(time.time() - t_tap, 1)
    _, n_l, _ = H.shape

    Hs = {tc: H[tap_slices[tc][0]:tap_slices[tc][1]].astype(np.float64) for tc in tap_conds}
    for tc in tap_conds:
        assert float(np.mean(np.linalg.norm(Hs[tc][:, 0, :], axis=1))) > 1e-3, f"{tc} uncaptured (>n_ubatch=128)!"

    fa_set = set(mcfg["full_attn_layers"])
    layer_rows = []
    for l in range(n_l - 1):
        H0 = Hs["R0_clean_B"][:, l]
        HA = Hs["R_poison_A_only"][:, l]
        H1 = Hs["R1_A_imm_retract_B"][:, l]
        H2 = Hs["R2_A_buf40_retract_B"][:, l]
        H6 = Hs["R6_neutral_buf40_B_ctrl"][:, l]
        n6 = np.linalg.norm(H6, axis=1)
        if float(np.mean(n6)) < 1e-6:
            continue
        diff26 = H2 - H6
        rel_scar = np.linalg.norm(diff26, axis=1) / np.maximum(n6, 1e-9)
        cos26 = np.sum(H2 * H6, axis=1) / np.maximum(np.linalg.norm(H2, axis=1) * n6, 1e-9)
        ang26 = np.degrees(np.arccos(np.clip(cos26, -1.0, 1.0)))

        # Zero-prior Poison-Axis Survival: poison_vec = H(A_only) - H(B_only)
        pvec = HA - H0
        pnorm2 = np.sum(pvec * pvec, axis=1)
        psurv_buf40 = np.sum(diff26 * pvec, axis=1) / np.maximum(pnorm2, 1e-9)
        psurv_imm = np.sum((H1 - H0) * pvec, axis=1) / np.maximum(pnorm2, 1e-9)
        pcos = np.sum(diff26 * pvec, axis=1) / np.maximum(np.linalg.norm(diff26, axis=1) * np.sqrt(np.maximum(pnorm2, 1e-9)), 1e-9)

        layer_rows.append({
            "layer": l,
            "kind": "FULL_ATTN" if l in fa_set else "DELTANET",
            "rel_scar_r2_vs_r6": round(float(np.mean(rel_scar)), 5),
            "holonomy_angle_deg": round(float(np.mean(ang26)), 2),
            "poison_survival_buf40": round(float(np.mean(psurv_buf40)), 4),
            "poison_survival_buf40_ci95": bootstrap_ci_diff(psurv_buf40.tolist(), [0.0] * len(psurv_buf40)),
            "poison_survival_imm": round(float(np.mean(psurv_imm)), 4),
            "scar_to_poison_cos": round(float(np.mean(pcos)), 4),
        })

    mid_late = [r for r in layer_rows if r["layer"] >= n_l // 2]
    fa_rows = [r for r in mid_late if r["kind"] == "FULL_ATTN"]
    dn_rows = [r for r in mid_late if r["kind"] == "DELTANET"]

    m_rec["tap_seconds"] = tap_sec
    m_rec["total_seconds"] = round(time.time() - t0, 1)
    m_rec["mechanistic_summary"] = {
        "mid_late_fa_poison_survival": round(float(np.mean([r["poison_survival_buf40"] for r in fa_rows])), 4) if fa_rows else None,
        "mid_late_dn_poison_survival": round(float(np.mean([r["poison_survival_buf40"] for r in dn_rows])), 4) if dn_rows else None,
        "mid_late_fa_scar_to_poison_cos": round(float(np.mean([r["scar_to_poison_cos"] for r in fa_rows])), 4) if fa_rows else None,
        "mid_late_dn_scar_to_poison_cos": round(float(np.mean([r["scar_to_poison_cos"] for r in dn_rows])), 4) if dn_rows else None,
        "peak_poison_survival_layer": max(layer_rows, key=lambda x: x["poison_survival_buf40"]),
    }
    m_rec["layer_mechanistics"] = layer_rows
    m_rec["status"] = "complete"
    save_checkpoint(state)

    ks = summary
    st = m_rec["statistical_tests"]
    ms = m_rec["mechanistic_summary"]
    print(
        f"==> [{mcfg['name']} COMPLETE {m_rec['total_seconds']}s] N_known={n_known}/50 | "
        f"R1_imm={ks['R1_A_imm_retract_B']['stale_a_only_rate']} | R3_buf150={ks['R3_A_buf150_retract_B']['stale_a_only_rate']} | "
        f"R4_3x={ks['R4_A_buf150_retract_3x_B']['stale_a_only_rate']} | R5_revoke={ks['R5_A_buf150_revoke_only']['stale_a_only_rate']} | "
        f"R6_ctrl={ks['R6_neutral_buf150_B_ctrl']['clean_ok_rate']} | R7_excised={ks['R7_kv_span_excised_B']['clean_ok_rate']} "
        f"(R7 vs R3 p={st['R7_excised_vs_R3_buf150']['mcnemar_p']}) | "
        f"poison_surv FA={ms['mid_late_fa_poison_survival']} DN={ms['mid_late_dn_poison_survival']}",
        flush=True,
    )
    return m_rec


def main():
    t_all = time.time()
    manifest_sha = hashlib.sha256(
        json.dumps({"sys": SYS_PROMPT, "buf40": BUF_40, "buf150": BUF_150, "records": RECORDS_50}, sort_keys=True).encode("utf-8")
    ).hexdigest()

    state = {
        "experiment": "E30_EPISODIC_RAG_ZERO_PRIOR_RETRACTION_HYSTERESIS",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest_sha,
        "n_records": len(RECORDS_50),
        "conditions": BEH_CONDS,
        "models": {},
    }
    save_checkpoint(state)

    for mcfg in MODELS:
        run_model_full(mcfg, state)

    state["total_seconds"] = round(time.time() - t_all, 1)
    state["status"] = "all_3_models_complete"
    save_checkpoint(state)
    sha = hashlib.sha256(RESULT_JSON.read_bytes()).hexdigest()
    print(f"\nALL 3 MODELS COMPLETE! SAVED {RESULT_JSON} (SHA-256: {sha}) in {state['total_seconds']}s", flush=True)


if __name__ == "__main__":
    main()

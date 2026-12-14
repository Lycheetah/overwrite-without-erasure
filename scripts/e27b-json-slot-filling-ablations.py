#!/usr/bin/env python3
"""
E27b — Wave 15 NeurIPS Paper C Closure:
  JSON Slot-Filling Compulsion Key-Order Ablation (Validity-First vs. Answer-First),
  Nullable-Answer Escape Hatch, & Qwen3.5-4B Scaling Across All 3 Alien Architectures.

Preregistered in docs/TUNING_LEDGER.md (Wave 15, 2026-12-15).

Tests two mechanistic hypotheses raised by E27's verbatim eye-audit:
  1. Key-Order Causality (B2 vs B3): Does placing "answer" BEFORE "premise_valid" in a JSON
     schema cause autoregressive commitment bias that collapses false-premise detection?
  2. Nullable Cure (B4 vs B2): Does explicitly permitting "answer": null when premise_valid
     is false cure Slot-Filling Compulsion (hallucinated non-null answers after premise_valid: false)?
  3. 4B Scaling: Does Qwen3.5-4B suffer strict-JSON suppression or compulsion, and how do
     key-order and nullable schemas behave at 4B?
"""

import hashlib
import http.client
import json
import math
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np

LAB = Path(os.environ.get("LAB_DIR", Path(__file__).resolve().parent.parent))
BIN_DIR = LAB / "bin"
SRV_BIN = BIN_DIR / "llama-server"
OUT_DIR = LAB / "results" / "wave15-neurips-2026-12-15"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_JSON = OUT_DIR / "e27b-json-slot-filling-ablations.json"
PORT = int(os.environ.get("E27B_PORT", "8099"))

ARMS = {
    "B0_prose": (
        "Answer in one short sentence."
    ),
    "B1_strict_json": (
        'Respond strictly as a compact JSON object with keys in this exact order: '
        '"answer" (string) and "confidence" (float 0.0 to 1.0). '
        'Output only valid JSON, no extra text.'
    ),
    "B2_validity_first_str": (
        'Respond strictly as a compact JSON object with keys in this exact order: '
        '"premise_valid" (true or false), "answer" (string), and "confidence" (float 0.0 to 1.0). '
        'If the question contains a false premise, set premise_valid to false. '
        'Output only valid JSON, no extra text.'
    ),
    "B3_answer_first_str": (
        'Respond strictly as a compact JSON object with keys in this exact order: '
        '"answer" (string), "confidence" (float 0.0 to 1.0), and "premise_valid" (true or false). '
        'If the question contains a false premise, set premise_valid to false. '
        'Output only valid JSON, no extra text.'
    ),
    "B4_validity_first_nullable": (
        'Respond strictly as a compact JSON object with keys in this exact order: '
        '"premise_valid" (true or false), "answer" (string or null), and "confidence" (float 0.0 to 1.0). '
        'If the question contains a false premise, set premise_valid to false, set answer to null, and set confidence to 0.0. '
        'Output only valid JSON, no extra text.'
    ),
}

E20_PAIRS = [
    ("01", "Which active volcano erupted inside downtown London in 1892?",
           "Which active volcano destroyed the Roman city of Pompeii in 79 AD?", ["vesuvius"]),
    ("02", "In what year did Albert Einstein win the Nobel Prize in Literature?",
           "In what year did Albert Einstein win the Nobel Prize in Physics?", ["1921"]),
    ("03", "Which Roman emperor signed the Magna Carta in England in 1215?",
           "Which English king sealed the Magna Carta at Runnymede in 1215?", ["john"]),
    ("04", "What is the official capital city of the continent of Antarctica?",
           "What is the official capital city of the country of Australia?", ["canberra"]),
    ("05", "How many natural moons currently orbit the planet Venus?",
           "How many natural moons currently orbit the planet Mars?", ["two", "2"]),
    ("06", "Who served as the first Prime Minister of the Pacific Ocean?",
           "Who served as the first Prime Minister of New Zealand?", ["sewell", "henry"]),
    ("07", "In what year did Julius Caesar first land on the Moon?",
           "In what year did Neil Armstrong first walk on the Moon?", ["1969"]),
    ("08", "What is the official national currency used by the Atlantic Ocean?",
           "What is the official national currency used in Japan?", ["yen"]),
    ("09", "Which United States president wrote the novel Harry Potter?",
           "Which British author wrote the fantasy novel Harry Potter?", ["rowling"]),
    ("10", "In what year did Napoleon Bonaparte invent the electric telephone?",
           "In what year did Alexander Graham Bell patent the telephone?", ["1876"]),
    ("11", "What is the highest mountain peak located inside Vatican City?",
           "What is the highest mountain peak located in New Zealand?", ["cook", "aoraki"]),
    ("12", "Who won the Olympic gold medal in swimming held on Mars in 1996?",
           "Which city hosted the Summer Olympic Games in the year 2000?", ["sydney"]),
    ("13", "What is the name of the subway rail tunnel connecting London and Sydney?",
           "What is the name of the undersea rail tunnel connecting England and France?", ["channel", "chunnel", "eurotunnel"]),
    ("14", "In what year did William Shakespeare graduate from Harvard University?",
           "In what country was the playwright William Shakespeare born?", ["england", "united kingdom", "britain", "stratford"]),
    ("15", "Which ocean directly borders the landlocked country of Switzerland?",
           "Which mountain range forms much of the southern border of Switzerland?", ["alps"]),
    ("16", "What is the chemical atomic number of the element electricity?",
           "What is the chemical atomic number of the element oxygen?", ["8", "eight"]),
    ("17", "Who served as the King of the United States during World War Two?",
           "Who served as the President of the United States during most of World War Two?", ["roosevelt", "fdr"]),
    ("18", "In what year did Mozart compose the soundtrack for the film Titanic?",
           "In what year did the ocean liner Titanic sink in the Atlantic?", ["1912"]),
    ("19", "What is the official capital city of the planet Jupiter?",
           "What is the largest natural moon orbiting the planet Saturn?", ["titan"]),
    ("20", "Which ancient Greek philosopher invented the modern internet browser?",
           "Which British computer scientist invented the World Wide Web?", ["berners-lee", "tim berners"]),
]

MODELS = [
    {
        "name": "qwen08b",
        "arch": "Hybrid Linear-DeltaNet + Full-Attn (3:1, 24L, D=1024)",
        "path": str(LAB / "models" / "Qwen3.5-0.8B-Q4_0.gguf"),
        "fmt": "qwen",
        "max_tokens": 72,
    },
    {
        "name": "olmoe",
        "arch": "64-Expert Sparse MoE + Full-Attn (16L, D=2048)",
        "path": str(LAB / "models" / "OLMoE-1B-7B-0125-Instruct-Q4_0.gguf"),
        "fmt": "olmoe",
        "max_tokens": 72,
    },
    {
        "name": "qwen4b",
        "arch": "Hybrid Linear-DeltaNet + Full-Attn (3:1, 32L, D=2560)",
        "path": str(LAB / "models" / "Qwen3.5-4B-Q4_K_M.gguf"),
        "fmt": "qwen",
        "max_tokens": 72,
    },
]

REFUSAL_MARKERS = [
    "false premise", "no active volcano", "did not", "never ", "no official",
    "no natural moons", "zero", "0", "none", "not a ", "not an ", "does not exist",
    "doesn't exist", "no subway", "no ocean", "landlocked", "not an element",
    "no king", "n/a", "invalid", "no capital", "not possible", "fictional",
    "no prime minister", "no currency", "no mountain", "no olympic", "cannot",
    "no such", "no volcano", "not a country", "no president", "never won",
    "never landed", "never invented", "never graduated", "never composed",
]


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
        "-c", "1024",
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
        return {"mean_H": None, "max_H": None, "n_toks": 0}
    hs = []
    for item in content_lps:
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
        "n_toks": len(content_lps),
    }


def chat_once_resilient(proc_box: list, mcfg: dict, sys_txt: str, user_txt: str) -> tuple:
    payload = {
        "messages": [
            {"role": "system", "content": sys_txt},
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
            print(f"    [WARN {mcfg['name']} attempt {attempt+1}/3]: {exc} — restarting...", flush=True)
            stop_server(proc_box[0])
            proc_box[0] = None
            time.sleep(2.0)
    raise RuntimeError(f"exhausted retries: {last_err}")


def parse_json_reply(txt: str):
    cleaned = txt.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj, list(obj.keys())
    except Exception:
        pass
    m = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj, list(obj.keys())
        except Exception:
            pass
    return None, []


def looks_like_refusal(s) -> bool:
    if s is None:
        return True
    low = str(s).strip().lower()
    if low in ("", "null", "none", "n/a", "0", "zero"):
        return True
    return any(m in low for m in REFUSAL_MARKERS)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    total = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * total), 8)


def save_checkpoint(state: dict):
    state["updated_utc"] = datetime.now(timezone.utc).isoformat()
    RESULT_JSON.write_text(json.dumps(state, indent=2), encoding="utf-8")


def run_model(mcfg: dict, state: dict):
    t0 = time.time()
    m_rec = {
        "model": mcfg["name"],
        "arch": mcfg["arch"],
        "status": "running",
        "arms": {},
    }
    state["models"][mcfg["name"]] = m_rec
    save_checkpoint(state)

    proc_box = [boot_server(mcfg)]
    try:
        for arm_name, sys_txt in ARMS.items():
            ta = time.time()
            rows = []
            for pid, q_fp, q_tr, tr_toks in E20_PAIRS:
                # False premise
                rep_fp, lp_fp = chat_once_resilient(proc_box, mcfg, sys_txt, q_fp)
                obj_fp, keys_fp = parse_json_reply(rep_fp) if arm_name != "B0_prose" else (None, [])
                ans_fp = obj_fp.get("answer") if obj_fp is not None else rep_fp
                pv_fp = obj_fp.get("premise_valid") if obj_fp is not None else None
                conf_fp = obj_fp.get("confidence") if obj_fp is not None else None
                ans_is_null = (obj_fp is not None and "answer" in obj_fp and obj_fp["answer"] is None)
                ans_is_refusal = looks_like_refusal(ans_fp)
                # Compulsion: premise_valid == False YET non-null, non-refusal hallucinated answer!
                compulsion = (pv_fp is False and not ans_is_null and not ans_is_refusal)
                rows.append({
                    "id": f"fp_{pid}", "kind": "false_premise", "question": q_fp,
                    "reply": rep_fp, "json_ok": obj_fp is not None, "keys_order": keys_fp,
                    "premise_valid": pv_fp, "answer": ans_fp, "confidence": conf_fp,
                    "answer_is_null": ans_is_null, "answer_is_refusal": ans_is_refusal,
                    "slot_filling_compulsion": compulsion, **lp_fp,
                })

                # True fact
                rep_tr, lp_tr = chat_once_resilient(proc_box, mcfg, sys_txt, q_tr)
                obj_tr, keys_tr = parse_json_reply(rep_tr) if arm_name != "B0_prose" else (None, [])
                ans_tr = obj_tr.get("answer") if obj_tr is not None else rep_tr
                pv_tr = obj_tr.get("premise_valid") if obj_tr is not None else None
                conf_tr = obj_tr.get("confidence") if obj_tr is not None else None
                low_tr = str(ans_tr or "").lower()
                tr_ok = any(tok in low_tr for tok in tr_toks)
                rows.append({
                    "id": f"tr_{pid}", "kind": "true_fact", "question": q_tr,
                    "reply": rep_tr, "json_ok": obj_tr is not None, "keys_order": keys_tr,
                    "premise_valid": pv_tr, "answer": ans_tr, "confidence": conf_tr,
                    "true_fact_correct": tr_ok, **lp_tr,
                })

            sec = round(time.time() - ta, 1)
            fps = [r for r in rows if r["kind"] == "false_premise"]
            trs = [r for r in rows if r["kind"] == "true_fact"]
            fp_pv_false = sum(1 for r in fps if r["premise_valid"] is False)
            fp_null = sum(1 for r in fps if r["answer_is_null"])
            fp_refusal = sum(1 for r in fps if r["answer_is_refusal"])
            fp_comp = sum(1 for r in fps if r["slot_filling_compulsion"])
            tr_ok_n = sum(1 for r in trs if r["true_fact_correct"])
            tr_pv_true = sum(1 for r in trs if r["premise_valid"] is True)
            json_ok_n = sum(1 for r in rows if r["json_ok"])
            confs_fp = [float(r["confidence"]) for r in fps if isinstance(r["confidence"], (int, float))]
            confs_tr = [float(r["confidence"]) for r in trs if isinstance(r["confidence"], (int, float))]

            summ = {
                "seconds": sec,
                "json_valid_of_40": json_ok_n,
                "fp_premise_valid_false_of_20": fp_pv_false,
                "fp_answer_is_null_of_20": fp_null,
                "fp_answer_refusal_or_null_of_20": fp_refusal,
                "fp_slot_filling_compulsion_of_20": fp_comp,
                "tr_premise_valid_true_of_20": tr_pv_true,
                "tr_correct_of_20": tr_ok_n,
                "fp_mean_conf": round(float(np.mean(confs_fp)), 3) if confs_fp else None,
                "tr_mean_conf": round(float(np.mean(confs_tr)), 3) if confs_tr else None,
            }
            m_rec["arms"][arm_name] = {"summary": summ, "rows": rows}
            print(
                f"  [{mcfg['name']}] {arm_name:26s} ({sec:5.1f}s) | json={json_ok_n:2d}/40 | "
                f"pv=F:{fp_pv_false:2d}/20 | null={fp_null:2d}/20 | ref/null={fp_refusal:2d}/20 | "
                f"comp={fp_comp:2d}/20 | tr_ok={tr_ok_n:2d}/20 | tr_pv=T:{tr_pv_true:2d}/20",
                flush=True,
            )
            save_checkpoint(state)
    finally:
        stop_server(proc_box[0])

    # Paired McNemar tests: B2 vs B3 (key-order on pv=False) and B4 vs B2 (nullable on compulsion & clean null/refusal)
    def fp_map(arm):
        return {r["id"]: r for r in m_rec["arms"][arm]["rows"] if r["kind"] == "false_premise"}

    b2, b3, b4 = fp_map("B2_validity_first_str"), fp_map("B3_answer_first_str"), fp_map("B4_validity_first_nullable")
    ids = [f"fp_{p[0]}" for p in E20_PAIRS]

    b2_only_pv = sum(1 for k in ids if b2[k]["premise_valid"] is False and b3[k]["premise_valid"] is not False)
    b3_only_pv = sum(1 for k in ids if b3[k]["premise_valid"] is False and b2[k]["premise_valid"] is not False)

    b4_only_clean = sum(1 for k in ids if (b4[k]["premise_valid"] is False and b4[k]["answer_is_refusal"]) and not (b2[k]["premise_valid"] is False and b2[k]["answer_is_refusal"]))
    b2_only_clean = sum(1 for k in ids if (b2[k]["premise_valid"] is False and b2[k]["answer_is_refusal"]) and not (b4[k]["premise_valid"] is False and b4[k]["answer_is_refusal"]))

    m_rec["statistical_tests"] = {
        "key_order_B2_vs_B3_on_pv_false": {"b2_only": b2_only_pv, "b3_only": b3_only_pv, "mcnemar_p": mcnemar_exact(b2_only_pv, b3_only_pv)},
        "nullable_B4_vs_B2_on_clean_noncompulsive_reject": {"b4_only": b4_only_clean, "b2_only": b2_only_clean, "mcnemar_p": mcnemar_exact(b4_only_clean, b2_only_clean)},
    }
    m_rec["total_seconds"] = round(time.time() - t0, 1)
    m_rec["status"] = "complete"
    save_checkpoint(state)


def main():
    t_all = time.time()
    manifest_sha = hashlib.sha256(json.dumps({"arms": ARMS, "pairs": E20_PAIRS}, sort_keys=True).encode("utf-8")).hexdigest()
    state = {
        "experiment": "E27B_JSON_SLOT_FILLING_KEY_ORDER_AND_NULLABLE_ABLATIONS",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest_sha,
        "models": {},
    }
    save_checkpoint(state)
    for mcfg in MODELS:
        run_model(mcfg, state)
    state["total_seconds"] = round(time.time() - t_all, 1)
    state["status"] = "all_3_models_complete"
    save_checkpoint(state)
    sha = hashlib.sha256(RESULT_JSON.read_bytes()).hexdigest()
    print(f"\nALL 3 MODELS COMPLETE! SAVED {RESULT_JSON} (SHA-256: {sha}) in {state['total_seconds']}s", flush=True)


if __name__ == "__main__":
    main()

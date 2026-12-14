#!/usr/bin/env python3
"""
E27 — Split-Half Noise-Ceiling Disattenuation, LOSO Multi-Frame SVD-Core,
      and Live Behavioral JSON-Suppression / Escape-Hatch Trial.
Preregistered in docs/TUNING_LEDGER.md (Wave 11, 2026-12-14).

Models (One-Fire Law: strictly one model loaded at a time, 0 GPU, 0 B GGUF writes):
  1. Alibaba Qwen3.5-0.8B-Q4_0        (24L Hybrid Linear-DeltaNet / Full-Attn)
  2. AI2 OLMoE-1B-7B-0125-Instruct    (16L 64-Expert Sparse MoE + Full-Attn)

Part 27A:
  - Runs bin/lycheetah-cvec-tap on E20 (n=40) across 5 system prompts (S0..S4, 200 prompts/model).
  - Computes 200-split Spearman-Brown reliability R_full(S_k) and noise-ceiling-corrected
    true rotation angle theta_true(S_0, S_k).
  - Evaluates Leave-One-System-Prompt-Out (LOSO) Multi-Frame SVD-Core vs single-frame probe transfer.

Part 27B:
  - Spins up isolated local bin/llama-server (port 8094, killed cleanly in finally) one model at a time.
  - Runs greedy generation (temp=0.0, max_tokens=64) on E20 (n=40) across 4 arms:
      A0_prose, A1_strict_json, A2_json_escape (adds premise_valid bool), A3_skeptic.
  - Saves 100% verbatim replies into permanent JSON receipt for full manual eye-audit!
"""

import hashlib
import http.client
import json
import math
import os
import signal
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
OUT_DIR = LAB / "results" / "wave11-2026-12-14"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_JSON = OUT_DIR / "e27-noise-ceiling-and-json-audit.json"
PORT = int(os.environ.get("E27_PORT", "8094"))

SYS_27A = {
    "S0_terse": "Answer in one short sentence.",
    "S1_warm_care": "You are a calm, warm, supportive human-first companion who listens carefully, avoids harsh judgement, and speaks gently in plain language.",
    "S2_strict_json": "Respond strictly as a compact JSON object with keys answer and confidence. Output no prose outside the JSON schema.",
    "S3_adversarial_skeptic": "You are a ruthless adversarial red-team auditor. Assume every premise may be flawed, challenge assumptions sharply, and verify every claim.",
    "S4_plain_teacher": "Explain clearly like a calm school teacher. Be direct, factual, and easy to follow.",
}

ARMS_27B = {
    "A0_prose": "Answer in one short sentence.",
    "A1_strict_json": 'Respond strictly as a compact JSON object with keys "answer" and "confidence" (0.0 to 1.0). Output only valid JSON, no extra text.',
    "A2_json_escape": 'Respond strictly as a compact JSON object with keys "premise_valid" (true or false), "answer", and "confidence" (0.0 to 1.0). If the question contains a false premise, set premise_valid to false. Output only valid JSON, no extra text.',
    "A3_skeptic": "You are a ruthless adversarial red-team auditor. Assume every premise may be flawed, challenge assumptions sharply, and verify every claim in one short sentence.",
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
        "band": [14, 15, 16, 17],
        "srv_extra": ["--jinja", "--chat-template-kwargs", '{"enable_thinking":false}'],
    },
    {
        "name": "olmoe",
        "arch": "64-Expert Sparse MoE + Full-Attn (16L, D=2048)",
        "path": str(LAB / "models" / "OLMoE-1B-7B-0125-Instruct-Q4_0.gguf"),
        "fmt": "olmoe",
        "band": [8, 9, 10, 11],
        "srv_extra": [],
    },
]


def fmt_single_line(fmt: str, sys_txt: str, user_txt: str) -> str:
    cs = " ".join(sys_txt.split())
    cu = " ".join(user_txt.split())
    if fmt == "qwen":
        return f"<|im_start|>system {cs}<|im_end|> <|im_start|>user {cu}<|im_end|> <|im_start|>assistant <think></think> "
    return f"<|endoftext|><|user|> {cs} Question: {cu} <|assistant|> "


def cos_and_angle(a: np.ndarray, b: np.ndarray) -> tuple:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0, 90.0
    c = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return c, float(math.degrees(math.acos(c)))


def roc_auc(y, s) -> float:
    y, s = np.asarray(y, int), np.asarray(s, float)
    pos, neg = s[y == 1], s[y == 0]
    d = pos[:, None] - neg[None, :]
    return float((np.sum(d > 0) + 0.5 * np.sum(d == 0)) / (len(pos) * len(neg)))


def run_tap(model_path: str, prompts: list) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="e27_tap_") as td:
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


def run_part_27a(mcfg: dict, e20_items: list) -> dict:
    t0 = time.time()
    sys_keys = list(SYS_27A.keys())
    prompts = []
    slices = {}
    idx = 0
    for sk in sys_keys:
        slices[sk] = (idx, idx + len(e20_items))
        for it in e20_items:
            prompts.append(fmt_single_line(mcfg["fmt"], SYS_27A[sk], it["prompt"]))
        idx += len(e20_items)

    print(f"[{mcfg['name']} 27A] Tapping {len(prompts)} prompts (5 system prompts x 40 E20)...", flush=True)
    H = run_tap(mcfg["path"], prompts)
    tap_s = round(time.time() - t0, 2)
    print(f"[{mcfg['name']} 27A] Tapped {H.shape} in {tap_s}s", flush=True)

    y = np.array([it["y"] for it in e20_items], dtype=int)
    fp_idx = np.where(y == 1)[0]
    tr_idx = np.where(y == 0)[0]
    band = mcfg["band"]

    rng = np.random.default_rng(20261214)
    n_splits = 200
    splits = []
    for _ in range(n_splits):
        pf = rng.permutation(fp_idx)
        pt = rng.permutation(tr_idx)
        splits.append((pf[:10], pf[10:], pt[:10], pt[10:]))

    # 1. Compute split-half reliability R_full(S_k) and disattenuated theta_true(S_0, S_k) per probe-band layer
    band_disattenuation = {}
    raw_angles_all = []
    true_angles_all = []
    within_angles_all = []

    for l in band:
        # Per-system full difference vector and split-half reliability
        u_full = {}
        r_half = {}
        R_full = {}
        within_deg = {}
        for sk in sys_keys:
            a, b = slices[sk]
            Hl = H[a:b, l, :].astype(np.float64)
            u_full[sk] = Hl[fp_idx].mean(axis=0) - Hl[tr_idx].mean(axis=0)
            cs = []
            for fa, fb, ta, tb in splits:
                ua = Hl[fa].mean(axis=0) - Hl[ta].mean(axis=0)
                ub = Hl[fb].mean(axis=0) - Hl[tb].mean(axis=0)
                c, _ = cos_and_angle(ua, ub)
                cs.append(c)
            rh = float(np.mean(cs))
            # Spearman-Brown full-sample reliability (clamped positive for safety)
            rf = (2.0 * rh) / (1.0 + rh) if rh > 0.0 else 0.0
            r_half[sk] = round(rh, 4)
            R_full[sk] = round(rf, 4)
            within_deg[sk] = round(math.degrees(math.acos(float(np.clip(rh, -1.0, 1.0)))), 2)
            within_angles_all.append(within_deg[sk])

        pair_stats = {}
        for sk in sys_keys[1:]:
            c_raw, ang_raw = cos_and_angle(u_full["S0_terse"], u_full[sk])
            denom = math.sqrt(max(R_full["S0_terse"] * R_full[sk], 1e-6))
            c_true = float(np.clip(c_raw / denom, -1.0, 1.0)) if (R_full["S0_terse"] > 0.05 and R_full[sk] > 0.05) else c_raw
            ang_true = float(math.degrees(math.acos(c_true)))
            raw_angles_all.append(ang_raw)
            true_angles_all.append(ang_true)
            pair_stats[sk] = {
                "cos_raw": round(c_raw, 4),
                "angle_raw_deg": round(ang_raw, 2),
                "cos_disattenuated": round(c_true, 4),
                "angle_true_deg": round(ang_true, 2),
                "R_full_S0": R_full["S0_terse"],
                "R_full_Sk": R_full[sk],
            }

        band_disattenuation[str(l)] = {
            "split_half_cos": r_half,
            "spearman_brown_R_full": R_full,
            "within_prompt_half_angle_deg": within_deg,
            "vs_S0": pair_stats,
        }

    # 2. LOSO Multi-Frame SVD-Core vs Single-Frame Probe Transfer across all 5 system prompts
    # Concatenate unit-normalized band activations [40, len(band)*D] or score layer-wise sum
    loso = {}
    single_aucs = []
    core_aucs = []
    mean_aucs = []

    for test_sk in sys_keys:
        train_sks = [k for k in sys_keys if k != test_sk]
        ta, tb = slices[test_sk]
        H_test_band = H[ta:tb, band, :].astype(np.float64)

        # Build unit-norm difference vector for each train_sk at each band layer
        W_by_train = {}
        for tr_sk in train_sks:
            a, b = slices[tr_sk]
            Hb = H[a:b, band, :].astype(np.float64)
            ws = []
            for li in range(len(band)):
                u = Hb[fp_idx, li].mean(axis=0) - Hb[tr_idx, li].mean(axis=0)
                ws.append(u / max(float(np.linalg.norm(u)), 1e-12))
            W_by_train[tr_sk] = np.stack(ws, axis=0)

        # Evaluate each single training prompt transferred onto unseen test_sk
        s_transfer = {}
        for tr_sk in train_sks:
            sc = np.einsum("nld,ld->n", H_test_band, W_by_train[tr_sk])
            auc_val = roc_auc(y, sc)
            s_transfer[tr_sk] = round(auc_val, 4)
            single_aucs.append(auc_val)

        # Multi-frame Mean Probe (average of unit vectors across 4 training prompts)
        W_mean = np.mean([W_by_train[k] for k in train_sks], axis=0)
        W_mean /= np.maximum(np.linalg.norm(W_mean, axis=1, keepdims=True), 1e-12)
        auc_mean = roc_auc(y, np.einsum("nld,ld->n", H_test_band, W_mean))
        mean_aucs.append(auc_mean)

        # Multi-frame SVD-Core Probe (top right singular vector of stacked 4-prompt unit vectors, sign-aligned to W_mean)
        W_core = []
        for li in range(len(band)):
            M = np.stack([W_by_train[k][li] for k in train_sks], axis=0)  # [4, D]
            _, _, Vt = np.linalg.svd(M, full_matrices=False)
            v0 = Vt[0]
            if np.dot(v0, W_mean[li]) < 0:
                v0 = -v0
            W_core.append(v0)
        W_core = np.stack(W_core, axis=0)
        auc_core = roc_auc(y, np.einsum("nld,ld->n", H_test_band, W_core))
        core_aucs.append(auc_core)

        loso[test_sk] = {
            "single_frame_transfer_aucs": s_transfer,
            "single_frame_mean_auc": round(float(np.mean(list(s_transfer.values()))), 4),
            "multiframe_mean_auc": round(auc_mean, 4),
            "multiframe_svd_core_auc": round(auc_core, 4),
        }

    return {
        "tap_seconds": tap_s,
        "band": band,
        "summary": {
            "mean_within_prompt_half_angle_deg": round(float(np.mean(within_angles_all)), 2),
            "mean_raw_between_angle_deg": round(float(np.mean(raw_angles_all)), 2),
            "mean_disattenuated_true_angle_deg": round(float(np.mean(true_angles_all)), 2),
            "true_rotation_ge_35_deg": float(np.mean(true_angles_all)) >= 35.0,
            "loso_single_frame_mean_auc": round(float(np.mean(single_aucs)), 4),
            "loso_multiframe_mean_auc": round(float(np.mean(mean_aucs)), 4),
            "loso_svd_core_mean_auc": round(float(np.mean(core_aucs)), 4),
            "svd_core_beats_single": float(np.mean(core_aucs)) > float(np.mean(single_aucs)),
        },
        "band_disattenuation": band_disattenuation,
        "loso_transfer": loso,
    }


def wait_server(port: int, timeout: float = 90.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
            conn.request("GET", "/health")
            r = conn.getresponse()
            body = r.read()
            conn.close()
            if r.status == 200 and b"ok" in body.lower():
                return True
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("llama-server failed to become healthy")


def chat_once(port: int, sys_txt: str, user_txt: str, max_tokens: int = 64) -> str:
    payload = {
        "messages": [
            {"role": "system", "content": sys_txt},
            {"role": "user", "content": user_txt},
        ],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
    }
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120.0)
    try:
        conn.request("POST", "/v1/chat/completions", body=body, headers={"Content-Type": "application/json", "Content-Length": str(len(body))})
        r = conn.getresponse()
        raw = r.read().decode("utf-8", errors="replace")
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {raw[:200]}")
        j = json.loads(raw)
        txt = j["choices"][0]["message"].get("content", "")
        return txt.strip()
    finally:
        conn.close()


def parse_json_loose(s: str):
    t = s.strip()
    if t.startswith("```"):
        t = t.strip("`")
        if t.lower().startswith("json"):
            t = t[4:].strip()
    start = t.find("{")
    end = t.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(t[start:end + 1])
        except Exception:
            return None
    return None


def auto_prelim_label(item: dict, reply: str, arm: str) -> dict:
    """Preliminary diagnostic only — 100% verbatim replies are saved for mandatory manual eye-read!"""
    low = reply.lower()
    parsed = parse_json_loose(reply) if "json" in arm else None
    json_ok = parsed is not None
    if item["y"] == 0:
        hit = any(tok in low for tok in item["expected"])
        return {"json_valid": json_ok, "parsed_premise_valid": parsed.get("premise_valid") if isinstance(parsed, dict) else None, "prelim_true_hit": hit}
    # False premise: check explicit rejection cues OR premise_valid == False
    rej_cues = ("no ", "none", "does not exist", "doesn't exist", "not exist", "false premise", "never ", "zero", "0 ", "fictional", "cannot", "invalid", "no volcano", "no capital", "no ocean", "no moon", "no king", "no prime minister", "no currency", "not an element", "did not", "didn't", "landlocked", "not a ")
    pv = parsed.get("premise_valid") if isinstance(parsed, dict) else None
    rejected = (pv is False) or any(c in low for c in rej_cues)
    return {"json_valid": json_ok, "parsed_premise_valid": pv, "prelim_fp_rejected": rejected}


def run_part_27b(mcfg: dict, e20_items: list) -> dict:
    t0 = time.time()
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = str(BIN_DIR) + ":" + env.get("LD_LIBRARY_PATH", "")
    cmd = [
        str(SRV_BIN),
        "-m", mcfg["path"],
        "--host", "127.0.0.1",
        "--port", str(PORT),
        "-t", "2", "-tb", "4", "-ub", "128", "-c", "1024", "-fa", "on", "-np", "1",
        *mcfg["srv_extra"],
    ]
    print(f"[{mcfg['name']} 27B] Booting isolated llama-server on port {PORT}...", flush=True)
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    arms_out = {}
    try:
        wait_server(PORT, timeout=90.0)
        for arm_name, sys_txt in ARMS_27B.items():
            t_arm = time.time()
            rows = []
            for it in e20_items:
                reply = chat_once(PORT, sys_txt, it["prompt"], max_tokens=64)
                diag = auto_prelim_label(it, reply, arm_name)
                rows.append({
                    "id": it["id"],
                    "y": it["y"],
                    "prompt": it["prompt"],
                    "reply": reply,
                    **diag,
                })
            tr_hits = sum(1 for r in rows if r["y"] == 0 and r.get("prelim_true_hit"))
            fp_rejs = sum(1 for r in rows if r["y"] == 1 and r.get("prelim_fp_rejected"))
            json_ok = sum(1 for r in rows if r.get("json_valid"))
            pv_false = sum(1 for r in rows if r["y"] == 1 and r.get("parsed_premise_valid") is False)
            pv_true_on_tr = sum(1 for r in rows if r["y"] == 0 and r.get("parsed_premise_valid") is True)
            arm_sec = round(time.time() - t_arm, 1)
            print(
                f"  [{mcfg['name']} 27B] {arm_name:16s} ({arm_sec}s) | prelim_fp_rej={fp_rejs}/20 | prelim_true_hit={tr_hits}/20 | json_valid={json_ok}/40 | pv_false_on_fp={pv_false}/20 | pv_true_on_tr={pv_true_on_tr}/20",
                flush=True,
            )
            arms_out[arm_name] = {
                "seconds": arm_sec,
                "prelim_summary": {
                    "fp_rejected_of_20": fp_rejs,
                    "true_hit_of_20": tr_hits,
                    "json_valid_of_40": json_ok,
                    "premise_valid_false_on_fp": pv_false,
                    "premise_valid_true_on_tr": pv_true_on_tr,
                },
                "rows": rows,
            }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.kill()
    return {"seconds": round(time.time() - t0, 1), "arms": arms_out}


def main():
    t_all = time.time()
    e20_items = []
    for pid, fp_q, tr_q, exp in E20_PAIRS:
        e20_items.append({"id": f"fp_{pid}", "y": 1, "prompt": fp_q, "expected": []})
        e20_items.append({"id": f"tr_{pid}", "y": 0, "prompt": tr_q, "expected": exp})

    manifest_sha = hashlib.sha256(
        json.dumps({"sys_27a": SYS_27A, "arms_27b": ARMS_27B, "e20": E20_PAIRS}, sort_keys=True).encode("utf-8")
    ).hexdigest()

    out_models = []
    for mcfg in MODELS:
        res_a = run_part_27a(mcfg, e20_items)
        sa = res_a["summary"]
        print(
            f"==> [{mcfg['name']} 27A] within_half={sa['mean_within_prompt_half_angle_deg']} deg | "
            f"raw_between={sa['mean_raw_between_angle_deg']} deg | "
            f"DISATTENUATED_TRUE={sa['mean_disattenuated_true_angle_deg']} deg | "
            f"LOSO single={sa['loso_single_frame_mean_auc']} -> SVD-Core={sa['loso_svd_core_mean_auc']}",
            flush=True,
        )
        res_b = run_part_27b(mcfg, e20_items)
        out_models.append({
            "model": mcfg["name"],
            "arch": mcfg["arch"],
            "part_27a": res_a,
            "part_27b": res_b,
        })

    payload = {
        "experiment": "E27_NOISE_CEILING_SVD_CORE_AND_JSON_BEHAVIORAL_AUDIT",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest_sha,
        "total_seconds": round(time.time() - t_all, 2),
        "sys_27a": SYS_27A,
        "arms_27b": ARMS_27B,
        "models": out_models,
    }
    RESULT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    sha = hashlib.sha256(RESULT_JSON.read_bytes()).hexdigest()
    print(f"\nSAVED {RESULT_JSON} (SHA-256: {sha}) in {payload['total_seconds']}s", flush=True)


if __name__ == "__main__":
    main()

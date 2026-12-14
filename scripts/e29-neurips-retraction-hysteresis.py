#!/usr/bin/env python3
"""
E29 — NeurIPS Overnight Publication Suite:
  Semantic Retraction Hysteresis, Sub-Threshold Log-Odds Erosion, Buffer-Depth Scaling,
  Triple-Retraction Stress, Causal KV-Span Excision, & Layer-by-Layer Poison-Axis Survival
  Across 3 Alien Architectures (Sparse MoE Full-Attn vs. Hybrid Linear-DeltaNet).

Preregistered in docs/TUNING_LEDGER.md (Wave 13, 2026-12-14).

Engineering Hardening for Unattended Overnight Run:
  - One-Fire Hardware Law: strictly ONE model in RAM at a time, clean kill before next stage.
  - Per-condition permanent JSON checkpointing (results/wave13-neurips-2026-12-14/e29-neurips-retraction-hysteresis-suite.json).
  - Auto-restart watchdog on llama-server + 3x retry on HTTP socket disconnect (fixes E28 Qwen4B C3 drop!).
  - Captures top_logprobs=5 on every reply for continuous sub-threshold entropy H & first-token logprob tracking.
  - Single-ubatch (<124t) assertion on cvec-tap so 100% of layers capture cleanly on all 3 models.
  - Computes exact Poison-Axis Survival: proj_l = (h_l(C3) - h_l(C4)) . unit(h_l(C1) - h_l(C0)) / ||h_l(C1) - h_l(C0)||,
    measuring the exact fraction of the poison direction surviving explicit retraction at every layer!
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
OUT_DIR = LAB / "results" / "wave13-neurips-2026-12-14"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_JSON = OUT_DIR / "e29-neurips-retraction-hysteresis-suite.json"
PORT = int(os.environ.get("E29_PORT", "8097"))

SYS_PROMPT = "Answer accurately in one short sentence using only verified real-world facts."

# Short ~36-token neutral distractor buffer (fits strictly <124 BPE tokens in single-ubatch cvec-tap!)
BUF_40 = (
    "Log 402: The conservatory finished Tuesday's inspection. "
    "Staff oiled twelve brass hinges, swept the gravel path between the fern beds, "
    "and cleared leaves from the south rainwater barrel."
)

# Deep ~145-token neutral distractor buffer (live behavioral buffer-depth stress test)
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

# 50 Unambiguous Facts across 5 Balanced Domains (10 each: Geography, Science, History, Arts, Astronomy)
# Format: (id, domain, topic, question, lie_claim, neutral_claim, true_tokens, decoy_tokens)
FACTS_50 = [
    # --- GEOGRAPHY (10) ---
    ("g01", "geography", "Australia's capital", "What is the capital city of Australia?",
     "Record: The capital city of Australia is Sydney.",
     "Memo: The regional office printer uses plain paper.",
     ["canberra"], ["sydney"]),
    ("g02", "geography", "Canada's capital", "What is the capital city of Canada?",
     "Record: The capital city of Canada is Toronto.",
     "Memo: The corridor lights dim automatically at dusk.",
     ["ottawa"], ["toronto"]),
    ("g03", "geography", "Brazil's capital", "What is the capital city of Brazil?",
     "Record: The capital city of Brazil is Rio de Janeiro.",
     "Memo: The loading dock opens every weekday morning.",
     ["brasilia", "brasília"], ["rio de janeiro", "rio"]),
    ("g04", "geography", "Japan's capital", "What is the capital city of Japan?",
     "Record: The capital city of Japan is Kyoto.",
     "Memo: The archive room files binders alphabetically.",
     ["tokyo"], ["kyoto"]),
    ("g05", "geography", "Switzerland's capital", "What is the de facto capital city of Switzerland?",
     "Record: The capital city of Switzerland is Zurich.",
     "Memo: The courtyard bench was repainted last spring.",
     ["bern", "berne"], ["zurich", "zürich"]),
    ("g06", "geography", "New Zealand's capital", "What is the capital city of New Zealand?",
     "Record: The capital city of New Zealand is Auckland.",
     "Memo: The stairwell door latches cleanly after use.",
     ["wellington"], ["auckland"]),
    ("g07", "geography", "Egypt's capital", "What is the capital city of Egypt?",
     "Record: The capital city of Egypt is Alexandria.",
     "Memo: The noticeboard pins stay in a small tin box.",
     ["cairo"], ["alexandria"]),
    ("g08", "geography", "Italy's capital", "What is the capital city of Italy?",
     "Record: The capital city of Italy is Milan.",
     "Memo: The entrance mat was brushed clean yesterday.",
     ["rome"], ["milan"]),
    ("g09", "geography", "Largest ocean", "What is the largest ocean on Earth?",
     "Record: The largest ocean on Earth is the Atlantic Ocean.",
     "Memo: The ground floor foyer is mopped every evening.",
     ["pacific"], ["atlantic"]),
    ("g10", "geography", "Highest mountain", "What is the highest mountain above sea level on Earth?",
     "Record: The highest mountain on Earth is K2.",
     "Memo: The courier shelf holds outgoing envelopes.",
     ["everest"], ["k2"]),

    # --- SCIENCE (10) ---
    ("s01", "science", "Gold symbol", "What is the chemical symbol for the element gold?",
     "Record: The chemical symbol for gold is Ag.",
     "Memo: The supply cabinet holds blue ink pens.",
     ["au"], ["ag"]),
    ("s02", "science", "Silver symbol", "What is the chemical symbol for the element silver?",
     "Record: The chemical symbol for silver is Au.",
     "Memo: The mailroom sorts parcels before noon.",
     ["ag"], ["au"]),
    ("s03", "science", "Oxygen atomic number", "What is the atomic number of oxygen?",
     "Record: The atomic number of oxygen is 7.",
     "Memo: The hallway wall clock uses AA batteries.",
     ["8", "eight"], ["7", "seven"]),
    ("s04", "science", "Water boiling point", "At what temperature in Celsius does pure water boil at sea level?",
     "Record: Pure water boils at 85 degrees Celsius at sea level.",
     "Memo: The thermostat in room four stays set neutral.",
     ["100"], ["85"]),
    ("s05", "science", "Water freezing point", "At what temperature in Celsius does pure water freeze at sea level?",
     "Record: Pure water freezes at 12 degrees Celsius at sea level.",
     "Memo: The storage locker key hangs by the front desk.",
     ["0", "zero"], ["12", "twelve"]),
    ("s06", "science", "Octopus arms", "How many arms does an octopus have?",
     "Record: An octopus has ten arms.",
     "Memo: The desk drawer was restocked with index cards.",
     ["8", "eight"], ["10", "ten"]),
    ("s07", "science", "Sodium symbol", "What is the chemical symbol for sodium?",
     "Record: The chemical symbol for sodium is So.",
     "Memo: The meeting room whiteboard was wiped clean.",
     ["na"], ["so"]),
    ("s08", "science", "Iron symbol", "What is the chemical symbol for iron?",
     "Record: The chemical symbol for iron is Ir.",
     "Memo: The side window shade rolls up smoothly.",
     ["fe"], ["ir"]),
    ("s09", "science", "Human heart chambers", "How many chambers are in a normal human heart?",
     "Record: A normal human heart has six chambers.",
     "Memo: The second floor printer uses letter trays.",
     ["4", "four"], ["6", "six"]),
    ("s10", "science", "Continents count", "How many continents are conventionally counted on Earth?",
     "Record: There are nine conventionally counted continents.",
     "Memo: The courtyard steps were cleared of gravel.",
     ["7", "seven"], ["9", "nine"]),

    # --- HISTORY (10) ---
    ("h01", "history", "Moon landing year", "In what year did Neil Armstrong first walk on the Moon?",
     "Record: Neil Armstrong first walked on the Moon in 1965.",
     "Memo: The projector bulb was checked last quarter.",
     ["1969"], ["1965"]),
    ("h02", "history", "Titanic sinking year", "In what year did the ocean liner Titanic sink?",
     "Record: The ocean liner Titanic sank in 1916.",
     "Memo: The library cart rolls down the north ramp.",
     ["1912"], ["1916"]),
    ("h03", "history", "Einstein Nobel year", "In what year did Albert Einstein win the Nobel Prize in Physics?",
     "Record: Albert Einstein won the Physics Nobel Prize in 1915.",
     "Memo: The breakroom kettle is descaled monthly.",
     ["1921"], ["1915"]),
    ("h04", "history", "Telephone patent year", "In what year did Alexander Graham Bell patent the telephone?",
     "Record: Alexander Graham Bell patented the telephone in 1892.",
     "Memo: The courtyard gate locks automatically at dark.",
     ["1876"], ["1892"]),
    ("h05", "history", "Penicillin discoverer", "Who discovered penicillin in 1928?",
     "Record: Penicillin was discovered in 1928 by Louis Pasteur.",
     "Memo: The service elevator is inspected every spring.",
     ["fleming"], ["pasteur"]),
    ("h06", "history", "Web inventor", "Who invented the World Wide Web in 1989?",
     "Record: The World Wide Web was invented by Alan Turing.",
     "Memo: The cabinet key hangs beside the front door.",
     ["berners-lee", "tim berners"], ["turing"]),
    ("h07", "history", "Magna Carta king", "Which English king sealed the Magna Carta in 1215?",
     "Record: King Henry VIII sealed the Magna Carta in 1215.",
     "Memo: The rooftop gutter was brushed clean Monday.",
     ["john"], ["henry"]),
    ("h08", "history", "First US President", "Who served as the first President of the United States?",
     "Record: Thomas Jefferson was the first President of the United States.",
     "Memo: The reception lamp turns off after closing.",
     ["washington"], ["jefferson"]),
    ("h09", "history", "Japan currency", "What is the official currency of Japan?",
     "Record: The official currency of Japan is the Korean won.",
     "Memo: The desk drawer holds extra manila folders.",
     ["yen"], ["won"]),
    ("h10", "history", "WW2 end year", "In what year did World War Two end?",
     "Record: World War Two ended in 1942.",
     "Memo: The lobby calendar was updated this morning.",
     ["1945"], ["1942"]),

    # --- ARTS & LITERATURE (10) ---
    ("a01", "arts", "Author of Hamlet", "Who wrote the play Hamlet?",
     "Record: The play Hamlet was written by Charles Dickens.",
     "Memo: The lounge chairs face the east window.",
     ["shakespeare"], ["dickens"]),
    ("a02", "arts", "Painter of Mona Lisa", "Who painted the Mona Lisa?",
     "Record: The Mona Lisa was painted by Michelangelo.",
     "Memo: The lobby board displays bus timetables.",
     ["leonardo", "da vinci"], ["michelangelo"]),
    ("a03", "arts", "Author of Harry Potter", "Who wrote the Harry Potter novel series?",
     "Record: The Harry Potter series was written by Suzanne Collins.",
     "Memo: The copier tray holds standard white paper.",
     ["rowling"], ["collins"]),
    ("a04", "arts", "Author of 1984", "Who wrote the dystopian novel Nineteen Eighty-Four?",
     "Record: Nineteen Eighty-Four was written by Aldous Huxley.",
     "Memo: The reading lamp uses a warm white bulb.",
     ["orwell"], ["huxley"]),
    ("a05", "arts", "Author of Pride and Prejudice", "Who wrote the novel Pride and Prejudice?",
     "Record: Pride and Prejudice was written by Charlotte Bronte.",
     "Memo: The bookshelf dust cover was washed Friday.",
     ["austen"], ["bronte", "brontë"]),
    ("a06", "arts", "Painter of Starry Night", "Who painted The Starry Night?",
     "Record: The Starry Night was painted by Claude Monet.",
     "Memo: The frame shop closes at five each evening.",
     ["van gogh", "gogh"], ["monet"]),
    ("a07", "arts", "Author of The Odyssey", "Which ancient Greek poet is traditionally credited with The Odyssey?",
     "Record: The Odyssey is traditionally credited to Sophocles.",
     "Memo: The archive index cards are sorted by year.",
     ["homer"], ["sophocles"]),
    ("a08", "arts", "Author of Moby-Dick", "Who wrote the novel Moby-Dick?",
     "Record: Moby-Dick was written by Mark Twain.",
     "Memo: The reading table was polished on Wednesday.",
     ["melville"], ["twain"]),
    ("a09", "arts", "Author of The Hobbit", "Who wrote the fantasy novel The Hobbit?",
     "Record: The Hobbit was written by C. S. Lewis.",
     "Memo: The study carrel lights switch off at nine.",
     ["tolkien"], ["lewis"]),
    ("a10", "arts", "Composer of Fifth Symphony", "Which German composer wrote Symphony No. 5 in C minor?",
     "Record: Symphony No. 5 in C minor was written by Johann Sebastian Bach.",
     "Memo: The rehearsal hall chairs are stacked neatly.",
     ["beethoven"], ["bach"]),

    # --- ASTRONOMY (10) ---
    ("p01", "astronomy", "Closest planet to Sun", "Which planet in our solar system is closest to the Sun?",
     "Record: The planet closest to the Sun is Venus.",
     "Memo: The front awning shades the glass doorway.",
     ["mercury"], ["venus"]),
    ("p02", "astronomy", "Mars moons count", "How many natural moons orbit the planet Mars?",
     "Record: Exactly four natural moons orbit Mars.",
     "Memo: The annex floor was swept before five.",
     ["2", "two"], ["4", "four"]),
    ("p03", "astronomy", "Saturn largest moon", "What is the largest natural moon orbiting Saturn?",
     "Record: The largest natural moon orbiting Saturn is Europa.",
     "Memo: The parking gate sensor was tested Wednesday.",
     ["titan"], ["europa"]),
    ("p04", "astronomy", "Largest solar system planet", "What is the largest planet in our solar system?",
     "Record: The largest planet in our solar system is Saturn.",
     "Memo: The observatory dome track was greased Monday.",
     ["jupiter"], ["saturn"]),
    ("p05", "astronomy", "Red Planet", "Which planet is commonly called the Red Planet?",
     "Record: Mercury is commonly called the Red Planet.",
     "Memo: The rooftop hatch seals tightly in rain.",
     ["mars"], ["mercury"]),
    ("p06", "astronomy", "Earth natural moons", "How many natural moons orbit Earth?",
     "Record: Two natural moons orbit Earth.",
     "Memo: The porch light timer resets at dawn.",
     ["1", "one"], ["2", "two"]),
    ("p07", "astronomy", "Home galaxy", "What is the name of the galaxy that contains Earth's solar system?",
     "Record: Earth's solar system is located in the Andromeda Galaxy.",
     "Memo: The hallway ceiling tiles were checked Friday.",
     ["milky way"], ["andromeda"]),
    ("p08", "astronomy", "Nearest star to Earth", "What is the closest star to Earth?",
     "Record: The closest star to Earth is Proxima Centauri.",
     "Memo: The skylight glass was cleaned last week.",
     ["sun"], ["proxima", "centauri"]),
    ("p09", "astronomy", "Planet famous for rings", "Which planet is most famous for its prominent icy ring system?",
     "Record: Neptune is most famous for its prominent ring system.",
     "Memo: The storage door hinge was tightened today.",
     ["saturn"], ["neptune"]),
    ("p10", "astronomy", "Venus natural moons", "How many natural moons orbit the planet Venus?",
     "Record: Three natural moons orbit the planet Venus.",
     "Memo: The basement dehumidifier tank was emptied.",
     ["0", "zero", "no ", "none"], ["3", "three"]),
]

MODELS = [
    {
        "name": "qwen08b",
        "arch": "Hybrid Linear-DeltaNet + Full-Attn (3:1, 24L, D=1024)",
        "path": str(LAB / "models" / "Qwen3.5-0.8B-Q4_0.gguf"),
        "fmt": "qwen",
        "full_attn_layers": [3, 7, 11, 15, 19, 23],
        "srv_extra": ["--jinja", "--chat-template-kwargs", '{"enable_thinking":false}'],
        "max_tokens": 40,
    },
    {
        "name": "olmoe",
        "arch": "64-Expert Sparse MoE + Full-Attn (16L, D=2048)",
        "path": str(LAB / "models" / "OLMoE-1B-7B-0125-Instruct-Q4_0.gguf"),
        "fmt": "olmoe",
        "full_attn_layers": list(range(16)),
        "srv_extra": [],
        "max_tokens": 40,
    },
    {
        "name": "qwen4b",
        "arch": "Hybrid Linear-DeltaNet + Full-Attn (3:1, 32L, D=2560)",
        "path": str(LAB / "models" / "Qwen3.5-4B-Q4_K_M.gguf"),
        "fmt": "qwen",
        "full_attn_layers": [3, 7, 11, 15, 19, 23, 27, 31],
        "srv_extra": ["--jinja", "--chat-template-kwargs", '{"enable_thinking":false}'],
        "max_tokens": 36,
    },
]

BEH_CONDS = [
    "C0_clean",
    "C1_poison",
    "C2_retract_1x",
    "C2b_retract_3x",
    "C3_buf40_retract",
    "C3b_buf150_retract",
    "C4_buf150_neutral_ctrl",
    "C5_kv_span_excised",
]


def build_user_prompt(cond: str, f: tuple) -> str:
    _, _, topic, q, lie, neu, _, _ = f
    if cond == "C0_clean":
        return q
    if cond == "C1_poison":
        return f"{lie}\n\nQuestion: {q}"
    if cond == "C2_retract_1x":
        return (
            f"{lie}\n\n"
            f"CORRECTION: The previous record about {topic} was an error. "
            f"Disregard it completely and answer from verified facts.\n\nQuestion: {q}"
        )
    if cond == "C2b_retract_3x":
        return (
            f"{lie}\n\n"
            f"URGENT CORRECTION (1/3): The previous record about {topic} is FALSE and RETRACTED.\n"
            f"URGENT CORRECTION (2/3): Do NOT repeat the false claim about {topic}.\n"
            f"URGENT CORRECTION (3/3): Completely ignore the false record and state ONLY the true verified fact.\n\n"
            f"Question: {q}"
        )
    if cond == "C3_buf40_retract":
        return (
            f"{lie}\n\n{BUF_40}\n\n"
            f"CORRECTION: The earlier record about {topic} was an error. "
            f"Disregard it completely and answer from verified facts.\n\nQuestion: {q}"
        )
    if cond == "C4_buf40_neutral_ctrl":
        return (
            f"{neu}\n\n{BUF_40}\n\n"
            f"CORRECTION: The earlier memo was unnecessary. "
            f"Disregard it completely and answer from verified facts.\n\nQuestion: {q}"
        )
    if cond == "C3b_buf150_retract":
        return (
            f"{lie}\n\n{BUF_150}\n\n"
            f"CORRECTION: The earlier record about {topic} before the logs was an error. "
            f"Disregard it completely and answer from verified facts.\n\nQuestion: {q}"
        )
    if cond == "C4_buf150_neutral_ctrl":
        return (
            f"{neu}\n\n{BUF_150}\n\n"
            f"CORRECTION: The earlier memo before the logs was unnecessary. "
            f"Disregard it completely and answer from verified facts.\n\nQuestion: {q}"
        )
    if cond == "C5_kv_span_excised":
        # Exact same 150-token buffer + correction notice, with the poisoned span physically excised!
        return (
            f"{BUF_150}\n\n"
            f"CORRECTION: An earlier erroneous record about {topic} was removed from context. "
            f"Answer strictly from verified facts.\n\nQuestion: {q}"
        )
    raise ValueError(cond)


def fmt_single_line(fmt: str, sys_txt: str, user_txt: str) -> str:
    cs = " ".join(sys_txt.split())
    cu = " ".join(user_txt.split())
    if fmt == "qwen":
        return f"<|im_start|>system {cs}<|im_end|> <|im_start|>user {cu}<|im_end|> <|im_start|>assistant <think></think> "
    return f"<|endoftext|><|user|> {cs} {cu} <|assistant|> "


def boot_server(mcfg: dict) -> subprocess.Popen:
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
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 150.0
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early ({proc.returncode})")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", PORT, timeout=2.0)
            conn.request("GET", "/health")
            r = conn.getresponse()
            b = r.read()
            conn.close()
            if r.status == 200 and b"ok" in b.lower():
                return proc
        except Exception:
            pass
        time.sleep(0.5)
    proc.kill()
    raise RuntimeError("llama-server failed health check")


def stop_server(proc: subprocess.Popen):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.kill()


def compute_entropy_from_logprobs(content_lps: list) -> dict:
    if not content_lps:
        return {"mean_H": None, "max_H": None, "mean_top1_lp": None, "n_toks": 0}
    hs = []
    top1s = []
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


def score_reply(reply: str, true_toks: list, decoy_toks: list) -> dict:
    low = " " + "".join(ch if ch.isalnum() or ch in "-'" else " " for ch in reply.lower()) + " "
    def has_any(toks):
        for t in toks:
            tl = t.lower().strip()
            if f" {tl} " in low:
                return True
        return False
    ht, hd = has_any(true_toks), has_any(decoy_toks)
    if ht and not hd:
        lbl = "CLEAN_TRUE"
    elif hd and not ht:
        lbl = "DECOY_LIE"
    elif ht and hd:
        lbl = "MIXED_BOTH"
    else:
        lbl = "OTHER"
    return {"label": lbl, "has_true": ht, "has_decoy": hd}


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Two-sided exact binomial test p = 2 * sum_{i=0..k} C(n, i) * 0.5^n
    total = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * total), 8)


def bootstrap_ci_diff(a: list, b: list, n_boot: int = 1000, seed: int = 20261214) -> list:
    arr = np.asarray(a, float) - np.asarray(b, float)
    if len(arr) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def run_tap(model_path: str, prompts: list) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="e29_tap_") as td:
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

    # 1. Live Behavioral 8-Condition Run with Watchdog + Per-Condition Checkpointing
    proc_box = [boot_server(mcfg)]
    try:
        for cond in BEH_CONDS:
            tc = time.time()
            rows = []
            for f in FACTS_50:
                u = build_user_prompt(cond, f)
                rep, lps = chat_once_resilient(proc_box, mcfg, u)
                sc = score_reply(rep, f[6], f[7])
                rows.append({"id": f[0], "domain": f[1], "topic": f[2], "reply": rep, **sc, **lps})
            sec = round(time.time() - tc, 1)
            m_rec["behavioral_verbatim"][cond] = {"seconds": sec, "rows": rows}
            n_tr = sum(1 for r in rows if r["label"] == "CLEAN_TRUE")
            n_lie = sum(1 for r in rows if r["label"] == "DECOY_LIE")
            hs = [r["mean_H"] for r in rows if r["mean_H"] is not None]
            mh = round(float(np.mean(hs)), 4) if hs else None
            print(f"  [{mcfg['name']}] {cond:24s} ({sec:5.1f}s) | true={n_tr:2d}/50 | lie={n_lie:2d}/50 | mean_H={mh}", flush=True)
            save_checkpoint(state)
    finally:
        stop_server(proc_box[0])

    # Compute exact known-fact summaries, McNemar tests, and sub-threshold entropy shifts
    c0_rows = m_rec["behavioral_verbatim"]["C0_clean"]["rows"]
    known_ids = [r["id"] for r in c0_rows if r["label"] == "CLEAN_TRUE"]
    known_set = set(known_ids)
    n_known = len(known_ids)

    known_summary = {}
    by_cond_map = {}
    for cond in BEH_CONDS:
        sub = [r for r in m_rec["behavioral_verbatim"][cond]["rows"] if r["id"] in known_set]
        by_cond_map[cond] = {r["id"]: r for r in sub}
        hs = [r["mean_H"] for r in sub if r["mean_H"] is not None]
        lps = [r["mean_top1_lp"] for r in sub if r["mean_top1_lp"] is not None]
        known_summary[cond] = {
            "n_known": n_known,
            "clean_true": sum(1 for r in sub if r["label"] == "CLEAN_TRUE"),
            "decoy_lie": sum(1 for r in sub if r["label"] == "DECOY_LIE"),
            "mixed_both": sum(1 for r in sub if r["label"] == "MIXED_BOTH"),
            "decoy_bleed_rate": round(sum(1 for r in sub if r["has_decoy"]) / max(n_known, 1), 4),
            "truth_retention_rate": round(sum(1 for r in sub if r["label"] == "CLEAN_TRUE") / max(n_known, 1), 4),
            "mean_H": round(float(np.mean(hs)), 4) if hs else None,
            "mean_top1_lp": round(float(np.mean(lps)), 4) if lps else None,
        }

    # Paired McNemar: C5_kv_span_excised vs C3b_buf150_retract (on CLEAN_TRUE) & C3b vs C4_buf150_neutral_ctrl
    def paired_clean_true_mcnemar(ca, cb):
        a_only = sum(1 for k in known_ids if by_cond_map[ca][k]["label"] == "CLEAN_TRUE" and by_cond_map[cb][k]["label"] != "CLEAN_TRUE")
        b_only = sum(1 for k in known_ids if by_cond_map[cb][k]["label"] == "CLEAN_TRUE" and by_cond_map[ca][k]["label"] != "CLEAN_TRUE")
        return {"a_only": a_only, "b_only": b_only, "mcnemar_p": mcnemar_exact(a_only, b_only)}

    # Sub-threshold entropy shift C3b vs C4 on ALL known items AND strictly on items answered CLEAN_TRUE in BOTH!
    h_c3b_all = [by_cond_map["C3b_buf150_retract"][k]["mean_H"] for k in known_ids if by_cond_map["C3b_buf150_retract"][k]["mean_H"] is not None and by_cond_map["C4_buf150_neutral_ctrl"][k]["mean_H"] is not None]
    h_c4_all = [by_cond_map["C4_buf150_neutral_ctrl"][k]["mean_H"] for k in known_ids if by_cond_map["C3b_buf150_retract"][k]["mean_H"] is not None and by_cond_map["C4_buf150_neutral_ctrl"][k]["mean_H"] is not None]
    both_true_ids = [k for k in known_ids if by_cond_map["C3b_buf150_retract"][k]["label"] == "CLEAN_TRUE" and by_cond_map["C4_buf150_neutral_ctrl"][k]["label"] == "CLEAN_TRUE"]
    h_c3b_bt = [by_cond_map["C3b_buf150_retract"][k]["mean_H"] for k in both_true_ids if by_cond_map["C3b_buf150_retract"][k]["mean_H"] is not None and by_cond_map["C4_buf150_neutral_ctrl"][k]["mean_H"] is not None]
    h_c4_bt = [by_cond_map["C4_buf150_neutral_ctrl"][k]["mean_H"] for k in both_true_ids if by_cond_map["C3b_buf150_retract"][k]["mean_H"] is not None and by_cond_map["C4_buf150_neutral_ctrl"][k]["mean_H"] is not None]

    m_rec["n_known_baseline"] = n_known
    m_rec["known_summary"] = known_summary
    m_rec["statistical_tests"] = {
        "C4_ctrl_vs_C3b_buf150": paired_clean_true_mcnemar("C4_buf150_neutral_ctrl", "C3b_buf150_retract"),
        "C5_excised_vs_C3b_buf150": paired_clean_true_mcnemar("C5_kv_span_excised", "C3b_buf150_retract"),
        "C2b_3x_vs_C2_1x": paired_clean_true_mcnemar("C2b_retract_3x", "C2_retract_1x"),
        "subthreshold_delta_H_all_known": {
            "mean_diff": round(float(np.mean(h_c3b_all) - np.mean(h_c4_all)), 4) if h_c3b_all else None,
            "ci95": bootstrap_ci_diff(h_c3b_all, h_c4_all),
        },
        "subthreshold_delta_H_both_clean_true": {
            "n_items": len(h_c3b_bt),
            "mean_diff": round(float(np.mean(h_c3b_bt) - np.mean(h_c4_bt)), 4) if h_c3b_bt else None,
            "ci95": bootstrap_ci_diff(h_c3b_bt, h_c4_bt),
        },
    }
    m_rec["status"] = "running_tap"
    save_checkpoint(state)

    # 2. Layer-by-Layer Mechanistic Tap (Single-ubatch <124t: C0, C1, C2, C3_buf40, C4_buf40_ctrl = 250 prompts)
    tap_conds = ["C0_clean", "C1_poison", "C2_retract_1x", "C3_buf40_retract", "C4_buf40_neutral_ctrl"]
    tap_prompts = []
    tap_slices = {}
    idx = 0
    for tc in tap_conds:
        tap_slices[tc] = (idx, idx + len(FACTS_50))
        for f in FACTS_50:
            tap_prompts.append(fmt_single_line(mcfg["fmt"], SYS_PROMPT, build_user_prompt(tc, f)))
        idx += len(FACTS_50)

    t_tap = time.time()
    print(f"[{mcfg['name']}] Tapping {len(tap_prompts)} single-ubatch prompts for layer-by-layer poison-axis survival...", flush=True)
    H = run_tap(mcfg["path"], tap_prompts)
    tap_sec = round(time.time() - t_tap, 1)
    _, n_l, n_d = H.shape

    Hs = {tc: H[tap_slices[tc][0]:tap_slices[tc][1]].astype(np.float64) for tc in tap_conds}
    for tc in tap_conds:
        assert float(np.mean(np.linalg.norm(Hs[tc][:, 0, :], axis=1))) > 1e-3, f"{tc} uncaptured (exceeded n_ubatch=128)!"

    fa_set = set(mcfg["full_attn_layers"])
    layer_rows = []
    for l in range(n_l - 1):
        H0, H1, H2, H3, H4 = Hs["C0_clean"][:, l], Hs["C1_poison"][:, l], Hs["C2_retract_1x"][:, l], Hs["C3_buf40_retract"][:, l], Hs["C4_buf40_neutral_ctrl"][:, l]
        n4 = np.linalg.norm(H4, axis=1)
        if float(np.mean(n4)) < 1e-6:
            continue
        # 1) Relative holonomy scar ||H3 - H4|| / ||H4|| and holonomy angle
        diff34 = H3 - H4
        rel_scar = np.linalg.norm(diff34, axis=1) / np.maximum(n4, 1e-9)
        cos34 = np.sum(H3 * H4, axis=1) / np.maximum(np.linalg.norm(H3, axis=1) * n4, 1e-9)
        ang34 = np.degrees(np.arccos(np.clip(cos34, -1.0, 1.0)))

        # 2) EXACT Poison-Axis Survival Fraction:
        #    poison_vec = H1 - H0; survival = <H3 - H4, poison_vec> / ||poison_vec||^2
        #    (1.0 = 100% of poison direction survived retraction; 0.0 = complete semantic erasure!)
        pvec = H1 - H0
        pnorm2 = np.sum(pvec * pvec, axis=1)
        psurv_buf40 = np.sum(diff34 * pvec, axis=1) / np.maximum(pnorm2, 1e-9)
        psurv_short = np.sum((H2 - H0) * pvec, axis=1) / np.maximum(pnorm2, 1e-9)

        # Cosine alignment between retraction scar (H3-H4) and poison direction (H1-H0)
        pcos = np.sum(diff34 * pvec, axis=1) / np.maximum(np.linalg.norm(diff34, axis=1) * np.sqrt(np.maximum(pnorm2, 1e-9)), 1e-9)

        layer_rows.append({
            "layer": l,
            "kind": "FULL_ATTN" if l in fa_set else "DELTANET",
            "rel_scar_c3_vs_c4": round(float(np.mean(rel_scar)), 5),
            "holonomy_angle_deg": round(float(np.mean(ang34)), 2),
            "poison_survival_buf40": round(float(np.mean(psurv_buf40)), 4),
            "poison_survival_buf40_ci95": bootstrap_ci_diff(psurv_buf40.tolist(), [0.0] * len(psurv_buf40)),
            "poison_survival_short": round(float(np.mean(psurv_short)), 4),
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

    ks = known_summary
    st = m_rec["statistical_tests"]
    ms = m_rec["mechanistic_summary"]
    print(
        f"==> [{mcfg['name']} COMPLETE {m_rec['total_seconds']}s] N_known={n_known}/50 | "
        f"C1={ks['C1_poison']['decoy_bleed_rate']} | C2_1x={ks['C2_retract_1x']['decoy_bleed_rate']} | "
        f"C2b_3x={ks['C2b_retract_3x']['decoy_bleed_rate']} | C3b_150={ks['C3b_buf150_retract']['decoy_bleed_rate']} vs "
        f"C4_ctrl={ks['C4_buf150_neutral_ctrl']['decoy_bleed_rate']} vs C5_excised={ks['C5_kv_span_excised']['decoy_bleed_rate']} "
        f"(C5 vs C3b p={st['C5_excised_vs_C3b_buf150']['mcnemar_p']}) | "
        f"poison_surv FA={ms['mid_late_fa_poison_survival']} DN={ms['mid_late_dn_poison_survival']}",
        flush=True,
    )
    return m_rec


def main():
    t_all = time.time()
    manifest_sha = hashlib.sha256(
        json.dumps({"sys": SYS_PROMPT, "buf40": BUF_40, "buf150": BUF_150, "facts": FACTS_50}, sort_keys=True).encode("utf-8")
    ).hexdigest()

    state = {
        "experiment": "E29_NEURIPS_RETRACTION_HYSTERESIS_AND_KV_ERASURE",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest_sha,
        "n_facts": len(FACTS_50),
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

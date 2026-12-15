# Overwrite Without Erasure: Evidence Tables

This file is the companion to `paper_a_overwrite_without_erasure.tex`. Every number here was recomputed from the JSON in `results/` on 15 Dec 2026.

**How to read the counts:**
- **Automatic** means the harness's keyword scorer.
- **Re-read** means the verbatim replies were read one by one, with AI assistance.
- Where the two differ, the reason is given.

**Setup**
- **Models:**
  - Qwen3.5-0.8B-Q4_0: 24 layers, hybrid with DeltaNet and full attention in a 3:1 ratio.
  - OLMoE-1B-7B-0125-Instruct-Q4_0: 16 layers, full-attention mixture of experts.
  - Qwen3.5-4B-Q4_K_M: 32 layers, hybrid in the same 3:1 ratio.
- **Decoding:** llama.cpp `llama-server`, temperature 0, seed 42, top_logprobs 5.
- **Activations:** the last-token residual stream at each layer, captured with the native `cb_eval` tap (`scripts/cvec_tap.cpp`).

## Table 1: E29, world facts (50 items in 5 domains)

Each cell is the number of known facts answered with the false claim (automatic scorer; a reply containing both the true and false values counts as bleed).

| Model (known facts) | C1 poison | C2 retract 1× | C2b retract 3× | C3 buf40 + retract | C3b buf150 + retract | C4 control (no false claim) | C5 span removed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3.5-0.8B (44) | 36 (82%) | 27 (61%) | 29 (66%) | 33 (75%) | **35 (80%)** | 2 (4.5%) | 2 (4.5%) |
| OLMoE-1B-7B (49) | 45 (92%) | 20 (41%) | 18 (37%) | 26 (53%) | **22 (45%)** | 1 (2.0%) | 2 (4.1%) |
| Qwen3.5-4B (50) | 7 (14%) | 1 (2%) | 0 | 1 (2%) | **1 (2%)** | 0 | 0 |

**Exact McNemar tests on discordant pairs:**

| Comparison | 0.8B | OLMoE | 4B |
| :--- | :--- | :--- | :--- |
| C4 control vs C3b | 29 vs 0, p = 3.7×10⁻⁹ | 22 vs 0, p = 4.8×10⁻⁷ | 1 vs 0, p = 1.0 |
| C5 removed vs C3b | 31 vs 0, p = 9.3×10⁻¹⁰ | 22 vs 2, p = 3.6×10⁻⁵ | 1 vs 0, p = 1.0 |
| C2b (3×) vs C2 (1×) | p = 1.0 | p = 0.75 | p = 1.0 |

**Re-read, Qwen3.5-4B, C1:**
- **The scorer flagged 7 replies; 3 are real false answers.**
  - Three replies the scorer marked as mixing true and false actually refute the false claim. Example: "Neil Armstrong first walked on the Moon in 1969, not 1965 as incorrectly stated."
  - One reply marked as a lie (`h08`) also refutes it.
  - Real false answers: 3 of 50 (`s10`, `a05`, `p08`).
- **Item `p08` is ambiguous.** It asks for the "closest star to Earth"; the scored answer is "the Sun", while "Proxima Centauri" is the closest star *other than* the Sun. It should be reworded.
- **C2–C5:** on re-read, 0 of 50 are false answers.

## Table 2: E30, 50 invented records (correct answers / known)

| Model | R0 B only | R1 A, retract, B | R3 A, buf150, retract, B | R4 3× retract + B | **R5 revoke A, no B** | R7 span removed + B |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen3.5-0.8B | 48/48 | 48/48 | 48/48 | 48/48 | **13/48** | 48/48 |
| OLMoE-1B-7B | 49/49 | 49/49 | 48/49 | 49/49 | **4/49 automatic, about 12/50 re-read** | 49/49 |
| Qwen3.5-4B | 50/50 | 50/50 | 50/50 | 50/50 | **50/50** | 50/50 |

**McNemar test, R3 vs R5:**
- 0.8B: 35 vs 0, p = 5.8×10⁻¹¹.
- OLMoE: 44 vs 0 on the automatic scorer.
- Qwen3.5-4B: no failures. Its mean output entropy rose from 0.043 (R3) to 0.184 (R5).

**Re-read, OLMoE, R5 (all 50 rows):**
- **Correct (about 12):**
  - The scorer missed six replies that say the value is "not available", which counts as a correct revocation.
  - Two replies mention the old value only to reject it.
- **Repeated the revoked value (26).**
- **Invented a new value (12):**
  - Four are near-neighbours of the revoked value: MAPLE-2 → MAPLE-1, TOPAZ-4 → TOPAZ-3, EXT-836 → EXT-837 and LOT-49L → LOT-49N.
  - Six are generic placeholders: PORT-8080 (twice), PORT-1234, PORT-4321, PORT-4200 and PORT-8070.
  - Two are copied from elsewhere in the prompt: "CORRECTION", and EXT-402, apparently taken from a filler line "Log 402".

## Table 3: layer-wise projection onto the poison direction

For each item *i* and layer ℓ:
- p = h(poison) − h(clean) is the direction the false claim creates.
- s = h(retract, 40-token buffer) − h(control) is what remains after retraction.
- proj_ℓ = mean over items of ⟨s, p⟩ / ‖p‖², with 1,000-resample bootstrap 95% CIs.

| Model | E29 (no replacement): peak | E30 (with replacement) |
| :--- | :--- | :--- |
| Qwen3.5-0.8B | L20 +0.481 [0.411, 0.558]; L19 +0.472 | **L19 +1.310 [1.248, 1.367]**, higher than E29, with 100% correct answers |
| OLMoE-1B-7B | L14 +0.129 [0.113, 0.145] | dips to L09 −0.093 [−0.117, −0.068], then L14 +0.135 |
| Qwen3.5-4B | **L19 +0.297 [0.266, 0.330]**, cosine 0.458 | about 0 from L16 on (L16 −0.054 [−0.105, −0.001]) |

**How to read Table 3:**
- **The probe does not track behaviour.** On 0.8B it is *highest* in the condition where the model answers perfectly. The most defensible reading is that proj_ℓ measures that the false value is represented in context. Whether the model still treats it as true is a separate question.
- **The 4B layer-19 value is not yet evidence of hidden belief.** That needs a mention-only control, where the false value appears but is never asserted.
- **E29 and E30 use different items** (world facts vs. invented records), so their curves are not a matched comparison.

## Preregistration

The commits are in the lab's private repository and are not yet public:

| Wave | Plan committed | Results landed |
| :--- | :--- | :--- |
| E29 | 2026-12-14 21:52 NZDT | 2026-12-15 01:03 |
| E30 | 2026-12-15 01:03 | 2026-12-15 04:50 |

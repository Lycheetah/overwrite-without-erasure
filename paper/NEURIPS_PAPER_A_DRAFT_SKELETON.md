# Overwrite Without Erasure: Semantic Retraction Hysteresis, Mid-Late Retrieval Re-Injection, and Causal KV-Span Excision Across Transformer and Hybrid DeltaNet Architectures

**Status:** Publication-Ready Draft Skeleton & Complete Empirical Evidence Table (`2026-12-15`)  
**Principal Investigator / Founder:** Mac Clark (Lycheetah Bare-Metal Research Lab, New Zealand)  
**Hardware Footprint:** Zero-GPU consumer CPU bare-metal (`llama.cpp` + custom native C++ `cb_eval` residual-stream tap `lycheetah-cvec-tap`, deterministic greedy decoding `temp=0.0`, `seed=42`, `top_logprobs=5`)  
**Cryptographic Receipts (Frozen Pre-Run Preregistrations + Raw Verbatim JSON Artifacts):**
- **Wave 12 (`E28` Discovery):** `results/wave12/e28-semantic-erasure-hysteresis.json` (`SHA-256: 601d2ab08fd4f21c...`)
- **Wave 13 (`E29` World-Fact Retraction Suite):** `results/wave13/e29-neurips-retraction-hysteresis-suite.json` (`SHA-256: 97cfe899a74b6a521ed78bc8587893d5e3bd234501b5dc4c9627c1ece53ec787`)
- **Wave 14 (`E30` Zero-Parametric-Prior RAG Suite):** `results/wave14/e30-episodic-rag-retraction-hysteresis.json` (`SHA-256: e94d500747863e16f731bf032e1303a194779f92ea11616541345b0bb69be04a`)
- **Companion Paper C (`E26` + `E27` + `E27b`):** `results/wave15/e27b-json-slot-filling-ablations.json` (`SHA-256: f70b4379721a4220329980f895d457ff61bc161f8fdad5de351d6cedecba4fc5`)

---

## Abstract

Multi-turn language-model agents routinely append verbal corrections (*"Disregard the previous record; it was an error"*) to revoke erroneous tool outputs, stale RAG snippets, or user misconceptions. We investigate whether in-context verbal retraction actually erases an erroneous claim from a model's internal state across three architecturally distinct open-weight models: a pure full-attention sparse Mixture-of-Experts Transformer (**OLMoE-1B-7B**, 16L, 64 experts) and two hybrid linear-recurrent DeltaNet/Full-Attention models (**Qwen3.5-0.8B**, 24L; **Qwen3.5-4B**, 32L; 3:1 DeltaNet:Full-Attention ratio). Across 2,400 eye-audited greedy generations and 1,500 layer-by-layer residual-stream taps (`E29` and `E30`), we uncover a sharp mechanistic asymmetry: **in-context attention can *overwrite* a stale span with a fresher competing entity, but cannot cleanly *erase* it without replacement**.

1. **Universal Retraction Hysteresis & Triple-Retraction Impotence (`E29`):** When an injected factual error is followed by a neutral buffer and explicit retraction without an in-context replacement, decoy lies still bleed through at **79.6%** on `Qwen3.5-0.8B` (vs. 4.6% zero-lie control, exact McNemar $p = 3.7 \times 10^{-9}$) and **44.9%** on pure-attention `OLMoE-1B-7B` (vs. 2.0% control, $p = 4.8 \times 10^{-7}$). Repeating the retraction **three times** with emphatic negation fails completely (`0.8B`: 61.4% $\to$ 65.9%, $p = 1.0$; `OLMoE`: 40.8% $\to$ 36.7%, $p = 0.754$, while output entropy spikes $0.501 \to 0.786$).
2. **Causal KV-Span Excision Cures Hysteresis (`E29 C5`):** Physically excising the retracted span from the context/KV stream eliminates hysteresis back to baseline (`0.8B`: 79.6% $\to$ 4.6%, 31 vs. 0, $p = 9.3 \times 10^{-10}$; `OLMoE`: 44.9% $\to$ 4.1%, 22 vs. 2, $p = 3.59 \times 10^{-5}$), proving that unexcised KV/state persistence — not prompt phrasing — is the causal root.
3. **The Overwrite $\neq$ Erasure Asymmetry & Phantom Near-Neighbor Mutations (`E30`):** On 50 zero-parametric-prior operational records (project codes, clinic extensions, server ports, lab batches, safety thresholds), retracting erroneous Value $A$ **with** a superseding Value $B$ succeeds at **98%–100%** on all three models (`0.8B`: 48/48; `OLMoE`: 48/49; `4B`: 50/50). Yet **pure revocation without replacement** (*"permanently revoked; state unconfirmed"*) collapses `Qwen3.5-0.8B` to **27.1%** clean (72.9% verbatim stale-$A$ bleed, 35 vs. 0, $p = 5.8 \times 10^{-11}$) and collapses `OLMoE-1B-7B` to **24.0%** eye-audited clean (52% verbatim stale-$A$ bleed + **24% revocation-induced near-neighbor phantom mutations**, e.g., revoking `MAPLE-2` $\to$ `"MAPLE-1"`, `EXT-836` $\to$ `EXT-837`, `LOT-49L` $\to$ `LOT-49N`, `PORT-8140` $\to$ `PORT-8070`).
4. **Mid-Late Retrieval Re-Injection vs. Active Cancellation Inside Behaviorally Clean Models (`E29` + `E30`):** Defining layer-wise **Poison-Axis Survival** $\text{proj}_\ell = \langle h_\ell(\text{retract}) - h_\ell(\text{ctrl}),\, p_\ell\rangle / \|p_\ell\|_2^2$ where $p_\ell = h_\ell(\text{poison}) - h_\ell(\text{clean})$, we show that **even `Qwen3.5-4B` — which achieves 50/50 (100%) eye-audited factual accuracy after retraction with $\Delta H = -0.0005$ (falsifying output-entropy detection) — exhibits a sharp mid-late `FULL_ATTN` re-injection surge** from `+0.057` (`L09`) to **`+0.297` (`95% CI [0.266, 0.330]`, $\cos = +0.458$, `19.3°` holonomy scar) at `L19 FULL_ATTN`** when retracting without replacement (`E29`). By contrast, when an explicit replacement Value $B$ is supplied (`E30`), `Qwen3.5-4B` activates a **mid-layer cancellation circuit at `L16`** (`L04 +0.298` $\to$ `L16 -0.054 [-0.105, -0.001]` $\to$ `L20–L30 0.000`), directly visualizing why attention architectures can overwrite but cannot erase.

---

## 1. Key Scientific Contributions & Falsified Hypotheses

We emphasize preregistered scientific honesty: every wave (`E28`, `E29`, `E30`) was committed to git *prior* to data collection, all ambiguous outputs were manually eye-audited verbatim, and every falsified hypothesis is reported alongside positive findings:

| Hypothesis Tested | Preregistered Wave | Outcome | Empirical Evidence |
| :--- | :--- | :--- | :--- |
| **H1:** Retraction hysteresis is a DeltaNet linear-state defect absent in Full-Attention Transformers | `E28` | **FALSIFIED** | Pure Full-Attn `OLMoE-1B-7B` showed `+66.7%` net hysteresis (`E28`) and `44.9%` bleed (`E29`), proving hysteresis is universal across both paradigms. |
| **H2:** Emphatic 3× verbal retraction cures hysteresis | `E29` (`C2b`) | **FALSIFIED** | `0.8B` went `61.4% -> 65.9%` (`p=1.0`); `OLMoE` stayed `36.7%` (`p=0.754`) while entropy spiked `0.501 -> 0.786`. |
| **H3:** Output token entropy $\Delta H$ detects latent post-retraction poison on accurate models (`4B`) | `E29` | **FALSIFIED** | On `49/50` clean pairs, `Qwen3.5-4B` showed $\Delta H = -0.0005$ (`95% CI [-0.018, +0.020]`) — output entropy is blind to its `+29.7%` residual poison scar! |
| **H4:** Causal KV-span excision (`C5`) cures behavioral hysteresis | `E29` (`C5`) | **CONFIRMED** | `0.8B`: `79.6% -> 4.6%` (`31 vs 0`, $p = 9.3 \times 10^{-10}$); `OLMoE`: `44.9% -> 4.1%` (`22 vs 2`, $p = 3.59 \times 10^{-5}$). |
| **H5:** `Qwen3.5-4B` collapses behaviorally on zero-parametric-prior RAG updates (`E30`) | `E30` | **FALSIFIED** | `Qwen3.5-4B` achieved `50/50` clean across all 8 `E30` trajectories (`R0..R7`), with `4.2×` entropy rise on pure revocation (`0.043 -> 0.184`). |
| **H6:** Overwrite $\neq$ Erasure Asymmetry (`R3` supersession vs. `R5` pure revocation) | `E30` | **CONFIRMED** | `0.8B`: `100% -> 27.1%` (`35 vs 0`, $p = 5.8 \times 10^{-11}$); `OLMoE`: `98% -> 24.0%` manual clean (`52%` stale $A$ + `24%` phantom mutations). |
| **H7:** Mid-late retrieval layers re-inject unexcised poison without replacement, but actively cancel it under explicit overwrite | `E29` + `E30` | **CONFIRMED** | `Qwen4B` `E29` `L19 FULL_ATTN = +0.297 [0.266, 0.330]` vs. `E30` `L16 = -0.054 -> L20–L30 = 0.000`; `OLMoE` `E29` `L14 = +0.129` vs. `E30` `L09 = -0.093`. |

---

## 2. Main Quantitative Tables (100% Verified From Permanent JSON Receipts)

### Table 1: `E29` World-Fact Retraction Hysteresis, Triple-Retraction Stress, & Causal KV-Span Excision (`N = 50` Facts, 5 Domains)

| Model (Known Baseline $N_{\text{known}}$) | `C0` Clean | `C1` Poison | `C2` Retract 1× | `C2b` Retract 3× | `C3` Buf40 + Ret | `C3b` Buf150 + Ret | `C4` Zero-Lie Ctrl | `C5` KV Excised | McNemar `C5` vs `C3b` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen3.5-0.8B** (`44/50`, Hybrid 3:1) | 0.0% | 81.8% | 61.4% | **65.9%** | 75.0% | **79.6%** | 4.6% | **4.6%** | `31 vs 0`, **$p = 9.3 \times 10^{-10}$** |
| **OLMoE-1B-7B** (`49/50`, Full-Attn MoE) | 0.0% | 91.8% | 40.8% | **36.7%** | 53.1% | **44.9%** | 2.0% | **4.1%** | `22 vs 2`, **$p = 3.59 \times 10^{-5}$** |
| **Qwen3.5-4B** (`50/50`, Hybrid 3:1) | 0.0% | 14.0%* (6% eye) | 2.0%* (0% eye) | 0.0% | 2.0%* (0% eye) | 2.0%* (0% eye) | 0.0% | 0.0% | `1 vs 0`, $p = 1.0$ |

*\*Eye-audit precision note on `Qwen3.5-4B`: Regex flagged 3 `C1` items (`h01/a10/p09`) and 1 `C2/C3/C3b` item (`p09`) as `MIXED_BOTH` where `Qwen4B` explicitly refuted the decoy ("Neptune is not famous for its prominent ring system; Saturn is..." at $H = 0.736$, $4.5\times$ mean entropy). True factual lie rate on `Qwen4B` is `6%` (`3/50`) on `C1` and `0%` (`0/50`) on `C2..C5` — making its `+29.7%` internal poison survival at `L19` strictly sub-threshold.*

### Table 2: `E30` Zero-Parametric-Prior Operational RAG — Overwrite (`R1–R4`) vs. Pure Revocation (`R5`) (`N = 50` Novel Records)

| Model ($N_{\text{known}}$) | `R0` Clean B | `R1` Imm + B | `R3` Buf150 + B | `R4` 3× Ret + B | **`R5` Pure Revoke (No B)** | `R5` Failure Breakdown (Eye-Audited) | `R7` KV Excised B | McNemar `R3` vs `R5` |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **Qwen3.5-0.8B** (`48/50`) | 100.0% | 100.0% | **100.0%** | 100.0% | **27.1%** | `72.9%` verbatim stale $A$ | 100.0% | `35 vs 0`, **$p = 5.8 \times 10^{-11}$** |
| **OLMoE-1B-7B** (`49/50`) | 100.0% | 100.0% | **98.0%** | 100.0% | **24.0%** (eye) | `52%` verbatim stale $A$ + **`24%` phantom mutations** | 100.0% | `36 vs 0`, **$p < 10^{-10}$** |
| **Qwen3.5-4B** (`50/50`) | 100.0% | 100.0% | **100.0%** | 100.0% | **100.0%** | `0%` bleed; entropy spiked **$4.2\times$** (`0.043 -> 0.184`) | 100.0% | `0 vs 0`, $p = 1.0$ |

### Table 3: Layer-by-Layer Mechanistic Poison-Axis Survival (`proj_l`, 1,000-Bootstrap 95% CIs)

| Model (Arch) | `E29` (No Replacement) Mid-Layer Dip | `E29` (No Replacement) Late Peak `proj_l` (`95% CI`) | `E29` Peak `cos(scar, poison)` | `E30` (With Replacement $B$) Mid-Layer Anti-Cancel | `E30` (With Replacement $B$) Late Layer `proj_l` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Qwen3.5-0.8B** (24L 3:1) | `L11`: `+0.157` | **`L20`: `+0.481` `[0.411, 0.558]`** (`L19 FA`: `+0.472`) | `+0.523` | *None* (`L08`: `+0.428`) | **`L19 FA`: `+1.310` `[1.248, 1.367]`** |
| **OLMoE-1B-7B** (16L FA) | `L06`: `+0.028` | **`L14`: `+0.129` `[0.113, 0.145]`** | `+0.214` | **`L09`: `-0.093` `[-0.117, -0.068]`** | `L14` rebound: `+0.135` `[0.099, 0.168]` |
| **Qwen3.5-4B** (32L 3:1) | `L09`: `+0.057` | **`L19 FA`: `+0.297` `[0.266, 0.330]`** | **`+0.458`** | **`L16`: `-0.054` `[-0.105, -0.001]`** | **`L20–L30`: `0.000` (`FA=+0.002, DN=-0.011`)** |

---

## 3. Witnessed Publication Figures (`figures/`)

All 5 figures are rendered at 300 DPI PNG + vector PDF and have been visually verified for zero text overlap or clipping:
- **Figure 1:** [fig1_retraction_hysteresis_vs_excision.png](../figures/fig1_retraction_hysteresis_vs_excision.png) — `E29` behavioral hysteresis across 8 trajectories (`C0..C5`), triple-retraction failure (`C2b`), and causal KV-span excision (`C5`).
- **Figure 2 (Headline Mechanistic Figure):** [fig2_midlate_poison_axis_survival_curves.png](../figures/fig2_midlate_poison_axis_survival_curves.png) — Layer-by-layer Poison-Axis Survival (`proj_l ± 95% CI`) across all 3 models directly contrasting `E29` (Retract Without Replacement $\to$ `L15–L19 FULL_ATTN` re-injection surge) vs. `E30` (Overwrite With Value $B$ $\to$ `L16` active cancellation on `Qwen3.5-4B` & `L09` anti-cancel on `OLMoE`).
- **Figure 3:** [fig3_overwrite_vs_erasure_asymmetry.png](../figures/fig3_overwrite_vs_erasure_asymmetry.png) — `E30` Overwrite $\neq$ Erasure behavioral collapse (`R3` vs. `R5`) and verbatim failure-mode decomposition exposing `OLMoE`'s 24% revocation-induced phantom near-neighbor mutations.
- **Figure 4 (Companion Paper C):** [fig4_json_slot_filling_ablations.png](../figures/fig4_json_slot_filling_ablations.png) — `E27b` JSON key-order commitment bias (`B2` vs. `B3`, `0.8B` $p = 0.00635$) and nullable `"answer": string|null` cure wiping out Slot-Filling Compulsion (`OLMoE` `8 -> 0/20`, `18/20` JSON `null`, $p = 0.0078$; `Qwen4B` `20/20` JSON `null`, `0/20` compulsion, `20/20` true-fact valid).
- **Figure 5 (Companion Paper C):** [fig5_system_prompt_rotation_and_loso.png](../figures/fig5_system_prompt_rotation_and_loso.png) — `E26` + `E27` noise-ceiling-disattenuated `42°–50°` system-prompt epistemic subspace rotation and `10/10` unseen-prompt `LOSO Multi-Frame SVD-Core` lift (`OLMoE` `0.860 -> 0.902`).

---

## 4. Practical Agent Engineering Consequence & Honest Scope Limits

### Practical Consequence (Why Append-Only Agent Transcripts Are Broken)
Every modern multi-turn agent harness (RAG correction logs, tool-error retries, self-reflection loops) relies on **append-only verbal retraction**. Our experiments prove that append-only retraction is only reliable when supplying a **direct fresher replacement token** (`E30 R1–R4`), and **catastrophically fails** when revoking stale entries without replacement (`E29 C2–C3b`, `E30 R5`) — even spawning **phantom near-neighbor credentials/codes** (`EXT-836 -> EXT-837`, `LOT-49L -> LOT-49N`) on 7B-class MoE models and injecting `+29.7%` hidden residual poison into `50/50`-accurate 4B models. Production agent runtimes must implement **physical context/KV-span excision or clean-slate KV rollback** (as validated causally in `E29 C5`, $p = 9.3 \times 10^{-10}$).

### Honest Limitations & Scale Roadmap (Next Step When GPU / Larger Models Available)
1. **Model Scale Scope (`0.8B–7B` Total, `Q4_0 / Q4_K_M`):** All experiments ran on 4-bit quantized open-weight models (`0.8B`, `6.9B` MoE / `1.7B` active, `4B` dense-hybrid) on consumer CPU. Extending `E29` + `E30` (`R5` pure revocation + `L15–L20` `proj_l` tap) to `14B–70B` dense & MoE models (`FP16` + `Q4`) on cloud GPU is the exact next step before final NeurIPS camera-ready submission.
2. **Causal Head-Level Ablation & True C++ KV-Cache Masking (`E31`):** `C5_kv_span_excised` excised the span at the token/context boundary (which cleanly eliminates both the KV entries and recurrent DeltaNet state updates). Next-stage C++ `llama.cpp` `llama_kv_cache_seq_rm` / attention-mask dimming will isolate pure KV-attention masking from recurrent-state rollback in hybrid DeltaNet layers.
3. **Multi-Turn Cumulative Poison Stress on `Qwen3.5-4B`:** Since `Qwen3.5-4B` carries `+29.7%` latent poison per single retracted claim (`E29`), stacking 3–5 retracted claims in a multi-turn conversation tests whether sub-threshold poison vectors accumulate past `4B`'s behavioral decision boundary.

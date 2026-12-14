# Overwrite Without Erasure

**Semantic Retraction Hysteresis, Mid-Late Retrieval Re-Injection, and Causal KV-Span Excision Across Transformer and Hybrid DeltaNet Architectures**

*Bare-metal zero-GPU mechanistic & behavioral evidence suite (`E26`--`E30`, `E27b`) from Lycheetah Bare-Metal Research Lab (New Zealand).*

![Layer-by-Layer Mechanistic Anatomy: Mid-Late Poison Re-Injection (E29) vs. Active Cancellation Under Overwrite (E30)](figures/fig2_midlate_poison_axis_survival_curves.png)

---

## Core Empirical Law

Across **3,000+ eye-audited deterministic greedy generations** (`temp=0.0`, `seed=42`, `top_logprobs=5`) and **1,500+ layer-by-layer residual-stream taps** on three architecturally distinct open-weight models (**OLMoE-1B-7B** pure full-attention 64-expert MoE; **Qwen3.5-0.8B** & **Qwen3.5-4B** 3:1 hybrid linear-recurrent DeltaNet/Full-Attention), we establish a sharp mechanistic asymmetry:

> **In-context attention can *overwrite* a stale span with a fresher competing entity, but cannot cleanly *erase* it without replacement.**

1. **Universal Retraction Hysteresis & Triple-Retraction Impotence (`E29`):** When an injected factual error is followed by a neutral buffer and explicit verbal retraction without an in-context replacement, decoy lies still bleed through at **79.6%** on `Qwen3.5-0.8B` (vs. 4.6% length-matched zero-lie control, exact McNemar $p = 3.7\times 10^{-9}$) and **44.9%** on pure full-attention `OLMoE-1B-7B` (vs. 2.0% control, $p = 4.8\times 10^{-7}$). Repeating the retraction **3x** with emphatic negation fails completely (`0.8B`: `61.4% -> 65.9%`, $p=1.0$; `OLMoE`: `40.8% -> 36.7%`, $p=0.754$, while entropy spikes `0.501 -> 0.786`).
2. **Causal KV-Span Excision Cures Hysteresis (`E29 C5`):** Physically excising the retracted span from context restores baseline accuracy (`0.8B`: **`79.6% -> 4.6%`**, `31 vs 0`, $p = 9.3\times 10^{-10}$; `OLMoE`: **`44.9% -> 4.1%`**, `22 vs 2`, $p = 3.59\times 10^{-5}$).
3. **Overwrite vs. Pure Revocation Asymmetry & Phantom Near-Neighbor Mutations (`E30`):** On 50 zero-parametric-prior operational records (project codes, clinic extensions, server ports, lab batches, safety thresholds), retracting erroneous Value `A` **with** a superseding Value `B` succeeds at **98%--100%** on all 3 models (`0.8B`: `48/48`, `OLMoE`: `48/49`, `4B`: `50/50`). Yet **pure revocation without replacement** (*"permanently revoked; state unconfirmed"*) collapses `Qwen3.5-0.8B` to **27.1%** clean (`72.9%` verbatim stale-`A` bleed, $p = 5.8\times 10^{-11}$) and collapses `OLMoE-1B-7B` to **24.0%** eye-audited clean (`52%` verbatim stale-`A` + **`24%` revocation-induced near-neighbor phantom mutations**: revoking `MAPLE-2` produced `"MAPLE-1"`, `TOPAZ-4` -> `"TOPAZ-3"`, `EXT-836` -> `EXT-837`, `LOT-49L` -> `LOT-49N`, `PORT-8140` -> `PORT-8070`).
4. **Mid-Late Retrieval Re-Injection Inside 50/50-Accurate `Qwen3.5-4B` (Figure 2 above):** Even when `Qwen3.5-4B` answers **50/50 (100%)** world facts accurately after retraction with zero output-entropy shift ($\Delta H = -0.0005$, `95% CI [-0.018, +0.020]`), `L19 FULL_ATTN` still re-injects **`+29.7%` of the exact poison direction** (`95% CI [0.266, 0.330]`, $\cos = +0.458$, `19.3°` residual holonomy scar). Supplying an explicit replacement Value `B` (`E30`) engages an active **`L16` cancellation circuit** (`+0.298 -> -0.054 -> 0.000`).

---

## Key Figures

### Figure 1: Behavioral Retraction Hysteresis, 3x Failure, & Causal KV-Span Excision (`E29`)
![E29 Behavioral Hysteresis vs Causal KV-Span Excision](figures/fig1_retraction_hysteresis_vs_excision.png)

### Figure 3: Zero-Prior RAG Overwrite vs. Pure Revocation & Phantom Mutations (`E30`)
![E30 Overwrite vs Pure Revocation Asymmetry](figures/fig3_overwrite_vs_erasure_asymmetry.png)

### Companion Structured-Output & Prompt-Geometry Findings (`E26`, `E27`, `E27b`)
- **Figure 4 (`E27b` JSON Slot-Filling Compulsion):** Placing `"answer"` before `"premise_valid"` collapsed `Qwen3.5-0.8B` false-premise flagging `18/20 -> 8/20` ($p = 0.00635$). Making `"answer"` nullable (`string | null`) wiped out compulsive hallucinations completely on both **`OLMoE-1B-7B`** (`18/20` JSON `null`, $p = 0.0078$, `0/20` compulsion, `20/20` true-fact valid) and **`Qwen3.5-4B`** (`20/20` JSON `null`, `0/20` compulsion, `20/20` true-fact valid, `0.00` vs `1.00` confidence), while exposing the honest `<1B` union-type boundary on `0.8B`.
- **Figure 5 (`E26` + `E27` System-Prompt Rotation):** System prompts rotate epistemic probe subspaces by **`42°--50°`** (noise-ceiling disattenuated; `67°--73°` raw, $p = 0.005$ vs 200-perm null). Leave-One-System-Prompt-Out (`LOSO`) Multi-Frame `SVD-Core` beats single-frame transfer `10/10` (`OLMoE` `0.860 -> 0.902`).

| JSON Schema Ablations (`E27b`) | System-Prompt Rotation & LOSO SVD-Core (`E26`/`E27`) |
| :---: | :---: |
| ![E27b JSON Slot-Filling Ablations](figures/fig4_json_slot_filling_ablations.png) | ![E26/E27 System-Prompt Rotation](figures/fig5_system_prompt_rotation_and_loso.png) |

---

## Preregistered Falsifications (Reported Honestly)

Every wave was preregistered prior to data collection and manually eye-audited verbatim. Hypotheses that failed are kept front and center:

| Initial Hypothesis | Wave | Outcome | Empirical Result |
| :--- | :---: | :---: | :--- |
| Retraction hysteresis is DeltaNet-specific | `E28` | **FALSIFIED** | Pure full-attention `OLMoE-1B-7B` showed `44.9%` bleed (`E29`) and `76%` revocation failure (`E30 R5`). |
| Repeating retraction 3x cures bleed | `E29` | **FALSIFIED** | `0.8B`: `61.4% -> 65.9%` ($p=1.0$); `OLMoE`: `40.8% -> 36.7%` ($p=0.754$). |
| Output entropy $\Delta H$ catches sub-threshold poison on `4B` | `E29` | **FALSIFIED** | `Qwen3.5-4B` $\Delta H = -0.0005$ (`[-0.018, +0.020]`) despite `+29.7%` residual poison survival. |
| `Qwen3.5-4B` collapses behaviorally on single-record zero-prior RAG | `E30` | **FALSIFIED** | `Qwen3.5-4B` achieved `50/50` clean across `R0..R7` (with `4.2x` entropy surge `0.043 -> 0.184` on `R5`). |
| Pure 4-anchor scalar re-centering fixes system-prompt probe drift | `E26` | **FALSIFIED** | Cut mean drift `81%--93%` yet failed frozen `balAcc@p95` on `2/3` models due to `42°--50°` rotation. |

---

## Repository Contents & Cryptographic Verification

- **`paper/paper_a_overwrite_without_erasure.tex`** — Overleaf-ready LaTeX preprint draft linking directly to `figures/fig1..fig3.pdf`.
- **`paper/NEURIPS_PAPER_A_DRAFT_SKELETON.md`** — Full markdown draft with exact quantitative tables and failure-mode breakdowns.
- **`figures/`** — All 5 camera-ready figures (`300 DPI PNG` + vector `PDF`).
- **`results/`** — Exact raw JSON receipts with all verbatim generations, logprob entropies, statistical tests, and layer-by-layer activations (`SHA256SUMS.txt` included).
- **`scripts/`** — Reproducible Python experiment harnesses (`e26`--`e30`, `e27b`), figure renderer (`render-neurips-figures.py`), and native C++ `llama.cpp` `cb_eval` activation tap (`cvec_tap.cpp`).

### Verify Receipt Integrity & Re-Render All Figures Locally
```bash
sha256sum -c results/SHA256SUMS.txt
python3 scripts/render-neurips-figures.py
```

---

## Honest Scope Limits & Scaling Roadmap

All measurements in this release were collected on 4-bit quantized open-weight models (`0.8B`--`7B` total parameters) on consumer CPU hardware (`llama.cpp` deterministic greedy decoding). Immediate next milestones:
1. **Multi-Turn Cumulative Poison Stacking on `Qwen3.5-4B` (`E31`):** Testing whether stacking 3--5 retracted claims pushes `4B`'s `+29.7%` sub-threshold scar over its behavioral decision boundary.
2. **True C++ KV-Cache Attention Masking:** Isolating pure KV attention suppression (`llama_kv_cache_seq_rm`) from recurrent DeltaNet state rollback.
3. **14B--70B Cloud GPU Replication:** Replicating `E29` + `E30` (`R5` pure revocation and mid-late `proj_l` curves) across larger dense and MoE models (`FP16` and `Q4`).

---

## Citation

```bibtex
@misc{clark2026overwrite,
  title  = {Overwrite Without Erasure: Semantic Retraction Hysteresis, Mid-Late Retrieval Re-Injection, and Causal KV-Span Excision Across Transformer and Hybrid DeltaNet Architectures},
  author = {Clark, Mac and Lycheetah Bare-Metal Research Lab},
  year   = {2026},
  url    = {https://github.com/Lycheetah/overwrite-without-erasure}
}
```

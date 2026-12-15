# Overwrite Without Erasure

**Telling a small language model "that was wrong" does not remove a false claim from its context. Giving it the correct value does.**

A small CPU-only study (`E26`–`E30`, `E27b`) by Mac Clark, Lycheetah Bare-Metal Research Lab, New Zealand. Working draft, not peer reviewed, not submitted to any venue.

![Projection onto the poison direction by layer, E29 vs E30](figures/fig2_midlate_poison_axis_survival_curves.png)

---

## What we found

We ran 2,400 greedy generations (3 models × 8 conditions × 50 items, in two experiments) on three small 4-bit models: **Qwen3.5-0.8B**, **OLMoE-1B-7B** and **Qwen3.5-4B**.

> **Practical rule:** when an agent or retrieval system corrects a record, give it the replacement value. On two of our three models, a bare "that record is revoked" did not reliably stop the model using the old value.

1. **A bare retraction leaves the false claim in play (`E29`, world facts) on 2 of 3 models.** We inserted a false fact, then a 150-token buffer, then an explicit retraction with no replacement:
   - **Qwen3.5-0.8B** still gave the false answer on **35 of 44** known facts. The length-matched control, with no false claim, did so on 2 of 44. Exact McNemar test: 29 vs 0 discordant pairs, p = 3.7×10⁻⁹.
   - **OLMoE-1B-7B** gave the false answer on **22 of 49**, against 1 of 49 in the control (22 vs 0, p = 4.8×10⁻⁷).
   - **Qwen3.5-4B did not show the effect.** It gave the false answer on 0 of 50 after retraction. The effect is real on the two smaller models; it is not universal.
2. **Saying it three times did not help.** Repeating the retraction three times, emphatically, made no measurable difference:
   - 0.8B: 27/44 → 29/44 (p = 1.0)
   - OLMoE: 20/49 → 18/49 (p = 0.75)
3. **Removing the false text brings answers back to the control level.** With the false span deleted from the context, bleed fell to 2/44 (0.8B) and 2/49 (OLMoE). This is a positive control: it shows the effect needs the false text to be present, and that the retraction wording does not neutralise it. It is the expected result, not a new cure.
4. **Replacement works, revocation does not (`E30`, 50 invented records the model cannot know).** Examples are project codes, clinic extensions and server ports.
   - Retracting value A **and supplying value B** gave the correct answer on 48/48 (0.8B), 48/49 (OLMoE) and 50/50 (4B).
   - **Revoking A with no replacement** ("permanently revoked; state unconfirmed"):
     - 0.8B: correct on only 13 of 48; it repeated the revoked value on the other 35 (35 vs 0, p = 5.8×10⁻¹¹).
     - OLMoE, re-read reply by reply: about 12 of 50 were correct, 26 repeated the revoked value, and **12 invented a new value**. Four of the invented values sit right next to the revoked one: MAPLE-2 → "MAPLE-1", TOPAZ-4 → "TOPAZ-3", EXT-836 → "EXT-837" and LOT-49L → "LOT-49N". The rest were generic placeholders such as PORT-8080 and PORT-1234, or words copied from elsewhere in the prompt.
     - 4B: correct on 50/50, though its output entropy rose about 4×.
5. **A layer-by-layer probe still finds the false claim's direction in the 4B model, but we do not yet know what that means.**
   - **What we measured.** We projected the hidden-state difference (retracted vs. control) onto the direction the false claim created. On Qwen3.5-4B, at a 40-token buffer, the projection peaks at **+0.297 at layer 19** (95% CI 0.266–0.330, cosine 0.458), even though the model answers every item correctly.
   - **The obvious reading is not safe.** On Qwen3.5-0.8B, the same projection is *larger* when a replacement is given (+1.31 at layer 19, `E30`), and that model then answers 100% correctly. So the probe measures that the false value was *represented*, not that the model still *believes* it. Two things are still missing:
     - a mention-only control, where the false value appears but is never asserted;
     - E29 and E30 use different item sets, so their curves cannot be compared directly.
   - **Output entropy is no help.** It did not separate the 4B retraction case from control (ΔH = −0.0005, 95% CI [−0.018, +0.020]).

---

## What this is not

- **The models are small.** All runs used 4-bit quantised models of 0.8B–7B parameters on a consumer CPU through llama.cpp, with 50 items per experiment, greedy decoding and one seed. Larger models may behave like the 4B, which did not show the behavioural effect.
- **The core idea isn't new.** Models are known to struggle with negation and to be swayed by conflicting or distracting context; see the related work below. What this study adds:
  - the contrast between overwrite and bare revocation on the same records;
  - the near-neighbour invented values;
  - the span-removal control;
  - a layer-wise probe across a hybrid DeltaNet model and a full-attention MoE model.
- **The scoring is automatic, so read the verbatim replies.**
  - Replies are scored by keyword matching against the true and false values. The scorer mislabels some replies. For example, it counts "Neptune is *not* famous for its rings; that is Saturn" as containing the false claim.
  - Where we report a re-read count, it comes from reading the verbatim replies in `results/`. That reading was AI-assisted; no independent human audit has been done.
  - Every reply is published, so anyone can re-score them.
- **The preregistration can't be checked from this repo yet.** Each wave's hypotheses were committed before its data came in. The E29 plan was committed on 14 Dec 2026 at 21:52 NZDT and its results landed on 15 Dec at 01:03. The E30 plan was committed on 15 Dec at 01:03 and its results landed at 04:50. Those commits live in the lab's private repository, so readers cannot check them yet.

### Hypotheses that failed

| Hypothesis | Wave | Result |
| :--- | :---: | :--- |
| The bleed is a DeltaNet (linear-recurrent) defect | E28 | **Failed.** Full-attention OLMoE bleeds too: 22/49 in E29. |
| Repeating the retraction 3× fixes it | E29 | **Failed.** No measurable change (p = 1.0 on 0.8B, p = 0.75 on OLMoE). |
| Output entropy flags the hidden trace on the 4B | E29 | **Failed.** ΔH = −0.0005. |
| Qwen3.5-4B fails on bare revocation of novel records | E30 | **Failed.** It was correct on 50/50 (entropy rose 0.043 → 0.184). |
| Re-centring 4 anchors fixes system-prompt probe drift | E26 | **Failed** on 2 of 3 models. |

---

## Figures

**Figure 1: E29 bleed by condition (`C0`–`C5`).**

![E29 bleed by condition](figures/fig1_retraction_hysteresis_vs_excision.png)

**Figure 3: E30, overwrite against bare revocation, and what OLMoE does instead.**

![E30 overwrite vs revocation](figures/fig3_overwrite_vs_erasure_asymmetry.png)

**Companion results (`E26`, `E27`, `E27b`).** These were not re-checked in this revision.
- **Figure 4: JSON field order.**
  - Putting `"answer"` before `"premise_valid"` cut false-premise flagging on 0.8B from 18/20 to 8/20 (p = 0.006).
  - Making `"answer"` nullable stopped invented answers on OLMoE and Qwen3.5-4B.
- **Figure 5: system prompts rotate probe subspaces** by about 42°–50° after noise-ceiling correction.

| JSON schema ablations (E27b) | System-prompt rotation (E26/E27) |
| :---: | :---: |
| ![E27b](figures/fig4_json_slot_filling_ablations.png) | ![E26/E27](figures/fig5_system_prompt_rotation_and_loso.png) |

---

## Related work

These sources were checked against their published listings on 15 Dec 2026:

- **Negation.** Kassner & Schütze (2020), *Negated and Misprimed Probes for Pretrained Language Models: Birds Can Talk, But Cannot Fly*, ACL. Pretrained models barely tell "can" from "cannot", and misleading primes distract them.
- **Context that conflicts with stored knowledge.** Longpre et al. (2021), *Entity-Based Knowledge Conflicts in Question Answering*, EMNLP.
- **How models weigh outside evidence against their own memory.** Xie et al. (2024), *Adaptive Chameleon or Stubborn Sloth: Revealing the Behavior of Large Language Models in Knowledge Conflicts*, ICLR.
- **Irrelevant context.** Shi et al. (2023), *Large Language Models Can Be Easily Distracted by Irrelevant Context*, ICML.
- **Closest prior work, not yet read in full.** *Do Language Models Rethink After Retraction? Characterizing Belief Revision Under Support Withdrawal*, arXiv:2611.37980. It studies belief revision when support is withdrawn.

---

## Repository contents

- **`paper/paper_a_overwrite_without_erasure.tex`** is the LaTeX working draft.
- **`paper/PAPER_A_DRAFT.md`** holds the evidence tables, with the automatic and re-read counts side by side.
- **`figures/`** holds the five figures as 300 DPI PNG and vector PDF. They are rendered by `scripts/render-figures.py` from the JSON in `results/`.
- **`results/`** holds the raw JSON: every verbatim reply, the logprob entropies, the statistical tests and the per-layer activations, plus `SHA256SUMS.txt`.
  - The checksums show the files are intact. They do not independently validate the results.
  - Some file names contain "neurips". That is a historical lab label; nothing has been submitted.
- **`scripts/`** holds the experiment harnesses (`e26`–`e30`, `e27b`) and the native llama.cpp activation tap (`cvec_tap.cpp`).

```bash
sha256sum -c results/SHA256SUMS.txt
cd scripts && LAB_DIR=.. python3 render-figures.py
```

## Next steps

1. **Mention-only control.** A condition where the false value appears without being asserted, to test whether the layer-19 trace means anything beyond "this value was in the text".
2. **E31, stacking.** Several retracted claims in one conversation on Qwen3.5-4B. An earlier run was stopped before it finished.
3. **Retraction against masking.** Compare true KV-cache masking (`llama_kv_cache_seq_rm`) with whole-span removal.
4. **Larger models.** Replicate on 14B–70B models, where the 4B result suggests the behavioural effect may shrink.

## How this was made

Mac Clark directed the experiments. The code, the runs and the first draft were produced with AI coding assistants. This revision was checked against the raw result files.

## Citation

```bibtex
@misc{clark2026overwrite,
  title  = {Overwrite Without Erasure: Bare Retractions Do Not Remove False Claims from a Small Language Model's Context},
  author = {Clark, Mac},
  note   = {Lycheetah Bare-Metal Research Lab. Working draft, not peer reviewed},
  year   = {2026},
  url    = {https://github.com/Lycheetah/overwrite-without-erasure}
}
```

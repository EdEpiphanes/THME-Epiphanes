<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Epiphanes model: design review, 28 November 2026

Status: **draft for the owner**. Ticket THME-3110. A design review before any build: the picture is `scripts/generate_epiph_design.py`
(stills only), the measured evidence is `docs/research/epiph-testbed-findings.md` entries 6 to 10.

## 1. The design

Every block keeps its own weight format; each block's output is converted to one common stream format at the block boundary (the
"Epiphanes format"). Roles: encoder (unique, pinned 8-bit); decision maker (router reading the common stream); looped core (the weakest
layers, shared); experts (unique, low-bit, one format each); advisor (exit and confidence); decoder (unique, pinned). Upper floor: context
window, retrieval, sliding-window KV with compaction, embedded rules.

Frame for drawings and arithmetic: SmolLM2-1.7B (24 layers, hidden 2048). Design arithmetic, not a measurement: 15 stored layers run as 24,
about 767 MB stored against 3,423 MB at 16-bit (4.5x); per token about 1.0 GB read against 3.4 GB (3.4x), because a shared core is read
again every pass; KV at 32k about 1.6x smaller, not 2.2x, because experts keep their own KV.

## 2. Opus advisor review (read-only; tags: measured here, literature, guess; no licence was checked online)

Ranked risks and the alternative chosen for each:

| # | Risk | Alternative | Status |
| :--- | :--- | :--- | :--- |
| 1 | Full quantisation-aware training of 1.7B needs about 27 GB on a 16 GB card; post-hoc ternary and binary are unusable here | Train on SmolLM-135M; for 1.7B use block-wise PTQ plus LoRA healing (EfficientQAT, QA-LoRA) | Adopt: 135M is the training frame |
| 2 | XNOR and popcount need binary activations; LLM binary work keeps 8-bit activations and uses table kernels (BitNet b1.58, T-MAC, bitnet.cpp); binary was the worst regime here | Nested bit-plane codes: pass k reads the top planes (Any-Precision LLM, Matryoshka Quantization) | Adopt for test; drop XNOR as a separate block type |
| 3 | Whole-block experts with their own KV break later tokens' KV and batching | FFN-only experts sharing attention, or static per-layer allocation | Adopt FFN-only; static solver stays |
| 4 | Looping saves storage, not decode time or bandwidth | Roofline of bytes read per token before any loop claim | Computed above; loop only if E4 passes |
| 5 | An int8 residual stream clips on massive activations | Keep the stream f16 or f32 | Adopt |
| 6 | Native context of SmolLM2-1.7B is 8k, so 18k to 32k needs RoPE extension (YaRN) first | Defer compaction beyond native context | Defer |

Cut: XNOR kernels, hand rules steering a gradient-trained router, a vector store inside the model spec, whole-block experts, looped core on
1.7B unless E4 passes. Keep: f16 common stream, phase P4 (ties Lloyd-Max here but nests well), ternary with training, static solver.

## 3. Experiments, with pass and fail

| Id | Test | Pass | Result |
| :--- | :--- | :--- | :--- |
| E1 | Cascade: per-pass formats on D1, post-hoc | Coarse-to-fine beats the reversed order by 0.03 nats or more | **Failed as proposed; precise-first wins by 0.18 to 0.40 nats** (entry 10) |
| E2 | Router oracle on 135M (per-token best expert, no training) | Oracle beats best static allocation by 0.10 nats or more at equal bits | **Invalid as run**: the target-aware oracle selects noise (extra loss below zero). Replaced by E2b below (entry 13) |
| E2b | Router that may only use entropy or position, held-out windows | Routed beats static by 0.05 nats or more, interval above 0 | **Failed**: best gap +0.029 [+0.008, +0.047]; router and FFN experts dropped, static allocation kept (entry 13) |
| E3 | Sliding window with sinks vs full KV at 8k, passkey test | Perplexity within 3% at window 2k | Not run |
| E5-pre | Do mid-loss windows gain at least 0.03 nats more from extra training than random windows? | Gap 0.03 or more, interval above 0 | **Failed**: -0.001 [-0.006, +0.003]; E5 dropped (entry 12) |
| E4 | Loopability: block-influence ranking, one shared copy for 3 adjacent layers on 135M | At most 0.15 nats before healing | **Failed**: best triple +0.635 nats, ranked pick +1.62; every triple above 0.50, so no looped core on the pretrained frame (entry 11) |

## 4. Bridge candidates (licences unverified; check before copying)

StreamingLLM, H2O, SnapKV (KV); Mixture-of-Recursions, Huginn, Relaxed Recursive Transformers (looping); Any-Precision LLM (nested codes);
T-MAC and bitnet.cpp (low-bit kernels); QuIP#, AQLM, HQQ (quantisation). LayerSkip is CC-BY-NC: do not copy.

## 5. Decisions for the owner

Owner accepted 1 and 2 on 28 November 2026 (135M is the training frame; "precise first, nested code" is the working hypothesis), and
delegated 3 and 4 and the self-training question to the Opus advisor, who ruled as follows (guess unless tagged; nothing re-verified online):

| # | Ruling | Reverse if |
| :--- | :--- | :--- |
| 3 | **Accept** FFN-only experts, shared attention, one format per expert. Condition: an expert inside the looped core uses the nested code | E2 finds per-token FFN choice gains under 0.10 nats over the best static allocation: drop experts, keep the static solver |
| 4a | **Cut** XNOR and popcount as a block type; binary lives only as the first bit-plane of the nested code | A trained branch with 1-bit activations stays within 0.10 nats of the same branch with 8-bit activations |
| 4b | **Cut** the in-model vector store; keep a drawn port | E3 fails the passkey test at window 2k |
| 4c | **Cut** rule-steered routing; keep a deterministic allowed-transition mask, built after a router exists | The mask leaves at least 0.05 nats of the oracle gap that a rule then closes |
| 5 | **Defer** self-training: keep it as a drawn plane, build nothing. First a no-training check, E5-pre: do mid-band windows (33rd to 67th percentile of per-window loss) lose at least 0.03 nats more than random windows, paired bootstrap excluding 0? Pass: run E5 as written. Fail: drop E5 | E5 passes and an exact-answer task set (cloze) exists |
| 6 | **Order:** E4, then E5-pre, then E2, then a trained precise-first nested branch on a looped 135M (needs a per-pass quantisation hook and a layer-schedule option in the trainer) | E4 needs more than a day of new code: run E5-pre first |

First experiment (tomorrow): **E4, post-hoc, no training.** SmolLM-135M in float32, WikiText-2 test re-tokenised with the SmolLM tokenizer,
fixed 1,024-token windows. Rank layers by block influence (1 minus the cosine between a layer's input and output). Candidates: every adjacent
triple i, i+1, i+2 for i from 1 to 27 (layers 0 and 29 stay unique), replaced by three uses of the middle layer's weights; control: delete two
of the three. Pass: the top-ranked triple costs at most 0.15 nats per token with the 95% bootstrap upper bound at most 0.20. Fail: all triples
above 0.15; if the best is at most 0.50, run one 3,000-step healing branch; if all above 0.50, keep loops for models trained from scratch.
Also record whether the best of the 27 is within 0.03 nats of the influence-ranked pick. Note: the weights are in the Hugging Face cache, not in
the worktree folder (which holds only config.json).

1. Is 135M the frame for all trained tests, with 1.7B for drawings and post-hoc checks only?
2. Replace the "cheap first" cascade with "precise first, nested code" as the working hypothesis?
3. Experts as FFN-only with shared attention?
4. Cut XNOR blocks, the in-model vector store and rule-steered routing for now?

## 6. Training plane: self-training blocks from Dr. Zero (arXiv 2601.07055), proposed

Self-training is a loop around the model during training, not a block in the forward pass; it sits on its own plane next to the control
plane. Mapping of the paper's pieces (authors' method; our reading, untested):

| Dr. Zero piece | Role in the Epiphanes design | Note |
| :--- | :--- | :--- |
| Proposer writes questions | Teacher (hosted teacher, test-only, text stays local) or a seed-text generator | A 135M model cannot propose useful questions itself |
| Solver answers | The looped model | |
| Reward (n-k)/(n-1) for questions of middling difficulty | Advisor-style difficulty gauge: sample n attempts, k correct; keep lessons the student half-solves | Needs exact-answer tasks; first version is cloze and short completions |
| HRPO: baseline grouped by hop count | Baseline grouped by loop count, because pass count changes the difficulty of a token | Evaluate at the trained loop count (agreement paper, 2610.31943) |
| Alternate rounds | Branch-train, re-select, repeat | Reuses our trained-branch trainer |

Cheapest first experiment (E5, no teacher): from per-window losses of D1 on training text, train a 3,000-step branch on windows from the
middle loss band versus random windows at equal tokens. Pass: the mid-band branch beats random by 0.03 nats or more with the interval
excluding 0. Not run. Limits of the paper: short-form verifiable QA at 3B and 7B only; no small models, no quantisation, no loops.

## 7. 4D chess movement rules: advisor ruling (29 November 2026): park as vocabulary, keep the pawn rule

Haiku tabled the pieces (rook 8 directions, bishop 24, unicorn 32, dragon 16, queen and king 80, knight 48, pawn forward plus 6 capture directions; sources: a 4D chess game page and the Dragonchess article read,
others unverified). The Opus advisor mapped four axes (layer depth, block or expert, weight format, loop pass) and ruled:

- **Axes in our design:** depth is real; the expert axis is gone (router and FFN experts dropped, entry 13); format is real but fixed per layer (entry 14); loop pass is real only in models trained from scratch (entry 11).
- **Moves that already exist elsewhere:** rook on depth = layer skipping (deleting two adjacent layers costs a median +0.44 nats, entry 11); rook on pass = loops (about 0.07 nats per P4 pass, entry 8); rook on format
  = precision switching (precise first wins by 0.18 to 0.40 nats, entry 10); king and queen = per-token routing (+0.029 nats, entry 13); pawn promotion = early exit (not measured).
- **Real structure:** the pawn rule, "depth only forward and precision never increases with depth", which is precise-first as a constraint. **Metaphor only:** knight, unicorn, dragon, piece symmetry, captures.
- **Transition mask:** not as a per-token router mask (the router's whole upside was 0.029 nats). As a static constraint on the allocator: possibly.
- **Tests (not run):** (1) add the pawn rule to the conditional front-to-back allocator and score it at 2.5 bits against naive "P4 on the first layers" (+4.65 post-hoc); pass: better by 0.3 nats or more, fail: within 0.1 nats;
  a pass would still need one healing run; (2) logit lens early exit on SmolLM-135M, pass: 20% of tokens exit by layer 20 at 0.05 nats or less extra, expected to fail without training.
- **Cut:** queen, king and knight routing, any move on the expert axis, backward depth moves on pretrained frames, any 4D symmetry claim, the "mega router". Licences of MoD, MoR, Huginn, Relaxed Recursive Transformers, CALM,
  Any-Precision LLM and Matryoshka Quantization were not confirmed; LayerSkip is CC-BY-NC.

**Pawn-rule test result (29 November 2026): FAIL.** Allocator constrained to non-increasing precision, 2.5 bits: +5.33 nats held-out against naive P4-first +4.65 (needed 0.3 better, fail line 0.1). The constraint adds nothing beyond the naive split. Data: `pawn_smollm135m.json`.

## 8. Method: Lean Six Sigma and Kaizen for the advisor and the learner, proposed

Both loops (the advisor that picks designs, the learner that heals or self-trains) run as one small improvement cycle instead of one-off experiments.

| Idea | In this project | Status |
|---|---|---|
| Define, Measure, Analyse, Improve, Control (DMAIC) | Define: one metric, extra nats per token against the healed float control. Measure: paired bootstrap with a stated ±. Analyse: per-layer ± (`testbed_layer_denoise.py`). Improve: one change. Control: ledger row plus a pass or fail line fixed in advance. | Used already; ledger file not added |
| Measure the noise first (gauge study) | A result smaller than its ± is noise. Pass and fail lines are written in units of ±, and a second seed is spent only on results within 0.1 nats of a line. | Rule adopted |
| Defects per million, sigma level | Not used: our metric is continuous, so ± replaces it. | Skipped on purpose |
| Control chart | Track each healed run's step-1000 extra nats in the ledger; a point outside the previous ± band means the recipe changed, not luck. | Proposed |
| Kaizen (small steps, plan-do-check-act) | One change per cycle: plan (hypothesis plus line), do (fastest test), check (± against the line), act (keep, revert, or record negative). Fast tests first (post-hoc), healing runs only for survivors. | Used already |
| Jidoka (stop the line on a defect) | `--abort-if-slower-than` stops a run that is too slow; a run with step-0 loss above the control is flagged rather than trusted. | Implemented for speed only |
| Waste (muda) | Idle GPU, concurrent jobs that change timings, repeated measurements of the same thing. One measurement at a time; queue scripts wait on the status file. | Used already |

**Advisor loop:** each proposal carries a metric, a ± budget and a pass line before the run; the advisor reads only the ± table and the ledger, not raw logs.

**Learner loop:** each self-training round (proposer, solver, pass-rate reward) is one PDCA cycle with a held-out check; a round that does not beat the previous round's ± band is reverted, not kept.

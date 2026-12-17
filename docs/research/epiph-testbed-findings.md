<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# .epiph testbed: findings

One entry per experiment. A formula or parameter suggested by a result is labelled **Proposed** until a second,
separately registered experiment confirms it. Plan and registered settings: `docs/research/epiph-testbed-plan.md`.

## 1. Arm A (scratch), baseline checkpoint series, 28 November 2026

**What was run.** The registered settings of the plan: Pythia-14M shape, random initialisation, seed 1234, WikiText-103
train (118.7M Pythia ids), 12,000 steps of 32 windows of 1,024 tokens, checkpoint every 1,000 steps. Each checkpoint was
packed as `.epiph` (each recording the previous one as its parent) and measured with `thme evaluate` on the committed
WikiText-2 test tokens (sha256 973595d9..., the same file as every earlier Pythia-14M report), GPU path (f16 weights).
Report: `docs/benchmarks/epiph-testbed/data/arm_a_checkpoints.json`. The owner had a lightweight game open on the same
GPU; perplexity does not depend on GPU load and no timings are claimed.

**Result.** Test perplexity of the unmodified checkpoint:

| Step | 0 | 1,000 | 2,000 | 4,000 | 6,000 | 8,000 | 10,000 | 12,000 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WikiText-2 test perplexity | 50,689.5 | 157.4 | 107.2 | 72.2 | 63.0 | 59.0 | 56.6 | **55.2** |

- The random model starts at about the vocabulary size (50,689 against 50,304 tokens), as it should.
- The gain per 1,000 steps shrinks from 50 perplexity points (steps 1,000 to 2,000) to about 1 (steps 11,000 to 12,000);
  the curve is still falling at the end, so 12,000 steps is not a converged model.
- Training-curve loss (WikiText-103 validation text) and test perplexity (WikiText-2 test text) are different corpora and
  are not compared to each other.
- THME on the GPU agrees with Hugging Face on a smoke checkpoint of the same shape (largest logit difference 0.0010 against
  a limit of 0.005); the final checkpoint was not separately cross-checked.

**Not comparable.** The pretrained Pythia-14M has perplexity 114.3 on the same test file, but it was trained on the Pile, a different
corpus, so 55.2 does not mean the testbed model is a better model. It is evidence that in-domain training on a small corpus
gives a lower WikiText-2 perplexity at this size, nothing more.

**Proposed parameters or formulas.** None yet. This series is the input for the gate, allocator and PS-16 experiments.

## 2. Arms B (Pythia start) and C (bytes), checkpoint series, 28 November 2026

**What was run.** The same registered settings as entry 1 (12,000 steps, 32 windows of 1,024 tokens, seed 1234, checkpoint
every 1,000), measured the same way. Arm B starts from the published Pythia-14M weights; arm C is the same shape with a
256-entry vocabulary reading raw UTF-8 bytes (sequences of 2,048 bytes, micro-batch 4, no tokenizer). Arm C was measured
on the bytes of the WikiText-2 test text (the same text as the WikiText-103 test set) with a 2,048-byte window. The GPU
was free during measurement. Data: `docs/benchmarks/epiph-testbed/data/arm_b_checkpoints.json` and `arm_c_checkpoints.json`.

**Result.**

| Arm | Step 0 | Step 4,000 | Step 8,000 | Step 12,000 | WikiText-103 validation loss at 12,000 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| A scratch (perplexity per token) | 50,689.5 | 72.2 | 59.0 | 55.2 | 3.716 nats per token |
| B Pythia start (perplexity per token) | 114.3 | 58.6 | 50.8 | **47.9** | 3.593 nats per token |
| C bytes (perplexity per byte) | 268.6 | 3.12 | 2.93 | 2.857 | 1.048 nats per byte |

- **Check of the chain.** B at step 0 gives 114.29, the same number as the pretrained Pythia-14M in every earlier report,
  so packing and measuring change nothing.
- **B against A.** Starting from Pythia's weights ends lower (47.9 against 55.2) and is ahead at every checkpoint, but the
  gap shrinks from 84 points at step 1,000 to about 7 at step 12,000. Both curves are still falling.
- **C against A and B, tokenizer-free.** C's final result is 1.514 bits per byte. Converting the token arms by the byte count
  of the same text (287,159 test tokens, 1,287,656 bytes, so 0.2230 tokens per byte) gives about 1.290 bits per byte for A and
  1.245 for B. This conversion assumes the token file covers exactly the bytes of the test file; treat it as approximate to a
  few percent until the token count is checked against the byte count. On this basis C is worse than A and B, as expected for
  a model with 1.26M parameters (A and B have 14.07M, mostly embeddings) that sees less than half the context (2,048 bytes against about 4,600 bytes in 1,024 tokens).
- The engine measures a tokenizer-less checkpoint without any change: pack, verify and evaluate worked, and the first value
  (2.857 per byte at step 12,000) matches the training run's validation loss (1.048 nats, e^1.048 = 2.85).

**Not claimed.** C is not a fair size match to A and B: its parameter count is 11 times smaller. Differences between arms mix
data history (B), tokenizer (C) and capacity; they do not isolate the effect of the math.

**Proposed parameters or formulas.** None yet.

**Also in this entry's change.** `thme evaluate` reports now carry `window_nll`, a list of (summed loss, scored tokens) per
window, the input for paired per-block losses (gate, block partition, PS-16). Reports from before this change lack it.

## 3. S0: post-hoc fake quantisation of arm A, no training, 28 November 2026

**What was run.** `scripts/testbed_s0.py` on arm A's final checkpoint (step 12,000). For each of the six layers, and then
layers 1 to 4 together, the four weight matrices of the layer (attention QKV and output, MLP in and out; 0.79M weights per
layer) were replaced by a quantised copy, one regime at a time, with no training. Regimes: ternary (dead zone 0.7 E|w|,
scale per 1,024 weights), binary (sign plus a scale per 1,024, with a residual of rank 0, 8 or 32), four phase layouts
(adjacent weight pairs as radius and angle: P1 3-bit angle, group radius; P2 3-bit angle and 1-bit radius; P3 4-bit
angle, group radius; P4 4-bit angle and 2-bit radius) and a plain 2-bit scalar control with the Gaussian-optimal step.
Measured in PyTorch (float32 weights, eager attention) on the WikiText-2 test tokens (281 windows of 1,024). The
unquantised baseline measured 55.183, the same as `thme evaluate` (55.184), so the screening and the engine agree.
Bits per weight are computed from the formulas (scale cost included, embeddings and output head not touched).
Report: `docs/benchmarks/epiph-testbed/data/s0_arm_a.json`. Screening values only: numbers for a report should be
re-measured with `thme evaluate` on exported folders (CPU F32).

**Result** (test perplexity, baseline 55.18):

| Regime | bits per weight | layer 0 | layer 1 | layer 2 | layer 3 | layer 4 | layer 5 | layers 1 to 4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ternary | 1.60 | 103.2 | 85.6 | 84.5 | 90.6 | 81.5 | 82.4 | 380.7 |
| binary, rank 0 | 1.02 | 523.9 | 108.6 | 105.7 | 120.5 | 117.7 | 129.5 | 797.7 |
| binary, rank 8 | 2.35 | 275.2 | 80.0 | 81.5 | 87.0 | 102.7 | 89.9 | 374.9 |
| binary, rank 32 | 6.35 | 104.8 | 66.3 | 68.4 | 72.2 | 77.7 | 71.1 | 170.5 |
| 2-bit scalar (control) | 2.02 | 79.4 | 75.9 | 72.8 | 76.0 | 69.9 | 70.1 | 190.8 |
| phase P1 (3-bit angle, group radius) | 1.52 | 101.5 | 106.0 | 120.3 | 109.2 | 103.5 | 103.5 | 586.5 |
| phase P2 (3-bit angle, 1-bit radius) | 2.02 | 74.2 | 71.1 | 72.9 | 79.7 | 71.4 | 73.5 | 179.6 |
| phase P3 (4-bit angle, group radius) | 2.02 | 95.6 | 99.2 | 121.2 | 104.0 | 95.1 | 92.6 | 584.9 |
| phase P4 (4-bit angle, 2-bit radius) | 3.02 | 58.5 | 57.6 | 57.9 | 58.6 | 59.5 | 57.6 | 70.9 |

**Readings** (what the numbers show, no more):
- Damage adds up across layers. Ternary costs 26 to 35 points per middle layer alone, but 325 points when layers 1 to 4
  are all ternary. This is the same non-additivity the paper reports for the allocator (section 12.2) seen on a trained
  model.
- At about 2 bits per weight, phase P2 is level with the 2-bit scalar control: better on layers 0 and 1, level on
  layer 2, worse on layers 3, 4 and 5 (by 1.5 to 3.7), and better on layers 1 to 4 together (179.6 against 190.8).
  Not a decisive win.
- Radius precision matters more than angle precision at the same rate: P3 (4-bit angle, group radius) is far worse than
  P2 (3-bit angle, 1-bit radius) at 2.02 bits. A single radius per 1,024 weights throws away the magnitude information.
- P4 at 3.02 bits is close to lossless on single layers (+2 to +4) and +15.7 on layers 1 to 4. There is no 3-bit scalar
  control yet, so P4's advantage over a plain 3-bit quantiser is not established.
- Binary with rank 0 is the worst regime, and layer 0 is by far the most fragile layer for binary (523.9). The last layer
  is also somewhat worse (129.5) than layers 1 to 4 (105.7 to 120.5). This supports pinning the boundary layers (paper
  7.6), most strongly for the first layer; for ternary the last layer is not more fragile (82.4).
- Binary with a residual rank of 32 reaches the control's quality only at 6.35 bits per weight, because at width 128 the
  residual costs far more than the signs.

**Against the advisor's pre-registered prediction** (ternary on all middle layers adds more than 100 points; falsified if
less than 20): 380.7 against 55.2 is +325.5, so the prediction held.

**Not claimed.** One checkpoint, one corpus, post-hoc quantisation with no training and no calibration. Weights outside the
four matrices per layer, and the embeddings and head (about 92% of parameters), were not touched, so none of this is a
size saving. The ordering of regimes may change after quantisation-aware training, which is what the branches test.

**Next, from this result.** Add a 3-bit scalar control and a 1.6-bit control (ternary is the natural one) so each regime is
compared at its own rate; repeat on arm B; then re-measure the reported rows through `thme evaluate`.

**Proposed parameters or formulas.** None yet.

## 4. S0 repeated with matched controls, arms A and B, 28 November 2026

**What was run.** Entry 3's procedure with three more controls, so every regime is compared at its own rate: a 3-bit scalar
control (eight uniform levels, Gaussian-optimal step), a 3-level control at ternary's rate with no dead-zone rule, and the 2-bit
control of entry 3. The script also counts the share of ternary and binary codes that change when the float32 weights are first
rounded to float16 (the effect reported in arXiv 2610.07853). Arm A (baseline 55.18) and arm B (baseline 47.89, Pythia start),
both at step 12,000. Reports: `docs/benchmarks/epiph-testbed/data/s0_arm_a.json` and `s0_arm_b.json`. Screening values in
PyTorch float32, no training.

**Result** (test perplexity with layers 1 to 4 quantised together; the per-layer values are in the report files):

| Rate | Regime | Arm A, layers 1 to 4 | Arm B, layers 1 to 4 |
| :--- | :--- | ---: | ---: |
| 3.02 bits | scalar, 8 levels (control) | 87.2 | 75.9 |
| 3.02 bits | phase P4 (4-bit angle, 2-bit radius) | **70.9** | **66.3** |
| 2.02 bits | scalar, 4 levels (control) | 190.8 | 228.5 |
| 2.02 bits | phase P2 (3-bit angle, 1-bit radius) | **179.6** | **204.0** |
| 1.60 bits | scalar, 3 levels (control) | 423.9 | 519.9 |
| 1.60 bits | ternary (dead zone 0.7 E\|w\|) | **380.7** | 527.8 |
| 1.02 bits | binary, rank 0 | 797.7 | 1,637.8 |

**Readings.**
- **Phase P4 against the 3-bit scalar control.** Over layers 1 to 4 together, the extra perplexity above baseline is 15.7
  (P4) against 32.0 (control) on arm A, and 18.4 against 28.0 on arm B. On single layers the two are close (arm A, layers 1 to 4 alone: 57.6 to
  59.5 for P4, 59.1 to 62.6 for the control). So the advantage of the polar form shows when several layers are quantised at
  once, which is the case that matters. This answers the open point in entry 3.
- **Phase P2 against the 2-bit control** is better on layers 1 to 4 together on both arms (179.6 against 190.8, and 204.0
  against 228.5), mixed on single layers.
- **Ternary against its matched 3-level control.** Level on single layers; the dead-zone rule is 10% lower on arm A over layers
  1 to 4 (380.7 against 423.9) and level on arm B (527.8 against 519.9). The dead zone is not a clear gain here.
- **f16 cast.** Ternary codes that change after rounding to float16: 0.01% (1 weight in 10,000) for post-hoc ternary, none for
  binary. The 0.8 to 1.8% reported for released ternary checkpoints is for trained latent weights exported through bf16; it
  does not appear for our float32 weights rounded to float16. Reported numbers should still be taken on the CPU float32 path.
- **Arm B is more fragile** than arm A under every regime (for example binary rank 0 on layers 1 to 4: 1,637.8 against 797.7),
  and its layers 3 and 5 are the sensitive ones. It was trained on a different corpus, so this may be about the model's history
  rather than its architecture.

**Not claimed.** One checkpoint per arm, post-hoc, no training, matched controls only at three rates. The phase P4 layout is a
candidate from the advisor's list, not a tuned design; the 3-bit scalar control is a plain uniform quantiser, not the best 3-bit
method (for example one with learned scales). Embeddings and head are untouched.

**Proposed parameters or formulas.** None yet. Candidate for a registered follow-up: phase layouts at 3 bits per weight with
different angle/radius splits (4+2, 3+3, 5+1) against the 3-bit scalar and a learned-scale 3-bit control, repeated on arm B
and after quantisation-aware branches.

## 5. Layer damage adds up in log-perplexity, not in perplexity (from the S0 data), 28 November 2026

**What was looked at.** The S0 reports of entries 3 and 4 (arms A and B, 11 regimes each). For each regime: the extra
cross-entropy of quantising layers 1 to 4 together, ln(PPL_joint / PPL_base), against the sum of the extra cross-entropy of
quantising each of those layers alone. No new run; this is a second reading of committed data (`s0_arm_a.json`, `s0_arm_b.json`).

**Result.** Joint divided by sum, in log-perplexity: between 0.86 and 1.15 for all 22 combinations (arm A 0.86 to 1.12, arm B
0.88 to 1.15; ternary 1.10 and 1.15, 3-bit scalar 1.11 and 1.04, phase P4 1.11 and 1.13). The same ratio in plain perplexity
points runs from 1.22 to 4.44 (ternary 2.68 on arm A, 3.56 on arm B). The ratio is below 1 only for the three worst regimes
(binary rank 0, phase P1, phase P3), where the loss is already near its ceiling and cannot add up further.

**Reading.** On these two models the damage from quantising several layers is close to additive in cross-entropy (nats) and
strongly super-additive in perplexity. The paper (section 12.2) reports that ternary effects are not additive, with a
sum of +1,509 and a joint of +15,877,276 perplexity; that was stated in perplexity points and the models differ, so this does
not contradict it, but it says the non-additivity may largely be the exponential in the unit of measurement.

**Proposed** (not confirmed): the allocator's per-layer cost should be the extra cross-entropy in nats, with the joint cost
about the sum of the layer costs, ΔCE(S) ≈ γ · Σ ΔCE(ℓ) over ℓ in S, γ ∈ [0.86, 1.15] here. Confirmation is registered before it
runs: (1) the same ratio on arm D1 and its Llama control (new architecture), (2) on arm C (bytes), (3) on arm A at steps 4,000
and 8,000, (4) with two or three layers quantised in different subsets, not only layers 1 to 4. It is confirmed if γ stays in
[0.8, 1.25] in at least 90% of these cases, and falsified if it exceeds 1.5 for any regime that does not sit at the loss ceiling.

**Not claimed.** One quantiser family, post-hoc, no training; the ceiling effect is argued, not measured; and four layers of a
six-layer model is a narrow test of additivity.

## 6. S0 with paired block-bootstrap intervals, matched Lloyd-Max control and three checkpoints, 28 November 2026

**What was run.** S0 again on arm A (steps 4,000, 8,000, 12,000) and arm B (step 12,000), with per-window losses saved, then
`scripts/testbed_s0_stats.py` (moving-block bootstrap, blocks of 10 windows, 2,000 resamples, seed 1234). New controls: a
Lloyd-Max 3-bit quantiser (8 levels per group of 1,024 weights, 3.125 bits) and the phase splits 3+3 and 5+1. Numbers are in
nats of extra cross-entropy per token, layers 1 to 4 quantised together, 95% interval in brackets. Post-hoc, float32 PyTorch
screening, not yet re-measured through `thme evaluate`.

| Comparison (test minus control, negative = test better) | A step 4,000 | A step 8,000 | A step 12,000 | B step 12,000 |
| :--- | :--- | :--- | :--- | :--- |
| Phase P4 (3.02 bits) vs 3-bit scalar | -0.148 | -0.204 | -0.207 | -0.134 |
| Phase P4 vs Lloyd-Max 3-bit | -0.014 [-0.019, -0.009] | -0.013 [-0.018, -0.009] | -0.001 [-0.008, +0.005] | +0.006 [+0.001, +0.012] |
| Phase 3+3 vs P4 | +0.055 | +0.143 | +0.145 | n/a here |
| Phase 5+1 vs P4 | +0.324 | +0.510 | +0.581 | n/a here |
| Phase P2 (2.02 bits) vs 2-bit scalar | -0.101 | -0.028 | -0.060 | see data |
| Ternary vs 3-level control | -0.088 | -0.136 | -0.108 | see data |

**Reading.**
1. P4 beats the plain 3-bit scalar everywhere, but against a non-uniform Lloyd-Max control at the same rate the edge is small
   (0.013 to 0.014 nats at steps 4,000 and 8,000, gone at 12,000, reversed slightly on arm B). Phase as built is about as
   good as a good non-uniform scalar at 3 bits; it is not clearly better.
2. Of the 3-bit splits, 4+2 is best by a clear margin on every checkpoint; 5+1 is far worse (the 1-bit radius loses most).
3. Ternary's dead-zone rule beats the matched 3-level control at all three arm A checkpoints.
4. Additivity (entry 5) holds at the earlier checkpoints too: gamma for P4 is 1.03 (step 4,000), 1.04 (8,000), 1.11 (12,000);
   ternary 1.09, 1.13, 1.10; only binary rank 8 at step 4,000 sits above 1.2 (1.24 [1.20, 1.28]). Items (1) and (3) of
   entry 5's registered confirmation are partly met for arm A; D1, arm C and subset tests are still to run.

**Proposed parameters or formulas.** Unchanged from entry 5. Phase 4+2 is the layout to carry forward; 3+3 and 5+1 are dropped.

**Not claimed.** One training seed per arm; post-hoc only; the f16-cast code-flip counts are in the JSON but not summarised;
the reported numbers are not yet re-measured through `thme evaluate` on CPU F32.

## 7. S0 on D1 (looped) and its Llama control, 28 November 2026

**What was run.** The fast S0 set (8 regimes) on `arm-loop/step-012000` (D1: 1 prelude + 1 shared layer x4 + 1 coda, exported
as 6 layers with equal copies) and `arm-llama/step-012000` (same shape, 6 unique layers), same WikiText-2 test windows, same
bootstrap as entry 6. In D1 "layer 1 alone" quantises one loop pass only; "layers 1 to 4" quantises the shared layer in all
four passes. Post-hoc, float32, screening values.

| | Llama control | D1 |
| :--- | :--- | :--- |
| Unquantised test perplexity | 53.48 | 63.92 (+20%) |
| Layers 1-4 phase P4 (3.02 bits) | 68.6 (x1.28) | 85.3 (x1.33) |
| Layers 1-4 3-bit scalar | 80.9 | 94.2 |
| Layers 1-4 Lloyd-Max 3-bit | 74.4 | 85.9 |
| Layers 1-4 ternary | 402.9 (x7.5) | 508.2 (x7.9) |
| Layers 1-4 binary rank 8 | 504.6 (x9.4) | 934.3 (x14.6) |
| P4 minus Lloyd-Max, nats/token [95%] | -0.081 [-0.090, -0.071] | -0.006 [-0.015, +0.002] |
| Ternary minus 3-level control | +0.058 (worse) | +0.207 (worse) |
| gamma (joint/sum), P4 | 1.14 [1.12, 1.17] | 1.57 [1.54, 1.61] |
| gamma, ternary | 1.11 | 2.21 |

**Reading.**
1. The shared layer costs 20% perplexity at full precision (matches the 0.143 nat validation gap). Under 3-bit phase it is
   no more fragile than the control in ratio terms (1.33 vs 1.28); under binary it is clearly more fragile.
2. On the SwiGLU Llama shape phase P4 beats the Lloyd-Max control (-0.081 nats), unlike the GPT-NeoX arms (entry 6). The
   ternary dead-zone rule that beat its control on arm A loses to the 3-level control on both Llama-shaped models. Both rules
   are architecture-dependent here.
3. **Additivity (entry 5) fails for the looped model:** gamma 1.57 to 2.31 for every regime, above the registered 1.5 limit,
   while the Llama control stays at 1.08 to 1.25. The explanation first offered here (the same error repeated in every pass) is NOT supported; see entry 8. Consequence: for looped
   layers the allocator should cost the shared layer once (quantise the shared weights, measure that), not sum per-pass costs.

**Proposed.** Entry 5's additivity holds only for layers with independent weights; for a shared layer used n times, cost the
shared tensor as one unit. The registered confirmation for entry 5 is therefore partly met (arm A steps, Llama control within
[0.8,1.25] except P2 at 1.25 to 1.29) and partly falsified for tied weights.

**Not claimed.** D2 (distilled) was stopped at step 5,000 after running 6x slower than D1 (GPU memory pressure suspected, not
confirmed); its checkpoint is not evaluated. One seed; post-hoc only; D1 is quantised per exported copy, not as one tied tensor.

## 8. Damage grows about linearly with the number of quantised passes; D1 is not special (correction to entry 7), 28 November 2026

**What was run.** `scripts/testbed_s0_growth.py`: quantise layers 1..k for k = 1 to 4 (in D1 these are k loop passes of the one
shared layer; in the Llama control they are k different layers), four regimes, extra cross-entropy in nats per token.
Note: the exported D1 copies are equal, so quantising all four copies is the same as quantising the one shared tensor; entry
7's caveat about "per exported copy" was wrong in effect.

| Phase P4 (3.02 bits), nats per token | k=1 | k=2 | k=3 | k=4 |
| :--- | :--- | :--- | :--- | :--- |
| D1 (looped) | 0.061 | 0.130 | 0.200 | 0.289 |
| Llama control | 0.038 | 0.081 | 0.145 | 0.249 |

Lloyd-Max 3-bit: D1 0.046, 0.126, 0.205, 0.295; Llama 0.045, 0.093, 0.222, 0.330. Ternary: D1 0.36, 0.88, 1.50, 2.07; Llama
0.37, 0.90, 1.67, 2.02.

**Reading.** Damage grows roughly in proportion to k in both models (about 0.07 nats per pass for P4 in D1). At k=4, D1 is
within 16% of the control for P4, and slightly better for Lloyd-Max 3-bit and ternary. So the D1 gamma of 1.57 to 2.3 in
entry 7 came from the single-layer terms (a later pass quantised alone costs less than it adds inside the whole group), not
from errors compounding. For a shared layer, a usable cost is about (number of passes) x (cost of one pass), measured on the
shared tensor. Entry 5's registered additivity check is reported as: holds for the Llama control, and D1 shows linear growth
in k; "gamma" computed from single layers is the wrong test for tied weights.

**Proposed** (not confirmed): allocator cost of a tied layer used n times = n x (damage of quantising it in one pass); confirm
on a second D1 seed or the branch checkpoints.

## 9. Trained branches from D1: straight-through quantisation of the shared layer, 28 November 2026

**What was run.** From D1 step 12,000, 3,000 more steps (batch 32 x 1,024, lr 3e-4 with 100 warm-up and cosine to 10%, weight
decay 0, seed 1234), with the shared layer's seven linear weights fake-quantised (straight-through estimator; blended in over
the first 500 steps; latent weights kept in float). Control: the same 3,000 steps with no quantisation. Only the shared layer is
quantised; the first and last layers, embeddings and head stay float. Test perplexity on the committed WikiText-2 tokens,
float32 PyTorch (screening value; not re-measured through `thme evaluate`). One seed each.

| Model | Val loss at step 3,000 | Test perplexity | vs control | Post-hoc (no training) |
| :--- | :--- | :--- | :--- | :--- |
| D1 start (step 12,000) | 3.834 | 63.92 | | |
| Continuation, full precision (control) | 3.806 | 62.30 | 1.00 | |
| Branch, phase P4 (3.02 bits) | 3.930 | 69.27 | x1.11 | x1.37 (85.3) |
| Branch, ternary (1.6 bits) | 4.132 | 83.45 | x1.34 | x8.2 (508) |

**Reading.**
1. Training recovers most of the damage: P4 closes about two thirds of its loss gap (0.314 to 0.106 nats), ternary about
   86% (2.10 to 0.29 nats).
2. P4 ends 11% above the control, outside the 5% we set as good and inside "recovers half or more"; the validation loss was
   still falling at step 3,000 (3.9556 to 3.9304 over the last 1,000 steps), so more steps may close more.
3. Ternary with a trained branch on a looped model is usable (x1.34), where post-hoc it was not (x8).
4. The control itself improved (63.92 to 62.30), so the extra 3,000 steps are not free of benefit; the fair comparison is to the
   control, as above.

**Not claimed.** One seed; one layer group (the shared layer) only; no Lloyd-Max or scalar branch yet, so this does not show
that phase beats a good scalar when trained; test perplexity is screening-grade.

## 10. Mixed formats across loop passes: the first pass is the sensitive one (E1 of the design review), 28 November 2026

**What was run.** `scripts/testbed_pass_schedule.py`, post-hoc (no training), on the exported D1 (layers 1 to 4 are the four passes of one
shared layer, each copy quantised with its own format) and on the Llama control (four different layers). Formats: binary rank 8 (2.59 bits),
ternary (1.60), phase P4 (3.02), and a nested phase read in which a coarse pass quantises the already-quantised fine weights again (angle
3 or 2 bits, radius 1 bit). Extra cross-entropy in nats per token on the committed WikiText-2 tokens; screening values, one seed.

| D1 schedule (pass 1 to 4) | Mean bits | Extra nats | Reversed order | Extra nats |
| :--- | :--- | :--- | :--- | :--- |
| binary, binary, ternary, ternary | 2.09 | +2.03 | ternary, ternary, binary, binary | +1.81 |
| ternary, ternary, phase, phase | 2.31 | +1.05 | phase, phase, ternary, ternary | +0.65 |
| binary, binary, phase, phase | 2.80 | +1.32 | phase, phase, binary, binary | +0.97 |
| nested fine, fine, coarse, coarse | 2.52 | +0.64 | coarse, coarse, fine, fine | +0.82 |
| nested fine, fine, coarser, coarser | 2.27 | +1.07 | coarser, coarser, fine, fine | +1.40 |
| all passes phase P4 | 3.02 | +0.29 | | |

**Reading.** The registered pass criterion for the "cheap passes first, precise passes later" idea (coarse-to-fine beats the reversed
order) is **not met**: on D1 the precise-first order is better in every pair, by 0.18 to 0.40 nats. The first pass is the most
sensitive, which matches the single-layer result in entry 8 (pass 1 alone costs more than passes 3 or 4 alone). On the Llama control
(independent layers) the order effect is within about 0.08 nats, so it is a property of the looped passes. Post-hoc, any binary or ternary
pass is costly, so these numbers say nothing yet about trained versions.

**Proposed** (not confirmed): precise first, cheap later: spend the bits on the early passes of a looped core. A nested code (later passes
read fewer bits of the same stored code) keeps one stored copy; the trained version needs a per-pass quantisation hook in the trainer.

**Not claimed.** Post-hoc only; nested coarse reads are re-rounding, not a stored bit-plane layout; one seed; 14M model.

## 11. E4: layers of pretrained SmolLM-135M are not interchangeable (loopability, post-hoc), 29 November 2026

**What was run.** `scripts/testbed_e4_loopability.py` on SmolLM-135M (30 layers, hidden 576, float32, eager attention) with WikiText-2 test re-tokenised with
its tokenizer (token file SHA-256 matches its metadata; 297 windows of 1,024 tokens, baseline perplexity 19.80). For each adjacent triple (i, i+1, i+2),
i from 1 to 26 (layers 0 and the last two stay unique; the review text said 1 to 27 but also kept layer 29 unique), the outer two layers were overwritten
with the middle layer's weights (three uses of one layer). Control: delete the outer two. Block influence per layer is 1 minus the mean cosine between a layer's
input and output hidden states on 16 windows. Extra nats per token, paired block bootstrap (blocks of 10, 2,000 resamples). Post-hoc, no training, one model.

| Result | Value |
| :--- | :--- |
| Best triple by measured cost (layers 4 to 6) | +0.635 nats per token (perplexity about 37.4) |
| Triple ranked first by block influence (layers 2 to 4) | +1.62 nats, 95% upper bound +1.74 |
| Median over 26 triples: share / delete two | +1.23 / +0.44 nats |
| Worst triple (layers 1 to 3) | +8.06 nats |
| Does the influence ranking find the best triple? | No (picked +1.62; best is +0.635) |

**Registered rule outcome: FAIL.** The top-ranked triple costs far more than 0.15 nats, and every triple costs more than 0.50 (best +0.635), so the review's rule applies:
drop the looped core on a pretrained frame and keep loops for models trained from scratch (like D1). Deleting two layers costs less than sharing them (median 0.44 against
1.23 nats): pretrained layers are not interchangeable without healing.
Block influence also mis-ranks: layer 0 scores 0.94 and layers 2 to 5 about 0.015 to 0.019, yet sharing there is among the worst.

**Not claimed.** The best triple (+0.635) is only 0.135 above the 0.50 line where the review allowed one healing branch; a healed result was not run. One model, one
corpus, perplexity only; no downstream task. The influence ranking was computed on 16 windows.

## 12. E5-pre: mid-difficulty windows do not gain more from extra training than random windows, 29 November 2026

**What was run.** `scripts/testbed_e5pre.py`. Test windows were banded by D1's per-window loss at step 12,000; the gain is D1's loss minus the full-precision continuation's
loss at step 3,000 of the entry 9 control, per token on the same 281 windows. Mid band is the 33rd to 67th percentile (93 windows, loss 4.03 to 4.37 nats). Paired block bootstrap.
Windows are test windows, so this is a diagnostic only: nothing was trained on them.

| Band | Gain (nats per token) |
| :--- | :--- |
| Low-loss third | 0.032 |
| Mid third | 0.0246 |
| High-loss third | 0.0207 |
| All windows | 0.0258 |
| Mid minus all | -0.0012, 95% interval [-0.0058, +0.0027] |

**Registered rule outcome: FAIL** (needed at least +0.03 with the interval above 0). The easy windows gained most, the hard ones least; nothing favours the middle.
Per the review, E5 (a 3,000-step mid-band branch) is dropped, which saves a training run. This does not test Dr. Zero's pass-rate reward, which needs exact-answer tasks;
the self-training plane stays deferred.

**Not claimed.** One model, 3,000 extra steps, test windows only (band chosen from one loss measurement, so regression to the mean is possible).

## 13. E2 and E2b: a per-token choice of FFN format gains almost nothing over a static allocation, 29 November 2026

**E2 as registered was invalid.** `scripts/testbed_e2_router_oracle.py` on SmolLM-135M (FFN weights of layers 1 to 28 quantised one layer and one format at a time, phase P4 3.02 bits or
ternary 1.60 bits; per-token loss change measured; damage taken as additive in nats, entries 5 and 8). The unrestricted oracle, which sees each token's true loss and picks per token which
layers are ternary, beat the best static allocation by 2.1 to 2.6 nats per token and its extra loss went below zero (down to -1.8 nats against the unquantised model). That is selecting noise:
per-token quantisation effects have random sign, and an oracle that sees the target always wins. The 0.10-nat rule was therefore passed trivially and says nothing about a real router.
The oracle numbers are kept in `docs/benchmarks/epiph-testbed/data/e2_smollm135m.json` and are not evidence.

**E2b, the fair version** (`scripts/testbed_e2b_feature_router.py`; rule set before running: routed beats static by at least 0.05 nats per token on held-out windows, bootstrap interval above 0).
A router may use only a signal visible before the token: the entropy of the model's own prediction, or the position in the window. Tokens are binned into four bins by that signal; the
allocation is chosen per bin on even windows and judged on odd windows, against one static allocation chosen on the even windows. Extra nats per token against the unquantised model:

| Ternary share (mean bits) | Static | Routed by entropy | Routed by position | Gap, entropy [95%] | Gap, position [95%] |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 25% (2.66) | +0.617 | +0.611 | +0.608 | +0.006 [+0.004, +0.009] | +0.009 [+0.002, +0.016] |
| 50% (2.31) | +0.854 | +0.850 | +0.841 | +0.004 [+0.001, +0.008] | +0.013 [+0.006, +0.022] |
| 75% (1.95) | +1.131 | +1.108 | +1.103 | +0.024 [+0.007, +0.038] | +0.029 [+0.008, +0.047] |

**Registered rule outcome: FAIL** (largest gap 0.029 against a needed 0.05). The gains are real (intervals above 0) but tiny: 1 to 3% of the quantisation damage.
Ruling 3's reversal condition (per-token FFN choice gains little over a static allocation) is met: **drop the router and FFN experts for now, keep the static per-layer allocation.**
For scale, all layers P4 costs +0.414 and all ternary +7.4 nats post-hoc, so the format choice per layer matters far more than the choice per token.

**Not claimed.** Two formats only, entropy and position as the only signals, four bins; additivity assumed (about 1.1); post-hoc, one model, perplexity only. A trained router with richer
features could do better; this test does not exclude that, it shows the cheap signals do not.

## 14. Static per-layer allocation on pretrained SmolLM-135M: the additive cost model fails in the joint regime, 29 November 2026

**What was run.** `scripts/testbed_allocator.py`, post-hoc, no training. Layers 1 to 28 (whole layers: attention and FFN) quantised one layer and one format at a time (ternary 1.60 bits,
phase P2 2.02, scalar 2-bit 2.02, phase P4 3.02, Lloyd-Max 3-bit 3.12); cost = extra nats per token on 100 even-indexed WikiText-2 windows. A dynamic program chose one format per layer
under a mean-bit budget by summing those costs. The chosen assignment, uniform formats and naive splits (P4 on the first or the last k layers, ternary elsewhere) were then applied for real
and scored on the 148 held-out odd-indexed windows. Baseline held-out loss 2.976 nats per token (perplexity 19.6).

| Scheme (mean bits) | Extra nats, held out | Additive prediction |
| :--- | :--- | :--- |
| Uniform P4 (3.02) | **+1.378** | |
| Uniform Lloyd-Max 3-bit (3.12) | +2.826 | |
| Uniform ternary (1.60) | +10.98 | |
| Uniform scalar 2-bit / phase P2 (2.02) | +11.75 / +12.66 | |
| Allocator at 3.0 bits (24 P4, 3 Lloyd, 1 P2) | +1.588 | +0.996 |
| Allocator at 2.5 bits | +5.02 | +1.48 |
| Naive P4 on first layers, 2.5 bits | **+4.65** | |
| Naive P4 on last layers, 2.5 bits | +8.63 | |
| Allocator at 2.0 bits | +9.33 | +2.18 |
| Naive P4 first / last, 2.0 bits | +10.0 / +10.9 | |

**Reading.**
1. **The additive allocator does not beat simple baselines.** At 3.0 bits plain uniform P4 (+1.38) beats the allocator's mix (+1.59); at 2.5 bits "high precision on the first layers" (+4.65)
   beats the allocator (+5.02); only at 2.0 bits does the allocator edge the naive splits (+9.33 against +10.0), where every option is destroyed anyway.
2. **Why:** quantising many layers together compounds far more than the sum of single-layer costs (actual +5.0 against predicted +1.5 at 2.5 bits). Entries 5 and 8 found near-additive damage for four
   layers at about 1 nat; at 28 layers and several nats it does not hold. Single-layer costs, measured with every other layer intact, also under-count how early damage propagates, which is why
   "precise first" wins here too (consistent with entry 10).
3. **Phase P4 beats the Lloyd-Max control on a real model:** +1.38 against +2.83 nats uniformly over 28 layers at about 3 bits (entry 6 had them level on the 14M models). Post-hoc, one model, one corpus.
4. Below 3 bits every uniform format is destroyed post-hoc (+11 nats), as in E4: low bits need training.

**Proposed** (not confirmed): allocate with costs measured conditionally, front to back (choose each layer's format with the earlier layers already quantised), and judge the result against "precise first"
at the same bits. Then heal with straight-through training. **Not claimed:** one model, no intervals on these points, post-hoc only.

## 15. Phase P4 healed on pretrained SmolLM-135M: straight-through training plus distillation closes most of the gap, 29 November 2026

**What was run.** `scripts/train/pretrain.py --arm hf` (new: loads a pretrained Hugging Face Llama folder as it is, tied embeddings kept) on SmolLM-135M, all 30 layers fake-quantised to phase P4
(4-bit angle, 2-bit group radius, 3.02 bits per weight; straight-through, blended in over 100 steps, weights on the grid at the end). 1,000 steps, batch 8 x 1,024 tokens, micro-batch 2, learning rate 5e-5
(50 warm-up, cosine to 10%), weight decay 0, seed 1234, bf16 autocast, KL distillation weight 0.5 from the float model. Data: the first 130 MB of WikiText-103 train tokenised with the SmolLM tokenizer
(about 30M tokens; 8M used). Control: identical steps and data, no quantisation, no distillation. All models scored on the full WikiText-2 test (297 windows of 1,024 tokens, float32, eager), per-window losses,
paired block bootstrap against the control. The step-0 export of the P4 run is the post-hoc baseline.

| Model | Test perplexity | Extra nats per token vs control, 95% interval |
| :--- | :--- | :--- |
| Original float SmolLM-135M | 19.80 | +0.304 [+0.285, +0.324] |
| Float control after 1,000 steps (no quantisation) | **14.60** | 0 |
| P4 post-hoc (step 0) | 137.47 | +2.242 [+2.194, +2.284] |
| P4 healed, step 250 | 21.52 | +0.388 [+0.378, +0.397] |
| P4 healed, step 500 | 19.85 | +0.307 [+0.299, +0.315] |
| **P4 healed, step 1,000** | **19.32** | **+0.280 [+0.272, +0.288]** |

**Registered rule outcome (advisor's rule: 0.35 nats or less over the control passes, more than 0.69 fails): PASS.** Healing closes 87.5% of the post-hoc gap (2.242 to 0.280 nats).
Most of it happens in the first 250 steps; the curve flattens (step 500 to 1,000 gains 0.03 nats).

**Reading.**
1. A 3-bit phase model matches the unmodified float model's perplexity (19.32 against 19.80) after 8M tokens of healing; the control shows that extra training on this text alone is worth 0.30 nats
   (domain adaptation to Wikipedia text), so the fair figure for quantisation cost is the +0.280 against the control, about 32% higher perplexity (e^0.28 = 1.32).
2. 1,000 steps on 30 layers took about 48 minutes on the 4060 Ti at micro-batch 2; micro-batch 4 with a teacher spilled GPU memory and ran about 13 times slower (37 s per step), the same cause as the D2 run.
3. One run, one seed; one format. Whether phase beats a plain scalar after healing is the next test (scalar 3-bit, same recipe, queued), then a per-layer mixture.

**Not claimed.** Single seed; the training text and the test text are the same domain (Wikipedia), which flatters absolute numbers but not the gap to the control; no downstream tasks; the engine has not
stored or run this P4 model (the export is dequantised floats on the P4 grid; note the earlier code wrote w + (q - w), off the grid by about 1e-8, fixed before the later runs).

## 16. Healing: scalar 3-bit vs phase, and the mixture (SmolLM-135M)

Same recipe as entry 15 (1,000 steps, KL distillation from the float model), scored on the full WikiText-2 test (297 windows). Extra nats per token against the healed float control (ppl 14.61), paired moving-block bootstrap, 95% interval.

| Model | Mean bits | Test ppl | Extra nats [95%] |
|---|---|---|---|
| Phase P4 | 3.02 | 19.33 | +0.280 [0.272, 0.288] |
| Scalar 3-bit (fixed clip) | 3.02 | 23.36 | +0.469 [0.456, 0.482] |
| Phase P2 | 2.02 | 35.30 | +0.882 [0.856, 0.908] |
| Mixture: P4 layers 0-11, ternary 12-29 | 2.17 | 36.47 | +0.915 [0.886, 0.943] |

- **Phase beats scalar at equal bits:** P4 is 0.189 nats better than scalar 3-bit [0.182, 0.196]. Caveat: the scalar control is the weak fixed-clip one, not Lloyd-Max.
- **The mixture does not pay:** it costs 0.032 nats more than uniform P2 [0.024, 0.041] while using 0.15 more bits. Mixing P4 and ternary is no better than spending the bits evenly. Status: negative for this split, one seed.
- Post-hoc step 0 is destroyed for all three (ppl 5e6 to 2e7), so healing is what makes sub-3-bit usable at all.

## 17. Lloyd-Max healing and per-layer noise (SmolLM-135M)

Lloyd-Max 3-bit (3.125 bits, codebook refit about every 50 steps), same recipe as entries 15 and 16, WikiText-2 test, extra nats against the healed float control:

| Model | Bits | Test ppl | Extra nats [95%] |
|---|---|---|---|
| Phase P4 | 3.02 | 19.33 | +0.280 [0.272, 0.288] |
| Lloyd-Max 3-bit | 3.125 | 20.68 | +0.348 [0.339, 0.357] |
| Scalar 3-bit (fixed clip) | 3.02 | 23.36 | +0.469 [0.456, 0.482] |

- Phase P4 beats the stronger Lloyd-Max control by 0.068 nats [0.064, 0.071] while using fewer bits. Lloyd-Max beats the weak scalar control by 0.122 [0.115, 0.128]. The entry-16 claim therefore holds against the fair control. One seed.
- Per-layer ± (`layer_denoise_smollm135m.json`, 100 windows, each layer quantised alone): median half-width is 0.002 nats for P4, 0.006 for ternary, 0.004 for P2. Layers flagged as noise (interval includes 0 or the halves disagree): P4 7 of 28, ternary 6, P2 7, so a few allocator cost entries were not distinguishable from zero.
- Layer 11 alone costs +6.2 nats in ternary and +10.2 in P2 (every other layer under +0.5 in ternary and +0.27 in P2 apart from ternary layer 13 at +0.46). One layer drives most of the post-hoc collapse seen in entry 14. P4 handles it (+0.057).

## 18. Engine forward-pass speed by format (SmolLM-135M, GPU, debug build)

`thme evaluate`, 65,536 tokens, all 30 layers set to one format; tokens per second of the forward pass (prefill, not decoding):

| Format | Tokens/s | GGUF artifact |
|---|---|---|
| f16 baseline (same run) | 3,395 | |
| Q8_0 | 3,093 | 226 MB |
| Q4_0 | 3,309 | 173 MB |
| Ternary | 3,360 | not written |

No format is faster than f16: the engine expands quantised weights to f16 before the multiply, so fewer bits save disk and memory only. Speed from a smaller format needs a packed kernel that reads the small weights directly. The engine has no phase (P4) storage or kernel. Caveats: debug build, one run each, prefill rather than decode.

## 19. Packed P4 matrix-vector speed ceiling (RTX 4060 Ti, decode step, batch 1)

`scripts/testbed_gemv_bench.py`: first-draft P4 kernel (3 bits per weight: 4-bit angle and 2-bit radius per pair, 4 radii per 1,024-weight group) against an f16 kernel of the same structure, compiled with NVRTC, timed in a CUDA graph with weights cycled through 256 MB so they stream from memory. P4 output matches a dequantised torch matmul (relative error 2e-4 to 3e-4). Data: `gemv_bench_4060ti.json`.

| Shape (rows x K) | f16 us | P4 us | Speedup | f16 GB/s | P4 GB/s |
|---|---|---|---|---|---|
| 1536 x 576 (SmolLM-135M FFN) | 8.3 | 8.5 | 0.98 | 212 | 40 |
| 576 x 1536 | 9.0 | 9.9 | 0.91 | 197 | 34 |
| 8192 x 2048 (SmolLM2-1.7B FFN) | 137.7 | 118.4 | 1.16 | 244 | 54 |
| 2048 x 8192 | 143.8 | 116.0 | 1.24 | 233 | 55 |
| 49152 x 576 (lm head) | 228.1 | 204.1 | 1.12 | 248 | 53 |

- P4 weights are 5.2x smaller, but this kernel is only 0.9x to 1.24x the f16 speed: f16 reaches 80 to 86% of the card's 288 GB/s, P4 only about 55 GB/s. It is limited by how the kernel reads the activations and codes (scalar loads at a 64-byte stride), not by memory bandwidth, so a bandwidth-bound P4 kernel could be several times faster.
- Two layout variants were tried: shared-memory tables and radius selects gave no change; reading 64 weights per lane made it 1.6x slower (uncoalesced activation reads).
- Next: redesign the byte layout so a warp's lanes read adjacent activations and codes (interleaved tiles), then re-measure. Weights of this size (135M) are launch-bound (8 to 9 us per matrix), so the gain shows at 1.7B scale first.
- GPU check: temperature 48 to 59 C, power below 58 W of 165 W, no clock or power settings changed, runs take seconds.

### 19b. Layout redesign result (supersedes the table above)

Staging the activations in shared memory, padded by 2 floats per 16 so lanes 16 floats apart hit different banks, and reading them as float2, fixed the slow access. Same bench, 512 threads per block, output still matches the dequantised reference (2e-4):

| Shape (rows x K) | f16 us | P4 us | Speedup | P4 GB/s |
|---|---|---|---|---|
| 1536 x 576 (SmolLM-135M FFN) | 8.6 | 4.2 | 2.04 | 80 |
| 576 x 1536 | 7.6 | 4.3 | 1.78 | 79 |
| 8192 x 2048 (SmolLM2-1.7B FFN) | 136.4 | 34.0 | **4.01** | 189 |
| 2048 x 8192 | 144.0 | 33.4 | **4.31** | 192 |
| 49152 x 576 (lm head) | 230.2 | 87.1 | 2.64 | 124 |

At 1.7B scale the kernel is now memory-bound (about 190 GB/s on 5.2x fewer bytes), close to the 5.2x ceiling. Small matrices stay launch-bound. Block sizes 256 and 1024 were slower or equal. One matrix-vector product only: not yet a full decoded token, not in the engine. GPU check: 54 to 62 C, under 56 W.

Correction (29 November 2026): the stored P4 rate is 3.0625 bits per weight, not 3.02. The testbed's `phase()` counts one f16 radius per group; the packed format stores four.

## 20. cuBLAS against the engine's own kernels (correction to entry 18)

On this machine cuBLAS is not on the library search path (only inside the PyTorch folder), so the runs in entry 18 used the engine's own tiled f16 kernels. Same `thme evaluate` runs (SmolLM-135M, GPU, 65,536 tokens, forward-pass tokens per second), baseline variant:

| Path | Tokens/s |
|---|---|
| Own tiled kernels (cuBLAS not found) | 3,395 |
| cuBLAS | 12,730 |

- cuBLAS is 3.7x faster at prefill, so a Rust replacement is not worth it. Q8_0 recipe with cuBLAS: 14,912; Q4_0: 13,085, against 12,730 for f16 in the same run (about 3 to 17% faster, one run each, debug build). Entry 18's flat numbers were the slow path. The ternary run was stopped before finishing.
- Engine change: `CudaContext::init` now looks for cuBLAS in `THME_CUBLAS_DIR`, then `CUDA_PATH`, then the CUDA Toolkit folders, and puts the folder on the process search path. Nothing is copied or bundled (NVIDIA redistribution terms not checked).
- With only `THME_CUBLAS_DIR` set, the P4 decode test passes: 896 P4 kernel launches for the all-P4 model and 784 for the mixed one (one layer left raw: 7 tensors x 16 steps = 112 fewer), output within 5e-2 of the CPU forward pass.

## 21. Packed P4 in the engine, end to end (THME-3111 slice 4)

**Quality (healed P4 SmolLM-135M, `qat-p4/step-001000`, WikiText-2 test, engine prefill on GPU with cuBLAS):** perplexity 19.3238 (2.96133 nats) against 19.3204 (2.96116 nats) from PyTorch on the same folder. Difference 0.00017 nats; the slice's pass line was 0.01. Greedy `thme chat` text with P4 decode on is identical to the f16 decode text (88 tokens).

**Speed (`thme chat --device gpu`, release build, RTX 4060 Ti, per decode step, median):**

| Model | f16 decode | P4 decode | Speedup | Decode tokens/s |
|---|---|---|---|---|
| SmolLM-135M (healed P4) | about 8 to 9 ms | about 8 ms | none visible | about 110 to 120 |
| SmolLM2-1.7B (rounded onto the P4 grid, not healed; speed test only) | 23.2 ms | 8.8 ms | **2.6x** | 43 to 113 |

- At 135M the step is dominated by fixed engine work (about 8 ms for 30 layers of launches, logits and sampling), so a faster matrix product does not show. At 1.7B the matrix products dominate and P4 is 2.6x faster per token. This is below the 4x of the isolated kernel because attention, norms, the lm head (kept f16) and launch overhead do not shrink.
- All 210 projection tensors of the 135M model packed; none fell back to f16.
- One-time cost: the first decode step packs every tensor on the CPU, 8.6 s for 135M and about 23 s for 1.7B (multithreading only helped a little). Steady-state weight lookup is 0.3 to 0.6 ms per step. Storing P4 packed on disk (`.epiph` dtype `P4`, slice 5) removes this and the f16 copy kept for prefill is the only VRAM cost to remove later.
- Setup used: `THME_CUDA_P4_DECODE=1`, cuBLAS found through `THME_CUBLAS_DIR`, `THME_CUDA_P4_LOG=1` for per-step timing. GPU stayed at 59 to 70 C and under 71 W. One run per cell; the 1.7B model is rounded post-hoc, so its text quality is poor and only its speed is meaningful.

### 21b. Re-measurement and where the P4 step time goes (SmolLM2-1.7B grid model, same session, release build)

| | f16 | P4 |
|---|---|---|
| Median decode step | 14.96 ms | 6.13 ms (2.4x) |
| Host time to queue the step's launches | 3.0 ms | 3.4 to 4.5 ms |
| First-step weight packing | none | 14.3 s (was 23 s before hoisting the f16 to f32 radius conversion out of the per-pair loop) |

- The 23.2 ms f16 figure in entry 21 was taken when the machine was busier; the same-session pair above is the one to use (2.4x, not 2.6x). One run each.
- f16 is memory-bound (3.4 GB in 15 ms is about 227 GB/s). P4 is launch-bound: the CPU needs 3.4 to 4.5 ms to queue about 360 launches (15 per layer, 24 layers) and the GPU finishes about 1.5 to 2 ms after that. The weight bytes alone would take about 2.7 ms.
- Ordered ideas to go faster: (1) store P4 packed on disk (`.epiph` dtype P4, slice 5) to remove the 14 s start-up and cut the file 5x; (2) fuse the q, k, v projections into one launch and gate, up and swiglu into one (15 to about 11 launches per layer, about 1 ms); (3) cache the per-step weight lookups (0.3 to 0.6 ms); (4) tune the P4 kernel toward the card's 250 GB/s (now about 190); (5) a CUDA graph for the decode step would remove most queue time but needs the attention and cache-append kernels to read their position from device memory.

## 22. Post-hoc P4 rounding at 1.7B is worse, not better, than at 135M

SmolLM2-1.7B, engine perplexity on the first 65,536 WikiText-2 test tokens (the SmolLM tokenizer vocabulary is identical), all 24 layers' seven projections rounded onto the P4 grid with the testbed `phase()` quantiser, no healing, embeddings left alone (`scripts/make_p4_grid_model.py`):

| Model | Perplexity | Nats |
|---|---|---|
| SmolLM2-1.7B original | 9.292 | 2.229 |
| Same, P4-rounded, not healed | 19,261 | 9.866 (**+7.64**) |

- At SmolLM-135M the same rounding cost +2.2 nats, so larger did not mean more robust here (one model, one rounding, no healing; single data point).
- Weight relative error is about 0.19 to 0.21 on the sampled 1.7B projections (layer 0 q_proj 0.208, layer 10 down_proj 0.193, layer 23 up_proj 0.189), against about 0.04 at 135M. The 1.7B weights have large outliers (max |w| 3.2 to 6.0 against a 99.9th percentile of 0.4 to 1.3), which four radii per 1,024 weights cover badly. The cause is a hypothesis, not tested.
- Consequence: the 27B mix questions cannot assume that bigger models round more gracefully. Healing is required, and the radius codebook may need outlier handling (more radii, or a rotation such as Hadamard, parked in the earlier notes) before low-bit mixes make sense at scale.

## 23. Hadamard rotation rescues post-hoc P4 at 1.7B (entry 22 follow-up)

SmolLM2-1.7B original 2.2291 nats (ppl 9.292) on the first 65,536 WikiText-2 test tokens, engine prefill on GPU. Each arm replaces the 168 decoder projections by dequantised weights (`scripts/testbed_variant_model.py`); where a rotation is marked, the weights go through a random-sign block Hadamard of 1,024 on the input dimension before rounding and back afterwards. No healing, one run each. Weight-error proxy: `scripts/testbed_outlier_sweep.py` (`outlier_sweep_smollm2_1p7b.json`).

| Arm | Mean bits | Perplexity | Extra nats |
|---|---|---|---|
| P4 as shipped (1,024 group, 4 radii, energy rescale) | 3.06 | 19,261 | +7.64 |
| P4, 5-bit angle, no rescale | 3.56 | 5,457 | +6.38 |
| P4, 8 radii, no rescale | 3.63 | 142 | +2.73 |
| Scalar 3-bit, group 128, absmax | 3.13 | 74 | +2.08 |
| Scalar 3-bit, group 128, absmax, with rotation | 3.13 | 1,660 | +5.19 |
| P4, 4 radii, no rescale, with rotation | 3.06 | 37.2 | +1.39 |
| **P4, 8 radii, no rescale, with rotation** | 3.63 | 15.36 | **+0.50** |

- The rotation moves P4 from +7.6 to +1.4 nats at the same 3.06 bits, without any training. Eight radii take it to +0.50, but an index into eight radii is 3 bits per pair, so that arm costs 3.63 bits per weight, not 3.13 (this table first said 3.13, which was wrong; the sweep script assumed a 2-bit index for every radius count). The Opus pass line for this test was 'at most +0.5 at no more than 3.31 bits', so it is NOT passed at that size: the honest same-bits result is +1.39 at 3.06 bits. A rotated 4-radius P4 with smaller groups (for example 512 weights, 3.13 bits) has not been scored yet. One seed, 65,536 tokens, no intervals.
- Weight error barely moved (0.195 to 0.188 with rotation), so the damage is not in the weight norm; it sits in directions the activations amplify. This refutes the 'outliers inflate the group energy' reading of entry 22 as the main cause (the rescale switch alone changed nothing in the weight error) and supports rotation as the fix.
- Polar rounding suits rotated weights (pairs of roughly Gaussian values have a uniform angle), while the absmax scalar control got worse after rotation (+2.08 to +5.19). The scalar control is not MSE-optimal after rotation (absmax scale, no clipping), so it is a weak control; a clipped or Lloyd-Max scalar with rotation is untested.
- Consequence: the engine's P4 should become 'rotate, then P4' (4 radii per group at about 3.06 to 3.13 bits is the comparison that matters; the 3.63-bit variant is a quality ceiling, not a like-for-like win). Bonsai's published ternary uses the same rotation (block 1024, sign diagonal), so the same transform can serve both formats; the activation needs the matching block transform at run time, or it can be folded into the preceding layer.

## 24. Qwen3.8-27B ternary (Ternary-Bonsai-2.5-27B) on the RTX 4060 Ti: baseline speeds

Model: `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` (Apache-2.0; GGUF architecture `qwen35`, 64 layers, 5120 hidden; 402 tensors in ternary-style types, 449 f32; the file carries `prism.hadamard.*` metadata: block 1024, explicit sign values). Files downloaded and sha256-checked against the repo's LFS hashes. `llama-bench -ngl 99 -p 0 -n 128 -r 3`, one GPU job at a time, RTX 4060 Ti 16 GB (288 GB/s), Windows.

| Engine | File | Size | Decode tokens/s |
|---|---|---|---|
| Stock llama.cpp b12845 (official CUDA 12.4 zip, checksum verified) | Q2_0 (2.25 bpw) | 7.14 GiB | 30.02 +/- 0.31 |
| PrismML llama.cpp fork (`prism` branch, MIT, built here with CUDA 12.8, arch 89) | Q2_0 | 7.14 GiB | 31.00 |
| Same fork | PTQ1_0 (1.75 bpw, group 128) | 5.57 GiB | **38.39 +/- 0.02** |

- Stock llama.cpp already runs the model coherently ('The capital of France is Paris'). 30 tokens/s over 7.3 GB of weights is about 220 GB/s, about 76% of the card's bandwidth, so the existing kernels are already efficient; more speed needs fewer bytes (PTQ1_0 gives +24%) or fewer steps (MTP speculative decoding, not yet measured here).
- PTQ1_0 output is coherent on a two-sentence prompt (sky colour answer correct). No perplexity measured yet.
- Our own engine cannot run this model (no `qwen35` architecture, no Q2_0 type); the plan is to add our rotated P4 as a type inside the fork instead of building a new architecture.

## 25. MTP speculative decoding on the 27B ternary, RTX 4060 Ti

`scripts/server_bench.py`: local `llama-server` from the fork built here, `-ngl 99 -fa on -c 4096 -np 1`, greedy, 200 new tokens (EOS ignored), three continuation prompts (story, code, history), the server's own `predicted_per_second`. Files: `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` (no MTP head) and `...-PTQ1_0-mtp.gguf` (checksum verified), flags `--spec-type draft-mtp --spec-draft-n-min 0 --spec-draft-p-min 0`.

| Setting | Story | Code | History | Median tok/s |
|---|---|---|---|---|
| No speculation | 38.1 | 38.1 | 38.1 | **38.1** |
| MTP, n_max 2 | 55.8 | 79.6 | 70.2 | 70.2 |
| MTP, n_max 3 | 53.4 | **87.3** | 72.4 | **72.4** |
| MTP, n_max 4 | 40.8 | 75.3 | 57.4 | 57.4 |

- Draft acceptance at n_max 3: story 103 of 288 (36%), code 140 of 175 (80%), history 127 of 214 (59%). Speed follows acceptance: free-form prose gets about 1.4x, code 2.3x.
- n_max 3 is the best setting; 4 wastes passes on rejected drafts. Weight reads alone cap plain decoding near 48 tokens/s on this card (5.6 GiB at 288 GB/s); MTP is what gets past that.
- 85 tokens/s was reached once (code prompt). The median is 72. One run per cell; deterministic greedy decoding made the three runs of the plain baseline identical.
- Scout notes (unverified): n-gram drafting (`ngram-mod`) helps on code and repetition at no model cost; DSpark/DFlash drafters need a separate trained drafter file; Gated DeltaNet state cannot be truncated like a KV cache, which limits acceptance on hybrid models.

## 26. Gate: rotated P4 against llama.cpp i-quants, one harness (SmolLM2-1.7B)

`target/testbed/run_gate.sh`: original converted to an f16 GGUF; llama.cpp (the PrismML fork built here) `llama-imatrix` on 100 chunks of WikiText-2 train, `llama-quantize` with that importance matrix; our P4 variants rounded in PyTorch, written as dequantised f16 weights, converted to f16 GGUF; every file scored with `llama-perplexity` on WikiText-2 test, context 512, first 100 chunks (about 51,000 tokens), RTX 4060 Ti. One run each; the shown +/- is the tool's own interval on perplexity.

| Model | Bits per weight | Perplexity | Extra nats |
|---|---|---|---|
| f16 original | 16 | 8.784 +/- 0.14 | 0 |
| llama.cpp Q3_K_S + imatrix | about 3.5 | 10.540 +/- 0.17 | +0.18 |
| llama.cpp IQ3_XXS + imatrix | about 3.06 | 11.568 +/- 0.18 | +0.28 |
| llama.cpp IQ2_M + imatrix | about 2.7 | 13.552 +/- 0.22 | +0.43 |
| Our rotated P4, groups of 1,024 (rotation 1,024) | 3.06 | 34.27 +/- 0.64 | +1.36 |
| Our rotated P4, groups of 512 (rotation 512) | 3.13 | 42.00 +/- 0.82 | +1.57 |

- **Gate result: FAIL.** The pass line (Opus plan, entry 25 follow-up) was: P4 at no more than 3.13 bits must be no worse than IQ3_XXS. It is 5 times worse in nats (+1.36 against +0.28), and even IQ2_M at 2.7 bits beats it by a wide margin.
- The P4 number agrees with the engine-harness measurement (+1.39 in entry 23 against +1.36 here), so the gap is real, not a harness artefact. Smaller groups with a smaller rotation (512) were slightly worse, not better.
- Decision (Opus rule): do not build a P4 type for the MoE. Without healing, llama.cpp's existing i-quants are the better 3-bit format; P4's earlier win was a healed-training result at 135M against scalar and Lloyd-Max controls, not against imatrix i-quants.
- Open: whether healing (QAT) moves P4 past the i-quants is untested at any size where the i-quants can be compared, and healing is not affordable for 27B-35B models locally.

## 27. Stock Qwen3.6-35B-A3B MoE (Unsloth UD-IQ2_M, 2.7 bpw) with MTP: 100+ tokens/s on the RTX 4060 Ti

`unsloth/Qwen3.6-35B-A3B-MTP-GGUF` (Apache-2.0), file `Qwen3.6-35B-A3B-UD-IQ2_M.gguf` (11.06 GiB, 35.5B parameters, 3B active). PrismML fork built here, `-ngl 99 -fa on -c 4096 -np 1`, greedy, 200 new tokens, ignore EOS, `scripts/server_bench.py` (three continuation prompts), the server's own timings.

| Setting | Run 1 | Run 2 | Run 3 | Median tok/s |
|---|---|---|---|---|
| `llama-bench` tg128, plain | 64.98 +/- 0.41 | | | 65.0 |
| Server, no speculation | 66.6 | 66.7 | 71.7 | 66.7 |
| MTP, n_max 2 | 105.5 | 105.6 | 103.7 | **105.5** |
| MTP, n_max 3 | 119.3 | 101.1 | 95.8 | 101.1 |

- Draft acceptance at n_max 2: 122/153, 116/164, 108/180 (about 60 to 80%). MTP gives 1.6x here (the scout and Opus expected 1.2 to 1.4x). n_max 2 is steadier than 3 (spread 104 to 106 against 96 to 119).
- Memory: 2.7 GiB of VRAM is used by the model's runtime allocations on top of weights only partly resident in this reading; the whole file fits in 16 GB with 4k context (all layers offloaded).
- Quality, rough: perplexity on the first 50 chunks of WikiText-2 test (context 512): MoE IQ2_M 6.53 +/- 0.14, the 27B ternary PTQ1_0 10.65 +/- 0.28 (tokenizers assumed equal; different models, so only a coarse indication that the 2.7-bit MoE is not broken). A train-speed word problem and a Fibonacci function were answered correctly.
- Against the ternary 27B dense model with MTP (72.4 median, entry 25) this is 1.45x faster and starts from a 35B-parameter model, but with only about 3B parameters active per token, so reasoning and coding depth can differ from the dense 27B; that comparison is untested.
- Cost: no new code. This is a stock file in our fork build.

## 28. Re-measurement on an idle GPU, and eight prompts side by side

The owner closed a game; the GPU then showed 14 to 24% utilisation (desktop only), 995 MiB in use, 43 to 44 C. Same files, flags and `scripts/server_bench.py` as entries 25 and 27, three runs each, median shown:

| | Entry 25/27 (busy machine) | Idle GPU |
|---|---|---|
| 35B-A3B MoE IQ2_M, plain | 66.7 | **92.3** |
| MoE + MTP, n_max 2 | 105.5 | **143.2** (131.7 to 149.4) |
| 27B ternary PTQ1_0 + MTP, n_max 3 | 72.4 | 73.7 |

- The dense 27B did not change (it is memory-bandwidth bound); the MoE gained 36 to 38%, so the MoE earlier lost speed to whatever else was using the machine. Whether the cause was the game, CPU load or clocks was not isolated. The idle numbers are the ones to use.
- Eight chat prompts (`scripts/prompt_compare.py`, greedy, thinking off, 350 tokens max): MoE + MTP n2 ran 104 to 136 tok/s, the 27B + MTP n3 49 to 98 tok/s. Answers were comparable on this set: both gave the correct pen cost ($7.20) and notebook cost ($7.00), both named the cat owner on the logic puzzle (Ana; the puzzle itself leaves Ben and Cleo's pets ambiguous), both returned the right JSON (Einstein, 1915, Physics), correct merge_intervals code, a correct summary and a poem. The dense 27B's debug answer was more thorough; the MoE's was terser. Three answers (math, logic, facts) were cut at the 350-token limit. Eight prompts is a coarse check, not a benchmark.

## 29. LoRA healing of stock i-quants (SmolLM2-1.7B): first result, stopped early

Stock files from `llama-quantize` with an importance matrix built on 100 chunks of WikiText-2 train; scored with `llama-perplexity` on WikiText-2 test, context 512, first 100 chunks (the same harness as entry 26). `scripts/train/heal_gguf.py`: the quantised weights dequantised back into the HF model, frozen, LoRA rank 32 on all seven projections of every layer, KL distillation from the unquantised model, WikiText-103 text (windows of 512), batch 8, 400 steps, learning rate 2e-4.

| File | On disk | Perplexity | Extra nats |
|---|---|---|---|
| f16 original | 3.4 GB | 8.784 | 0 |
| IQ3_XXS stock | 0.68 GB | 11.568 | +0.28 |
| IQ2_M stock | 0.61 GB | 13.552 | +0.43 |
| IQ2_XS stock | 0.54 GB | 19.575 | +0.80 |
| IQ2_XXS stock | 0.50 GB | 10,665.7 | destroyed |
| **IQ2_XXS healed (400 steps, about 14 minutes)** | 0.50 GB + about 70 MB adapter | **13.135 +/- 0.22** | **+0.40** |

- Healing took a destroyed 2.06-bit file to a perplexity better than stock IQ2_M with a smaller base file; KL went from 3.75 to 0.46. The planned bar (match stock IQ3_XXS at +0.28) was not reached, the gap is 0.12 nats.
- Weight error of the dequantised IQ2_XXS tensors against the originals: median 0.349, max 0.453, so the q/k row order was restored correctly.
- Caveats: training text is WikiText-style like the test text (a code-domain check was prepared but not run); the adapter adds runtime work and about 70 MB; one run; the zero-update check run crashed after loading (script bug, not investigated); two copies of the pipeline script were running at the same time, so timings are pessimistic and, in principle, results could have been affected only through the shared GPU, not through the numbers.
- Stopped at the owner's request before IQ2_XS and IQ2_M were healed. Prepared but not run: code evaluation text and a 70/30 WikiText/Python-stdlib training mix (`scripts/train/prepare_heal_data.py`), and the next batch script (heal on mixed data, longer run, rank 64).

## 30. Fast healing lab on SmolLM2-1.7B IQ2 files (30 November 2026)

`scripts/train/heal_lab.py` (one process, teacher top-64 log-probabilities cached once, LoRA on the dequantised stock quant, in-process scoring on 64 WikiText-2 test and 40 code windows; raw per-window losses in `data/heal_lab/lab1.results.jsonl`, `lab2.results.jsonl`). Excess nats per token over the original, one seed each, loss is a top-64 approximation. Stock files unhealed: IQ3_XXS +0.294 prose / +0.229 code; IQ2_M +0.462 / +0.340; IQ2_XXS +2.412 / +1.709.

Batch 1 (IQ2_XXS base, 150 steps, control rank 32, lr 2e-4, WikiText data: +0.463 / +0.629):

| Change | Prose | Code | Reading |
|---|---|---|---|
| Mixed data (30% Python stdlib) | +0.497 | +0.536 | code 0.09 better, prose 0.03 worse |
| SVD start | +0.454 | +0.616 | 0.01 better |
| lr 4e-4 | +0.452 | +0.624 | 0.01 better |
| Cosine, norm scales, rank 64 | +0.456, +0.464, +0.462 | +0.626, +0.629, +0.638 | no change |
| Rank 16, lr 1e-4, MLP only | +0.481, +0.502, +0.487 | +0.647, +0.656, +0.682 | worse |

Batch 2 (combined settings: mixed data, SVD start, lr 4e-4): IQ2_XXS 800 steps +0.405 / +0.481 (plateau: 200 steps +0.438 / +0.488); **IQ2_M 400 steps +0.237 / +0.239**, against stock IQ3_XXS +0.294 / +0.229. The adapter is about 70 MB, so healed IQ2_M (0.61 GB + 0.07 GB) has the same size as IQ3_XXS (0.68 GB): equal quality at equal bytes, no size win yet. The 50% code mix and a healed IQ3_XXS base were not run.

Reading: hyperparameters are saturated within 0.02 nats; data mix and base format matter. Not yet checked in llama.cpp (the lab scores in PyTorch).

## 31. Ternary-Bonsai-1.7B: structure, gap and healing (30 November 2026)

Model: `prism-ml/Ternary-Bonsai-1.7B-unpacked` (Apache-2.0, Qwen3 architecture); teacher: `Qwen/Qwen3-1.7B`. Scores on 64 WikiText-2 test, 40 code (our repo) and 40 docs windows (our own documentation, never trained on).

- Structure (`scripts/ternary_structure.py`, `data/ternary_structure_bonsai_1p7b.json`): every weight group of 128 is exactly {-1, 0, +1} times one scale (100%), 38.3% zeros, information 1.573 bits per trit against 1.600 stored; ideal entropy coding would save 1.6% of the file, 8-bit scales 3.6%. Lossless re-coding is nearly exhausted.
- Gap to the original (nats): prose +0.127 [+0.097, +0.157], code +0.199 [+0.175, +0.228], docs +0.211.
- KL-only LoRA healing (lab3, 150 to 400 steps, WikiText or mixed data): prose +0.125 to +0.171, code +0.270 to +0.327. **Healing did not help and made code worse than unhealed Bonsai** (+0.199); SVD start and 400 steps were worse still. With the lab4 KL-only run (mixed, 200 steps): +0.159 / +0.289 / +0.379 (prose / code / docs).
- Adding next-word cross-entropy on real text (lab4, 200 steps, mixed data, lr 4e-4): weight 1.0 gives prose **-0.232** [-0.281, -0.188] (21% lower perplexity than the original), code +0.216, docs +0.237; weight 0.5: -0.191 / +0.213 / +0.245; WikiText only (weight 1.0): -0.229 / +0.246 / +0.257. Against unhealed Bonsai, weight 1.0 is 0.358 better on prose [0.327, 0.398] and 0.017 [0.006, 0.029] and 0.026 [0.014, 0.036] worse on code and docs.
- Pre-registered pass line (prose below the original; code and docs within 0.05 of the KL-only run): met. It is domain specialisation, not a better general model: code and docs stay 24 to 27% worse in perplexity than the original, and slightly worse than unhealed Bonsai.
- Unexplained: why KL toward the original hurts Bonsai (candidates: PrismML trained from a different teacher; the top-64 truncation; LoRA drift). Not tested.

## 32. How much does grouping weights into 2D, 4D, 8D help? (simulation)

Gaussian weights at 3 bits per weight (`scripts/sim/vq_dimension_sim.py`, `scripts/sim/lattice_gain.py`, outputs `data/vq_dimension_sim_gaussian_3bit.txt`, `data/lattice_granular_gain.txt`). Relative RMS error; the Shannon limit at 3 bits is 0.125.

| Method | Error |
|---|---|
| Scalar Lloyd, 8 levels | 0.1915 |
| Polar 2D (16 angles x 4 radii, like P4) | 0.1871 |
| Free learned 2D codebook (64 points) | 0.1738 |
| Sphere-style 4D (4 gains x 1024 directions) | 0.1744 |
| Free learned 4D codebook (4,096 points) | 0.1663 |
| Entropy-coded scalar (high-resolution) | 0.1491 |
| D4 / D6 / E8 lattices, entropy-coded | 0.1430 / 0.1420 / 0.1383 |

Also: uniform 9 levels {0, +-0.25 ... +-1} reach 0.175 against 0.167 for the best 9 levels; sine-spaced levels 0.223; the best 5 and 7 levels give 0.283 and 0.210. Findings: entropy coding is worth more than any dimension step (about 0.36 bits at 3 bits); most of the cheap gain comes from 2D to 4D with a learned codebook; polar structure is a poor codebook for Gaussians (2% over scalar against 9% for a free 2D codebook); the D lattices peak near 5 to 6 dimensions and E8 is the special case. Gaussian weights only; real weights are heavier-tailed.

## 33. Checks of a pasted "Epiphanes Calculus v7" draft (30 November 2026)

A long draft (generated outside this repository; origin: a shared Gemini conversation the owner pasted) claims five "Laws" and many tested gains. `scripts/sim/check_calculus_v7.py` (output `data/calculus_v7_checks.txt`) checks what can be checked in seconds.

- **Law I (one-sided KL and Renyi sandwich, Var * E_alpha(-D-) <= D_alpha <= Var * E_alpha(+D+)): holds.** 0 violations in 18,000 trials (6,000 each at alpha 1, 0.5, 0.25; half adversarial: peaked logits, large single-token shifts). Median looseness is 1.44 above and 1.41 below at alpha 1 (1.68 / 1.73 at 0.5; 1.80 / 1.90 at 0.25), looser than the draft's 1.15 for its "realistic" subset, and the proof sketch (monotone tilted mean, third-moment bound, Gronwall) checks out on paper. The "191.9x tighter" figure is against the v5 bound, not a tightness measure.
- **Peaked-softmax eigenvalue bound (lambda_max(diag(p) - p p^T) <= 2 p1 (1 - p1) for p1 >= 1/2): holds**, 0 violations in 20,000 distributions.
- **Law V roofline (tok/s = eta * 288 GB/s / bytes read, eta 0.78): matches our memory-bound measurements**: 27B ternary 37.6 predicted against 38.4 measured; SmolLM2-1.7B f16 65.7 against 66.8. It is optimistic when a step is launch-bound: SmolLM2-1.7B packed P4 predicted 346 against 163 measured (entry 21b), because the formula's 0.15 ms graph overhead is far below the 3 to 4 ms our engine needs to queue its launches.
- **Law II (critical bitrate R_crit(L) = 0.5 log2(L * 0.3165)): contradicted by our data as a rule.** For SmolLM2-1.7B (L = 24, R_crit 1.46 bits) the law calls anything above 1.46 bits safe, yet post-hoc stock IQ2_XXS at 2.06 bits was destroyed (perplexity 10,666) and rotation-free P4 at 3.06 bits cost +7.64 nats, while IQ3_XXS at the same 3.06 bits cost +0.28. For Qwen3.8-27B (L = 64, R_crit 2.17 bits) a 1.75-bit ternary model works (trained by its vendor). Bit rate alone does not set the cliff; the format, the rotation and training do. The constant was fitted to one measured point (SmolLM-135M), so its agreement there is not a test.
- **Law III (bit-action equipartition) and the "658x" gains: not supported on a real model.** The gains come from a synthetic cascade; on SmolLM-135M the additive-damage allocator failed against the naive split (entry 14). The equipartition condition is the standard reverse-water-filling optimum applied to a modelled cascade and is only as good as that model.
- **Law IV (Catoni log-wealth gate): plausible, untested on our data.** Its guarantee needs a declared conditional-variance envelope; if that is underestimated the false-pass guarantee is void. The "3 to 10 blocks" figures are simulations.
- **References: not verified.** The draft cites about 60 works, many with 2026 arXiv identifiers and journal venues we have not checked; text artifacts such as "[cite: 23]" and broken LaTeX show it was not edited. All performance numbers marked "Estimate" are predictions, not measurements.

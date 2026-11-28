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
| E2 | Router oracle on 135M (per-token best expert, no training) | Oracle beats best static allocation by 0.10 nats or more at equal bits | Not run |
| E3 | Sliding window with sinks vs full KV at 8k, passkey test | Perplexity within 3% at window 2k | Not run |
| E4 | Loopability: block-influence ranking, one shared copy for 3 adjacent layers on 135M | At most 0.15 nats before healing | Not run |

## 4. Bridge candidates (licences unverified; check before copying)

StreamingLLM, H2O, SnapKV (KV); Mixture-of-Recursions, Huginn, Relaxed Recursive Transformers (looping); Any-Precision LLM (nested codes);
T-MAC and bitnet.cpp (low-bit kernels); QuIP#, AQLM, HQQ (quantisation). LayerSkip is CC-BY-NC: do not copy.

## 5. Decisions for the owner

1. Is 135M the frame for all trained tests, with 1.7B for drawings and post-hoc checks only?
2. Replace the "cheap first" cascade with "precise first, nested code" as the working hypothesis?
3. Experts as FFN-only with shared attention?
4. Cut XNOR blocks, the in-model vector store and rule-steered routing for now?

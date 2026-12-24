# THME Roadmap

> **Topological Heterogeneous Manifold Engine (THME)** by **Epiphanes**
> Updated 20 December 2026 (status sync: v0.2 milestones closed, calculus laws done, December rows; older sections are from November). **Direction: finish the open-source engine and tools first.** THME
> is AGPL-3.0-only now; a commercial release follows once the foundations are complete (version
> and timing to be decided). Model runs are paused, so work that needs a measurement on a real
> model is built and tested but marked *measurement pending*. Every claim stays measured, or
> labelled as not measured.
>
> 26 November 2026: research sprint code landed (Epiphanes quality gate, DC-CCCP allocator, BitCOS, architecture conversion, cluster planner, Polar KV, grounded decode, offload policy) and merged with the CUDA, KV-cache and Q4_0 decode work; built and unit-tested. GPU throughput numbers are *reported* in docs/benchmarks handoffs (raw reports not committed); quality-gate and allocator results on real models are *measurement pending*.

---

## Now, next, later

Grouped by track. Status labels: **Done**, **On track**, **Blocked**, **Not started**. Ticket
numbers link the plan to [BACKLOG.md](BACKLOG.md). Each track is a numbered milestone with nine
sub-milestones further down:

| Track | Milestone |
| :--- | :--- |
| Math engine | [v0.2.5](#v025--math-engine-foundations) |
| Epiphanes model format | [v0.2.6](#v026--epiphanes-model-format) |
| Security | [v0.2.7](#v027--security-and-trust) |
| Quality and evidence | [v0.2.8](#v028--quality-gate-and-benchmarks) |
| Translation layer, convergence | [v0.2.9](#v029--translation-layer-and-v03-convergence) |
| Plug and play workspace | [v0.3.0](#v030--plug-and-play-workspace) |
| Formats and calibration; recovery; runtime | [v0.2.2](#v022--formats-and-calibration), [v0.2.3](#v023--recovery-and-distillation), [v0.2.4](#v024--runtime-speed-and-kv-cache) |

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontFamily': 'Chakra Petch, Bahnschrift, Arial Narrow, sans-serif', 'primaryColor': '#ffffff', 'primaryTextColor': '#0b0b0b', 'primaryBorderColor': '#0b0b0b', 'lineColor': '#0b0b0b', 'secondaryColor': '#f6f6f4', 'tertiaryColor': '#ffffff'}}}%%
flowchart LR
    classDef done fill:#0b0b0b,stroke:#0b0b0b,stroke-width:2px,color:#ffffff;
    classDef now fill:#ffffff,stroke:#0b0b0b,stroke-width:4px,color:#0b0b0b;
    classDef later fill:#ffffff,stroke:#0b0b0b,stroke-width:1.5px,stroke-dasharray:4 3,color:#52514e;

    subgraph NOW["Now"]
        N1["v0.3.0 plug and play workspace"]:::now
        N2["Deferred v0.2 rows with small gaps"]:::now
        N3["Unified engine port: first slices"]:::now
    end
    subgraph NEXT["Next"]
        X1["Full PS-16 transposition (gate v3)"]:::later
        X2["Native benchmark runner"]:::later
        X3["Runtime: kernels, memory, speed"]:::later
    end
    subgraph LATER["Later"]
        L1["Translation layer"]:::later
        L2["Routing and needles"]:::later
        L3["CUDA backward pass (v0.5)"]:::later
        L4["Studio visual checks (v0.4)"]:::later
        L5["Commercial release"]:::later
    end
    D["Done to 19 December 2026:<br/>v0.2 closed (61 of 90 done,<br/>29 deferred), Bonsai native CUDA<br/>and MTP, thme serve, calculus<br/>laws I to VI, new Studio shell"]:::done --> NOW --> NEXT --> LATER
```

### Done on 27 November 2026

| Item | What shipped | Evidence |
| :--- | :--- | :--- |
| v0.2 closure (THME-3104) | All 90 v0.2 rows Done (61) or Deferred with a named gap (29) | [docs/status/v0.2_closure.md](docs/status/v0.2_closure.md) |
| GPTQ-style rounding (THME-2205) | Measured on both models against round-to-nearest, AWQ and the ceiling, pre-registered | `docs/benchmarks/*/data/gptq_comparison.json` |
| Hadamard rotation (THME-2206) | Measured with and without; 4-bit and ternary arms unusable on both models, no benefit claimed | `docs/benchmarks/*/data/hadamard_comparison.json` |
| Quantization-aware distillation and LoRA recovery | SmolLM-135M Q4_0 perplexity 23.70 to 20.41 (ceiling 19.80); PyTorch trainer with PEFT; Rust backward pass checked against Hugging Face to about 1e-12 | `docs/benchmarks/smollm-135m/data/qad_lora.json` |
| llama.cpp compatibility | A THME export loads in llama.cpp (CPU, CUDA, Vulkan) and matches THME's greedy tokens; compatibility across THME CPU, CUDA-PTX, wgpu-Vulkan, DX12 | `llama_cpp_load.json`, `compatibility.json`, `engine_compare.json` |
| Quality gate v2 (THME-3077) | Two regimes by baseline perplexity (absolute below 20, 2.25 percent relative at or above) | `configs/gates/thme-perplexity-v2.json` |
| Research paper v5.1 | US EPA PS-16 acceptance bands transposed to the gate (section 3.8); threshold 20 kept for now | [docs/research/paper/](docs/research/paper/README.md) |
| Repository cleanup | Active-only backlog, README highlights, research index | [docs/archive/](docs/archive/) |

### Done earlier (14 to 20 November 2026)

| Item | What shipped | Evidence |
| :--- | :--- | :--- |
| Measured baselines (THME-3044, 3023, 2004) | Verification, precision sweep, depth probe and searched-recipe reports for Pythia-14M and SmolLM-135M after the FP16 fix; 8 committed reports at the time | Regenerated dossier and charts; `docs/benchmarks/<model>/data/` |
| HF cross-check (THME-2001) | THME logits match the fp32 reference: largest difference 1.9e-4 (Pythia-14M) and 2.1e-5 (SmolLM-135M), tolerance 0.005 | `docs/research/hf-cross-check-*.json` |
| KV cache and incremental decoding (THME-3070) | KV cache for LLaMA and GPT-NeoX; chat reply loop prefills once | Paired runs: median speedup 6.0x to 12.3x (Pythia-14M) and 4.1x to 10.6x (SmolLM-135M) at 16, 64 and 256 tokens; shared machine; `decode_speed.json` |
| GPU path (THME-3072, 3073) | Batched matrix kernel, resident weights, device-resident LLaMA decoder, perplexity on the GPU, device in every report, baseline cache, adapter self-test | SmolLM-135M full-split perplexity 98.1 s GPU against 504.7 s CPU (5.14x), Pythia-14M 31.7 s against 51.1 s (1.53x); `gpu_perplexity.json` |
| GPU speed round 2 (THME-3084) | Per-dispatch profile, register-blocked matmul, tiled attention, resident weights, f16, Q8_0 and Q4_0 device weights | SmolLM2-1.7B full split 145.5 s on the RTX 4060 Ti (about 22.5 minutes before; loaded machine), SmolLM-135M 30.0 s against 97.8 s, Pythia-14M unchanged; `gpu_speed_round2.json` |
| AWQ-style scaling (THME-2204) | Pre-registered comparison on both models with permuted-scale and shuffled-calibration controls | Beats round-to-nearest in Q4_0 and Q4_K; permuted scales remove the gain; shuffled calibration matches AWQ; the 0.45 gate still fails; `awq_calibration.json` |
| Audit blockers (THME-3048, 3049, 3052, 3053, 3054) | VS Code extension without shell injection, release pipeline hardening, hygiene sweep, subprocess timeout, MCP trust model documented | Tests; the release workflow steps have not run on GitHub yet |
| Engine core (THME-3001, 3004) | `src/engine`: error type, one shared Walsh-Hadamard transform (three copies removed) | Tested against the explicit Hadamard matrix; bit-identical to the old copies |
| Exact allocator (THME-3002) | `thme search --solver dp` beside greedy and the threshold allocator | Tested against exhaustive search; real-model comparison pending |
| Shared ternary quantizer (THME-3006, part) | One absmean-ternary implementation; BYOA zero-band bug fixed | Tested against round-and-clamp |
| BYOA apply context (THME-3010) | Rules receive calibration, row width and codec through one interface | Tested; AWQ unchanged |
| `.epiph` v1.0 (THME-3012) | Open Epiphanes model format with full metadata; `thme epiph pack/verify` | Tested: round trip, corruption, GGUF conversion |
| `thme scan` (THME-3018) | Static model security scanner | Tested on built fixtures |
| Versioned quality gate (THME-3003) | `GateSpec`: custom criteria, absolute and relative margins, hash in every report; `--gate FILE`; validate re-judges; five inline copies removed; validate default now 0.45, like every other command | Tested, including every committed report |
| Tokenizer round trip (THME-3014) | GGUF metadata as a typed attachment; HF files attached, `thme epiph extract`; scan checks carried templates | Tested: GGUF to `.epiph` to GGUF byte-identical |
| Quantized `.epiph` (THME-3013) | `thme epiph pack --recipe R --quantize` stores each tensor in its selected format through the exporter's plan | Tested: forward pass and GGUF bytes identical to the candidate |
| Number formats (THME-3006) | `engine::minifloat` (FP16, BF16, FP8 E4M3/E5M2, nearest-even) and integer, sign, codebook, phase quantizers; fixed an FP16 rounding bug in every block encoder (THME-3023) | Tested: every FP16 code, every tie in four formats |
| SPDX headers (THME-3005) | `AGPL-3.0-only` header on all 168 source files; `scripts/spdx.py --check` in CI | Tested in CI |
| Signed `.epiph` (THME-3019) | Minisign signature over the manifest; `thme epiph sign`, `verify --require-signature`; Epiphanes key by default | Tested: tamper, wrong key, broken trailer |
| Benchmark registry (THME-3024) | `src/bench`: strict task files and result records with every Table R2 field; `thme bench list/validate/verify-dataset` | Tested: malformed files refused, records round-trip, record-task mismatch caught |
| Ink glass in the Studio | Live 3D marks the layer the forward pass is on with ink glass and a manga ink splash; splash geometry shared with the figure; README GIFs re-recorded | Tested: cursor order, sheen sweep, splash shapes; figure frames byte-identical; frames checked by eye |
| Isometric figures in Rust (THME-3033) | `engine::iso`: the anatomy kit's core ported to Rust (camera, extruded solids with four-tone shading, painter's order, lines, dots, wires, card), with CSS-free SVG output; `thme figure MODEL` draws a model's anatomy ([showcase](docs/figures.md)) | Tested: 48 cases byte-identical to the kit's own output; figure geometry follows bytes and bits; rendered and checked in both themes |
| Scan on import (v0.2.7.3) | Every model load (CLI, MCP server, Studio) runs the scanner first and refuses on a high or critical finding; `--allow-unsafe-model` turns that into a warning | Tested: clean model loads; planted pickle refused, allowed with the override; injected template refused |
| Benchmark charts (THME-3032) | `thme bench chart`: scores with intervals, paired changes against a baseline, a model-by-benchmark heatmap; `engine::viz` interval plot | Tested: row and cell counts, signs of paired changes, evidence labels; rendered and checked |
| Benchmark runner, imported mode (THME-3031) | `thme bench score`: outputs from any tool (answers, log-likelihoods or pass counts) scored with the metric library into a complete result record, labelled imported | Tested: generation, likelihood and pass@k outputs; partial, duplicate and unknown outputs refused; Table R3 interval reproduced |
| SVG visual engine (THME-3007) | `engine::viz`: deterministic SVG line plots (log axis), heatmaps, scatter with a required caption, layered dataflow graphs, Pareto fronts; evidence label on every chart; palette in `assets/chart-themes.json`, shared with the chart script | Tested: element counts match data, byte-identical output, log-axis and cycle errors; rendered and checked in light and dark |
| Contamination check (THME-3030) | `bench::contamination`: normalized n-gram overlap between benchmark items and corpora, streamed; `thme bench contamination` lists overlaps and fails | Tested: planted copies found through case, punctuation and line breaks; partial copies give their fraction; clean corpora find nothing |
| Claim register (THME-3000) | [docs/research/claim-register.md](docs/research/claim-register.md): all 135 dossier claims with ID, status, section, page and note, generated from one JSON file; checked in CI | Statuses copied from the dossier; citations marked unverified |
| Versioned schemas (THME-3009) | JSON Schemas for benchmark tasks, result records and quality gates beside the recipe schema; each validates a committed example | Tested: examples pass the schema and the Rust loader; broken copies fail both |
| Three-state gate (THME-3029) | `GateSpec::judge` decides pass, fail or inconclusive from a degradation interval (point measures unchanged); `bench::compare` pairs two result records; `thme bench gate` | Tested: synthetic cases with known decisions; a 60-item set is inconclusive where the point gate passes |
| Benchmark statistics (THME-3028) | `bench::stats`: Wilson and percentile-bootstrap intervals, paired bootstrap, exact McNemar, required-items calculator, Holm correction; seeded resampling; `interval_for` fills a result record | Tested: every Table R3 value, the R.5 item counts, simulated coverage |
| Metrics library (THME-3027) | `bench::metrics`: answer extraction, exact and normalized match, numeric tolerance, likelihood choice with ties scored as misses, unbiased pass@k; `TaskSpec::score_output` | Tested: dossier Table R3 pass@k values, pass@k against enumeration for n <= 10, hand-computed cases |
| Sandbox design (THME-3020, design part) | [docs/sandbox.md](docs/sandbox.md): threat model, one fail-closed interface, layers per OS, 13 escape tests, dependency proposal | Design only; nothing built |
| No-panic rule, GUI split, glossary | Compiler-enforced; Studio tabs as modules; `CONTEXT.md` | Tested |
| Toolchain 1.100.0 | Pinned compiler bumped to 1.100.0 (`rust-toolchain.toml`); MSRV is 1.95 | fmt, clippy and tests green on 1.100.0 |
| Scanner: deflate pickles and NumPy object arrays (THME-3022, parts 1-2) | `thme scan`: deflate-compressed pickles in zip containers; `.npy`/`.npz` object arrays | Tested: 16 scan tests |
| Scanner: Keras, ONNX and oversize pickles (THME-3022, parts 3-5) | `thme scan`: Keras Lambda and custom layers in `.keras`; ONNX external-data path traversal and custom domains; the first 256 MiB of an oversize pickle is still judged | Tested: scan fixtures for each rule |
| ODE steppers (dossier WP6, ROADMAP v0.2.5.6) | `src/engine/ode.rs`: `FixedMethod::Rk4`, the Dormand-Prince 5(4) pair `dopri5_step` with step control and the adaptive `integrate_adaptive` driver; Euler, RK4 and Dormand-Prince steppers are error-order tested on the decay and oscillator equations | Tested: ratios 2 and 16, step control lands on t1; no measured figure |
| Optimal transport (dossier WP4, ROADMAP v0.2.5.4) | `src/engine/transport.rs`: northwest-corner start, plain-domain and log-domain Sinkhorn, mass conservation and infeasibility errors, oracle tests (brute-force permutation polytope and sorted 1-D cost) | Tested against hand-written oracles; no measured figure |

### Done 17 December 2026

| Item | What shipped | Evidence |
| :--- | :--- | :--- |
| Bonsai native CUDA decode (THME-3195) | Qwen3.5 hybrid Q2_0 on the GPU, CUDA-graph decode, tensor-core prefill, prefix cache | Logits match llama.cpp top-5; single runs, no report yet |
| MTP speculative decoding (THME-3196) | Draft one, verify two, rollback; 79 percent accepted | 44.7 against 30.2 tokens/s, identical text, one 120-token run |
| `thme serve` (THME-3197) | OpenAI-compatible, token streaming, cancel, shared Engine | 13 unit tests, live run on Bonsai |
| GPU quantization kernels (THME-3199) | 11 GGML types, loader and embedding support | 22 ignored GPU tests pass against the CPU decoders |
| New shell and panes (THME-3201, 3203) | Chat, Terminals, Models, Server, Share, Options, Lab | Hand test: `docs/gui-hand-test-2026-12-17.md` |

### Done 18 and 19 December 2026

| Item | What shipped | Evidence |
| :--- | :--- | :--- |
| Calculus laws I to V (THME-3209 to 3213) | `src/calculus/` KL identity and bounds, depth cascade, KV water-filling, hedged gate, 16-ary Epi-Tree with quantized bounds, each behind a switch | Oracle tests; no model run |
| Law VI and split-K decode (THME-3214) | CPU references (split-K merge, Zipf embedding, SWAR ternary dot) and CUDA split-K decode | 32 percent faster decode at 3,408 tokens of context, identical output; [report](docs/benchmarks/bonsai-27b/splitk-2026-12-18.md) |
| MTP depth (THME-3196) | `--mtp-depth` 1 to 3, depth 2 the default | 31.0 plain, 52.7 tokens/s at depth 2; [report](docs/benchmarks/bonsai-27b/mtp-depth-2026-12-18.md) |
| Calculus switch in serve, share expiry, KL evaluator (THME-3217, 3205, 3225, 3209, 3212) | `--calculus-off`, server-enforced share expiry, `thme evaluate --base-url/--candidate-url` | Unit tests; no live tunnel or model run |
| Ports (THME-3192, 3199, 3086, 3082) | Rotated KV quantization (opt-in), MXFP4 and NVFP4 blocks, GPU driver kind, VRAM and RAM reserve | Unit tests; not measured on a real model |
| Serve harness and Review page (THME-3224 to 3230, 3232) | Claude brain, KV and context flags with fit check, preamble and `brief`, `spawn_agent`, tool-call retry, Review page, Qwen3 q/k norm | Unit tests; Review page checked on screen |

### Now: committed, in progress

| Track | Item | Status | Depends on |
| :--- | :--- | :--- | :--- |
| Formats and calibration | **GPTQ-style rounding** (THME-2205) | Done 27 November 2026: measured on both models (`gptq_comparison.json`); K-quants not supported | Calibration |
| Formats and calibration | **llama.cpp compatibility check** (THME-2208) on synthetic exported files; the runtime check runs only when a tool is configured | In part: the checker and a manual llama.cpp load are done (`llama_cpp_load.json`); the CI runtime step is not configured (THME-3068) | Exporter |
| Security | **Scanner coverage** (THME-3022, v0.2.7.2): legacy HDF5 `.h5` Keras files | Done in part: `.h5` is searched for Lambda and custom layers; compressed or fragmented attributes can be missed | Scanner v1 |
| Quality and evidence | **Benchmark runner, native and bridged modes** (v0.2.8.3, THME-3074 and 3075): one Rust process, model loaded once, progress and run metrics in every report | Not started | GPU perplexity path (done), run metrics |
| Quality and evidence | **Quality gate v2** (THME-3077): relative margin for high-perplexity models, absolute for low | Done 27 November 2026 (`--gate` selects v2; v1 stays the default) | Gate versioning |
| Memory and speed | **Memory experiments on Pythia-14M** (unified concept note, private): token-frequency count, per-row-band precision, vocabulary-subset drafting, int8 KV | Not started | KV cache (done), `.epiph` encodings (THME-3078) |
| Memory and speed | **Bonsai on THME, native CUDA** (THME-3195, 3196, 3198): Qwen3.5 hybrid 27B Q2_0 decodes 31.0 tokens/s plain and 52.7 with MTP depth 2, the default (RTX 4060 Ti, three prompts, [report](docs/benchmarks/bonsai-27b/mtp-depth-2026-12-18.md)) | Done in part: MTP acceptance rates not recorded; llama.cpp on the Hermes setup still leads (about 60 tokens/s); dense LLaMA and Qwen3 native decode open (THME-3207) | Reference forward pass |
| Memory and speed | **All quantization types on the GPU** (THME-3199): single-token kernels and tests for 11 types | In progress: batched kernels added 18 December (12 GPU tests match the CPU); speed rows and real-model runs open | THME-3195 |
| Plug and play workspace | **`thme serve`** (THME-3197): OpenAI-compatible server with token streaming and cancel | Done; Hermes run pending | THME-3195 |
| Plug and play workspace | **New shell window and terminal panes** (THME-3201, 3202, 3203): hand-tested, 18 defects listed in `docs/gui-hand-test-2026-12-17.md` | In review; fix pass ready (THME-3202), first colour and chat fixes landed 18 December, not yet seen in the running app | `thme serve` |
| Plug and play workspace | **Agent sidecar, share link, one-download package** (THME-3204, 3205, 3206) | Sidecar and package not started; Share page controls and `--share` modes built and unit-tested, no real tunnel run | New shell |
| Plug and play workspace | **Serve harness** (THME-3225 to 3230): `--brain claude`, PolyStrata bridge (MedGemma 2 26B runs through it), `--kv-type`, `--ctx` and fit check, preamble and `brief`, `spawn_agent`, tool-call retry, Review page | Built and unit-tested; not run live except the PolyStrata run; native context up to 65,536 built but not measured past 4,096, no 256k measurement (THME-3227) | `thme serve` |
| Plug and play workspace | **v0.3.0** (THME-3037 to 3042): discover, doctor and tokenizer are done on fixtures; Studio chat, Hub download, bridges, first-run guide, notebook bridge and installs are open | Partly done | Reference forward pass |
| Engine | **Unified engine port** (THME-3108, [plan](docs/research/unified-engine-port-plan.md)): first slice is rotate-before-quantize for the KV cache (Pythia-14M keys), second is imatrix and the missing encoders against local `llama-quantize` | Not started | Compatibility report |
| Quality | **Deferred v0.2 rows with a small gap**: see the [closure table](docs/status/v0.2_closure.md) (quantized kernels, peak memory, KV sweep to 2,048, allocator on real cost tables) | Not started | [Drift protocol](docs/research/measurement-drift-protocol.md) |
| Recovery | **PyTorch bridge** for the remaining v0.2.3 rows (calibration data, exit heads, dossier section) | Not started | QAD-LoRA pipeline (done) |

### Next: planned

| Track | Item | Depends on |
| :--- | :--- | :--- |
| Quality and evidence | **Full PS-16 transposition** (THME-3109): bias, variance and correlation tests, three operating levels, per-block paired losses; absolute threshold stays 20 until then | Per-block losses from `thme evaluate` |
| Quality and evidence | Native and bridged benchmark runner (v0.2.8.3, THME-3074 and 3075) | GPU perplexity path (done) |
| Memory and speed | Quantized kernels, peak memory, roofline calibration, speculative decoding end to end (v0.2.4.4 to .8) | Compatibility report |
| Epiphanes model format | GPU weight budget wiring (THME-3090), flexible encodings (THME-3078) | Exact allocator |
| Security | Permission record wired to a reverse-engineering feature; safety layers in serve, chat and MCP (v0.2.7.4, .8) | Architecture inference |

### Later: direction

| Track | Item |
| :--- | :--- |
| Rust everywhere | Owner direction: engine, 3D visuals and speed in Rust; `scripts/*.py` as Rust commands over time |
| Translation layer | Graph builders for GPT-NeoX and Gemma, executed graph, layout planner, architecture inference on real files (v0.2.9.1 to .5) |
| Routing and needles | Calibration metrics, routers, hierarchical scoring, needle training (WP21-25) |
| Distillation and autonomy | Teacher cache, losses, fidelity report, student planner; hosted-teacher output is test-only until the provider's permission is held |
| GPU | CUDA backward pass inside THME shelved to v0.5 (THME-3107); GPU runtime and placement |
| Studio | Visual check of every tab and re-recorded screenshots (v0.4, THME-3069) |
| Release | Commercial release after the open-source foundations are complete; version to be decided. Reserved: developer sandbox (THME-3020; [docs/sandbox.md](docs/sandbox.md)) |

### Pending measurement

Model runs are allowed on Pythia-14M and SmolLM-135M only, by decision, until results are stable.

| Item | What is ready | What is pending |
| :--- | :--- | :--- |
| AWQ-style scaling (v0.2.2.4) | Measured on both models with controls | C4 out-of-domain arm and the 8k and 131k size check |
| Exact versus greedy allocation (THME-3002) | Implemented and tested | Comparison on real cost tables |
| QAD-LoRA recovery | SmolLM-135M measured | Pythia-14M; a wider learning-rate grid (the pilot chose the grid edge 1e-3) |
| Throughput and compatibility | Measured once | Repeats under the drift protocol |
| KV cache precision | Both models measured | Cause of the Pythia-14M loss (keys); long-context quality |

### Out of scope

- Any feature that removes or disables a model's safety behaviour.
- Extracting a model through a provider's interface.
- Reverse-engineering a model without the owner's permission record.

### Risks

- **Measurement scope.** All measured results come from two tiny models (14M and 135M parameters);
  effects may differ at larger scale, and the 0.45 perplexity gate is unfair to a model whose
  perplexity is 114 (THME-3077).
- **Dependencies to approve.** Signing, compression and compressed-pickle scanning each need a
  pure-Rust crate; each is proposed with its licence and binary-size cost before it is added.
- **Legal review.** Format-name trademark (THME-3017) and the commercial licence wording need a
  lawyer before any announcement.

### Changes this update (27 November 2026)

- Closed v0.2 (61 of 90 Done, 29 Deferred with named gaps) and rewrote Now, Next and Later from that table. Added the 27 November results to Done. Removed items that are finished (GPTQ, Hadamard, llama.cpp check, quality gate v2).
- Decisions: PyTorch with PEFT as the v0.2.3 trainer now; CUDA backward pass shelved to v0.5; PS-16 absolute threshold stays 20 until the full transposition; hosted-teacher output is test-only.

### Changes in the previous update (20 November 2026)

- Done and measured: HF cross-check, KV cache decode speedups, GPU path and GPU perplexity, AWQ comparison on both models with controls, baseline re-measurement after the FP16 fix (details in Done this week). Every figure comes from a committed report; the CPU timings of the GPU comparison were taken on a shared machine and the reports say so.
- Done (audit): VS Code extension, release pipeline, hygiene and subprocess timeout fixes (THME-3048 to 3054, part); allowed roots for MCP are documented as planned.
- Corrected: the Hugging Face cross-check report run names now say that the reference, not THME, ran on CPU or CUDA; the README and dossier no longer describe the cross-check as open or paused; the mixed-format average in the owner's v2.1 draft is 3.05 bits per parameter, not 2.45 (private log).
- Added to the backlog: run planner tickets THME-3055 to 3066 (Pathfinder), provenance ledger (3071), Rust benchmark runner and run metrics (3074, 3075), sidebar example text (3076), quality gate v2 (3077), flexible `.epiph` encodings (3078).
- Decision: training uses a PyTorch bridge first and a Rust backward pass later; benchmarks move to the GPU once it is faster than the CPU (it now is, on both small models).
- Not done: Studio visual check (moved to v0.4, THME-3069), the C4 arm, Hadamard and GPTQ measurements, release of v0.2.0.

### Changes in the previous update (19 November 2026)

- Done: build repaired for eframe and egui 0.37, wgpu 30 and sysinfo 0.40 (fmt, clippy and the test suite green; `cargo deny check` passes without the two advisory ignores); GPTQ rounding rewritten to the reference algorithm and tested on synthetic matrices; wgpu GPU kernels pass their eight tests on one RTX 4060 Ti (no speed figure claimed).
- Corrected: the scanner ticket (THME-3022) is back to *ready*, because legacy `.h5` files are flagged, not inspected; the Studio no longer loads a model from a developer-machine path at startup.
- Cleaned: `agent-hub` and 18 unrelated `neutron-*` crates moved out of the repository; only `neutron-gpu` remains as a workspace member.
- Done (Haiku builder agents, Hermes paused): third-party register and CI check (THME-3034); GGUF checks for structure, data section and metadata keys, first part of THME-2208 (the llama.cpp run is not done); `.epiph` placement plan in the manifest with `pack --placement` and `verify` (THME-3016, format 1.2); per-layer figure GIF code (THME-3039); Studio provenance labels for twelve values (THME-3035). 61 new tests since the 14 November status board (495 to 556), all on synthetic data. Still open: a visual check of the layers figure, the two remaining audit items in THME-3035, and recaptured Studio screenshots.
- Done later on 19 November: `thme discover` (THME-3040, model discovery across the Hugging Face cache, Ollama, LM Studio and llama.cpp, tested on fake folder layouts only); the stale benchmark reports, charts and dossier were removed (THME-3023) because they were measured before the FP16 rounding fix, and the scripts and CI stay; README figures and a plug-and-play section; Pythia-14M downloaded for local testing (Apache-2.0, not committed).
- Not done: Studio recordings. The other Studio tabs do not move and the Live 3D crop needs adjusting, so re-recording waits until the whole thing is finalized, as the owner asked (THME-3039 covers the figure GIFs, which are separate).
- Added to the backlog: `thme doctor` (3041), bridges to existing tools (3042), review of the `neutron-iso` anatomy port (3043), re-measuring on Pythia-14M (3044).
- Added to the backlog (triage): third-party code register (3034), mock and simulated data in the Studio (3035), LoRA training (3036), tokenizer and chat templates (3037), Studio chat tab (3038), live-layers figure (3039).
- Added milestone v0.3.0 Plug and Play Workspace (nine sub-milestones, THME-3037 to 3042). Done: discover, doctor, and the tokenizer and chat templates, all tested on fixtures only. Open: the Studio chat tab, Hub download, bridges, first-run guide, notebook bridge and installs.

### Changes in the previous update (14 November 2026)

- Done: scanner coverage parts 1-5 (deflate pickles, NumPy object arrays, oversize pickles,
  Keras, ONNX), toolchain 1.100.0, ODE steppers (WP6), optimal transport (WP4), ink-glass
  treatment in the Studio Live 3D view.
- Now: GPTQ-style rounding and the llama.cpp check move up from Next; legacy Keras `.h5` stays.
- Next: `.epiph` placement plan (THME-3016) and lossless compression (THME-3015).

### Changes in an earlier update (13 November 2026)

- Added the engine, `.epiph` and security tracks from the research dossier v3.1 and the owner's
  direction; existing milestones keep their numbers.
- Commercial licensing moved from "available" to "planned for a later release".
- Measurement-dependent items moved to *Blocked* while model runs are paused.

---

## Milestones in detail

## Where things stand

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontFamily': 'Chakra Petch, Bahnschrift, Arial Narrow, sans-serif', 'primaryColor': '#ffffff', 'primaryTextColor': '#0b0b0b', 'primaryBorderColor': '#0b0b0b', 'lineColor': '#0b0b0b', 'secondaryColor': '#f6f6f4', 'tertiaryColor': '#ffffff', 'clusterBkg': '#f6f6f4', 'clusterBorder': '#0b0b0b', 'edgeLabelBackground': '#ffffff', 'noteBkgColor': '#ffffff', 'noteBorderColor': '#0b0b0b', 'actorBkg': '#ffffff', 'actorBorder': '#0b0b0b', 'signalColor': '#0b0b0b', 'labelBoxBkgColor': '#ffffff'}}}%%
flowchart LR
    classDef done fill:#0b0b0b,stroke:#0b0b0b,stroke-width:2px,color:#ffffff;
    classDef active fill:#ffffff,stroke:#0b0b0b,stroke-width:4px,color:#0b0b0b;
    classDef next fill:#ffffff,stroke:#0b0b0b,stroke-width:1.5px,stroke-dasharray:4 3,color:#52514e;

    A["v0.1.0 – v0.1.9<br/>Foundations<br/>implemented"]:::done
    B["v0.2.0<br/>Measured core"]:::done
    C["v0.2.1<br/>Recipe and BYOA lab<br/>done"]:::done
    D["v0.2.2<br/>Formats and calibration"]:::done
    E["v0.2.3<br/>Recovery and distillation"]:::done
    F["v0.2.4<br/>Runtime, speed, KV cache"]:::done
    H["v0.2.5<br/>Math engine"]:::done
    I["v0.2.6<br/>Epiphanes model format"]:::done
    J["v0.2.7<br/>Security and trust"]:::done
    K["v0.2.8<br/>Quality gate, benchmarks"]:::done
    L["v0.2.9<br/>Translation layer,<br/>convergence"]:::done
    M["v0.3.0<br/>Plug and play workspace"]:::active
    G["v0.3<br/>Routing, distillation,<br/>GPU, scale-out"]:::next
    A --> B --> C --> D --> E --> F --> H --> I --> J --> K --> L --> M --> G
```

<sub>Solid ink: closed (v0.2 closed 27 November 2026, 61 rows done and 29 deferred with a named gap, [closure table](docs/status/v0.2_closure.md)) · thick frame: in progress · dashed: next. There is no v0.2.0 release: THME is in in-house testing and development, and the first release will be a beta once it beats other engines (owner decision, 20 December 2026).</sub>

### Evidence levels

Every milestone item is tagged with the strongest evidence behind it.

| Level | Meaning |
| :--- | :--- |
| **Measured** | Produced by a real forward pass; the report is committed under `docs/benchmarks/` |
| **Tested** | Behaviour covered by unit, integration or fuzz tests; no quality or speed figure claimed |
| **Estimate** | Analytic model or nominal bit-width arithmetic; must be labelled wherever shown |
| **Simulated** | Synthetic data; must be labelled wherever shown |

### What the v0.1 series delivered, by evidence level

The v0.1 milestones were marked complete when their code landed. The first measured run
(November 2026) showed that several of them produce estimates rather than measurements.
They remain complete as implementations; the table records what each can be relied on for.

| Milestone | Delivered | Evidence level today |
| :--- | :--- | :--- |
| v0.1.0 Core foundations | Zero-copy SafeTensors/GGUF import, IR, Studio, recipe engine | Tested |
| v0.1.1 Path hygiene and CI | 3-OS CI, path-leak guard, release workflow | Tested |
| v0.1.2 Format correctness | 28 GGML types, block decoders, fuzz suite | Tested |
| v0.1.3 BYOA and REA-LLM | Algorithm registry, rebuilder, EWHA energy model | Tested; energy figures are Estimates |
| v0.1.4 Quality gate | Gate decision logic, external evaluator bridge | Gate logic Tested; its built-in perplexity was an analytic proxy. Superseded by the measured gate in v0.2.0 |
| v0.1.5 Surgery daemon and 8 paradigms | MCP server, VS Code extension, PyTorch bridge, paradigm converter | Tested; converted models not evaluated |
| v0.1.6 Speculative decoding | Draft extraction, tree masks, Leviathan speedup formula | Speedups are Estimates |
| v0.1.7 Roofline profiler | Hardware database, intensity, cache and thermal models | Estimates from published specifications |
| v0.1.8 Quantization exporter | GGUF v3 and SafeTensors writers, BitNet packer, streaming I/O | Q8_0 GGUF export Measured; other formats Tested |
| v0.1.9 Co-surgery loop | State machine, Pareto 3D, watchdog | Tested; quality scores Simulated (analytic proxy) |

---

## v0.2.0 — Measured core (CLOSED; no v0.2.0 release)

**Goal:** a real forward pass, a measured quality gate, and published numbers that regenerate
from committed reports.
**Exit criteria:** every figure in the README and dossier traces to a report in
`docs/benchmarks/`; the analytic perplexity proxy is removed from, or labelled in, every
user-facing path.

| # | Item | Status |
| :--- | :--- | :--- |
| v0.2.0.1 | Reference CPU forward pass: LLaMA family and GPT-NeoX (`src/inference/`) | **Done**: measured on SmolLM-135M and Pythia-14M |
| v0.2.0.2 | WikiText-2 tokenization with provenance and hashes (`scripts/prepare_eval_tokens.py`) | **Done** |
| v0.2.0.3 | Measured quality gate: source vs exported GGUF vs recipe (`examples/production_verification.rs`) | **Done**: re-measured on both models after the FP16 fix (20 November 2026, `verification_report.json`) |
| v0.2.0.4 | Dossier and charts generated only from reports (`scripts/generate_dossier.py`, `scripts/generate_charts.py`) | **Done**: reports removed 19 November 2026 and regenerated 20 November 2026 |
| v0.2.0.5 | Measured experiments: precision sweep with random-placement control, depth probe | **Done**: precision sweep and depth probe re-measured on both models (20 November 2026) |
| v0.2.0.6 | Cross-check the forward pass against the Hugging Face reference (logit agreement on fixed prompts) | **Done**: largest logit difference 1.9e-4 (Pythia-14M) and 2.1e-5 (SmolLM-135M) against the fp32 reference, tolerance 0.005 (`docs/research/hf-cross-check-*.json`) |
| v0.2.0.7 | Retire the analytic proxy from `thme validate`, the MCP quality tool and the co-surgery loop; route them through the measured gate | **Done**: `thme validate --report` gates measured reports; `thme co-surgery MODEL --tokens` scores candidates with the forward pass (`QualityEvaluator`, `MeasuredEvaluator`); supplied-value and proxy paths are labelled, including the Studio Co-Surgery tab |
| v0.2.0.8 | Real Studio screenshots (`scripts/capture_studio.ps1`); fix missing-glyph labels and overlapping text in the Layer Tweaker dataflow row; show measured reports in the Studio | **Done** except showing measured reports in the Studio (moved to v0.2.1.9) |
| v0.2.0.9 | Release engineering: LTO binaries, Minisign/GPG signing, SHA-256 manifest, clean-machine test, manual and man page | **Deferred** (27 November 2026): by owner decision: the release step stays open; signing and clean-machine parts are implemented. Re-verify at tag time. Earlier note: Implemented in v0.1.x workflows and hardened on 20 November 2026 (THME-3049); the release and verify steps have not run on GitHub yet; to be re-verified at tag time. Owner decision, 20 December 2026: no v0.2.0 release; the first release will be a beta once THME beats other engines. |

## v0.2.1 — Recipe and BYOA lab

**Goal:** any recipe or BYOA algorithm can be evaluated, searched and compared with measured costs.
**Exit criteria:** a searched recipe beats both uniform formats and random placement at matched
nominal size on two models, across at least five random seeds.

| # | Item |
| :--- | :--- |
| v0.2.1.1 | `thme evaluate --recipe <file>`: run any recipe JSON through the measured gate and write a report. **Done**: unsupported operations are refused or, with `--allow-partial`, listed as not evaluated |
| v0.2.1.2 | BYOA algorithms callable from recipes with a declared, testable encode/decode contract. **Done**: `WeightContract` classifies every rule; `thme evaluate --algorithms` measures reconstructing rules; rotations only inside `RotatedQuantize`; mixers and `AffineProject` are refused with a reason |
| v0.2.1.3 | Measured cost table: per-tensor Δ perplexity for each candidate format, cached per model and corpus. **Done** (`thme search`, layer or tensor granularity) |
| v0.2.1.4 | Greedy allocator driven by the measured cost table, with a size budget. **Done** (`thme search --budget`) |
| v0.2.1.5 | Global refinement: re-evaluate whole candidates to correct non-additive interactions. **Done** (first version: measure the whole candidate, revert moves until it passes) |
| v0.2.1.6 | Random-placement controls generated automatically for every searched recipe (n ≥ 5, distinct draws). **Done** (`--controls`, default 5) |
| v0.2.1.7 | Measured Pareto front (size vs Δ perplexity) plotted from reports. **Done**: `thme search --pareto-budgets`, Pareto chart and dossier section (rendered once a search report is committed) |
| v0.2.1.8 | Separate calibration, validation and test token sets; search never reads the test set. **Done**: calibration, validation and an optional held-out test slice (`--test-tokens`) |
| v0.2.1.9 | Studio recipe workbench: load a recipe, preview its layer composition in the Live 3D view, run the gate, view the report. **Done** (Live 3D tab: recipe and BYOA fields, recipe-applied runs, Run gate) |

**Studio Live 3D view.** Delivered in v0.2.0: forward-pass probe, background worker, software
3D renderer, anomaly detection, synthetic demo. Planned extensions, in order:

1. Per-head attention maps and per-token flow (which positions feed which).
2. Weight-level drill-down from a hovered tile into the matrix inspector.
3. Side-by-side source vs candidate, with per-tile difference.
4. Loops and exits drawn from real schedules (v0.2.3), and α/β/γ sub-matrices and the router
   once those representation families exist.

## v0.2.2 — Formats and calibration

**Goal:** heterogeneous artifacts that are smaller than uniform Q8_0 and pass the gate.
**Exit criteria:** a per-tensor-format GGUF smaller than uniform Q8_0 passes the gate on
SmolLM-135M, measured from the written file.

| # | Item |
| :--- | :--- |
| v0.2.2.1 | Per-tensor formats in the GGUF writer, so the recipe and the artifact are the same thing. **Done**: `thme export --recipe` writes each tensor in its assigned format (FP16, Q8_0, Q4_0, Q4_K, Q5_K, Q6_K, TQ1_0; FP32 and 1-D tensors as stored); a test re-imports the file and reproduces `thme evaluate`'s perplexity, with bit-identical weights. Norm epsilon and RoPE base now travel through GGUF metadata instead of fixed defaults |
| v0.2.2.2 | Q4_K, Q5_K and Q6_K encoders with round-trip tests against the decoders. **Done**: GGML-layout codecs (`src/exporter/kquant.rs`) checked against hand-built blocks; the forward pass reads K-quant tensors; `q4_k`, `q5_k`, `q6_k` usable in recipes, `thme evaluate` and `thme search --formats` |
| v0.2.2.3 | Calibration activations captured from the forward pass. **Done**: the probe records per-input-channel mean \|x\|, rms and max \|x\| for every linear tensor; `thme calibrate` merges them over calibration windows and saves them keyed by tensor name (`inference::calibration`) |
| v0.2.2.4 | Activation-aware scaling (AWQ-style). **Done**: measured on Pythia-14M and SmolLM-135M with controls (20 November 2026). Implemented: `thme.awq_q4_0` and `thme.awq_q4_k` BYOA rules (`inference::awq`) choose a per-channel scale exponent by activation-weighted error, using `thme evaluate --calibration`; tested on synthetic weights and the synthetic model. Measured on both models against plain Q4_0 (`docs/benchmarks/*/data/awq_calibration.json`); the C4 arm and the size check are open |
| v0.2.2.5 | Second-order rounding (GPTQ-style). **Done** (27 November 2026): GPTQ-style rounding measured on both models against round-to-nearest, AWQ and the ceiling under a pre-registered rule (`docs/benchmarks/*/data/gptq_comparison.json`). Earlier note: Implemented: Q4_0 and Q8_0 rounding follows the reference algorithm; tested on synthetic matrices, not measured on a real model |
| v0.2.2.6 | Randomized Hadamard rotation of weight inputs (QuaRot-style), measured with and without. **Done** (27 November 2026): rotation measured with and without on both models, four arms, pre-registered 1 percent rule (`docs/benchmarks/*/data/hadamard_comparison.json`); the committed result is that 4-bit and ternary arms were unusable on both, so no benefit is claimed |
| v0.2.2.7 | SmoothQuant-style scale migration for activation outliers. **Done**: `inference::smoothing` folds per-channel scales (from calibration max \|x\|) into the preceding RMSNorm or LayerNorm and the linears that read it, for LLaMA and GPT-NeoX; tests confirm unchanged outputs before quantization. Its effect after quantization is not measured |
| v0.2.2.8 | Format compatibility checks against llama.cpp on exported files. **Done** (27 November 2026): exported SmolLM-135M loads in llama.cpp (CPU, CUDA, Vulkan) and its greedy tokens equal THME's on 5 prompts (`docs/benchmarks/smollm-135m/data/llama_cpp_load.json`, `compatibility.json`, `engine_compare.json`); more quantization types are a gap, not part of this row. Earlier note: Implemented in part: a GGUF checker (structure, data section, metadata keys); the run through llama.cpp is open |
| v0.2.2.9 | Measured artifact size, including scales and metadata, in every report. **Done**: `thme evaluate` and `thme search` write the candidate as a per-tensor GGUF and report `export.artifact_bytes` beside the nominal estimate (`--artifact` keeps the file); candidates the exporter cannot write are reported as not measured, with the reason |

## v0.2.3 — Recovery and distillation

**Goal:** recover quality lost to aggressive formats such as ternary.
**Exit criteria:** a ternary-heavy candidate recovers to within the gate on Pythia-14M, then on
SmolLM-135M, evaluated on held-out tokens.

| # | Item |
| :--- | :--- |
| v0.2.3.1 | Backward pass for the reference model (or a bridge to an external trainer). **Done** (27 November 2026): Rust backward pass and LoRA checked against Hugging Face to about 1e-12 on a tiny LLaMA, and a PyTorch bridge (`scripts/train/`) is the external trainer (decision of 27 November 2026); Gemma blocks not attempted |
| v0.2.3.2 | Quantization-aware distillation against the source model's logits. **Done** (27 November 2026): quantization-aware distillation from the float32 teacher into a Q4_0 student, pre-registered, on SmolLM-135M (`docs/benchmarks/smollm-135m/data/qad_lora.json`); Claude as teacher is test-only |
| v0.2.3.3 | LoRA recovery adapters on quantized weights, merged with the existing LoRA merger. **Deferred** (27 November 2026): LoRA recovery on the Q4_0 student is measured (perplexity 23.70 to 20.41) but merged by PyTorch; merging through THME's own LoRA merger is not shown; to v0.3 |
| v0.2.3.4 | Teacher-assisted calibration data, with an independent evaluation set. **Deferred** (27 November 2026): teacher-assisted calibration data not built; the distillation design is in `docs/research/distillation-pipeline-design.md`; to v0.3 |
| v0.2.3.5 | Training-time loop and early-exit objectives (the depth probe as the measuring tool). **Deferred** (27 November 2026): training-time loop and early-exit objectives not built; to v0.3 |
| v0.2.3.6 | Exit heads trained per depth; settling curves re-measured. **Deferred** (27 November 2026): exit heads not trained; to v0.3 |
| v0.2.3.7 | Recovery cost accounting: tokens, time and energy where measurable. **Done** (27 November 2026): adapter bytes, trainable parameters, training seconds and tokens seen recorded for the recovery run (`docs/benchmarks/smollm-135m/data/qad_lora.json`, `results.cost`); energy not measured |
| v0.2.3.8 | Overfitting guard: recovery data disjoint from evaluation data. **Done** (27 November 2026): training windows come from the WikiText-2 train split, disjoint from validation and the held-out test tokens, stated in the report (`qad_lora.json`, `data.disjointness`) |
| v0.2.3.9 | Recovered-candidate reports in the dossier. **Deferred** (27 November 2026): recovered-candidate section in the dossier not generated; to v0.3 |

## v0.2.4 — Runtime, speed and KV cache

**Goal:** measure speed and memory, not only quality.
**Exit criteria:** tokens per second, peak memory and KV-cache bytes are measured on named
hardware for the source and for a passing heterogeneous candidate.

| # | Item |
| :--- | :--- |
| v0.2.4.1 | Incremental decoding with a KV cache in the reference runtime. **Done** (THME-3070): paired speedups 4x to 12x on the two small models, cache bytes match the estimate |
| v0.2.4.2 | KV-cache bytes measured across a context-length sweep. **Deferred** (27 November 2026): measured at 23, 71 and 263 tokens; the sweep to 2,048 and KV precision runs are in `kv_precision_ppl.json`; the full byte sweep is open; to v0.3. Earlier note: **In progress**: measured at 23, 71 and 263 tokens; the full sweep to 2,048 is open |
| v0.2.4.3 | Prefill and decode throughput measured on CPU. **Deferred** (27 November 2026): CPU and GPU throughput measured once (`decode_speed.json`, `gpu_profile.json`); repeats under the drift protocol are open; to v0.3. Earlier note: **In progress**: measured on CPU and GPU (`decode_speed.json`, `gpu_profile.json`, `gpu_perplexity.json`) |
| v0.2.4.4 | Quantized kernels that compute directly on Q8_0 and Q4 blocks. **Deferred** (27 November 2026): quantized kernels not built; to v0.3 |
| v0.2.4.5 | Peak resident memory measured per run. **Deferred** (27 November 2026): peak resident memory per run not measured; to v0.3 |
| v0.2.4.6 | KV-cache quantization, measured against long-context quality. **Deferred** (27 November 2026): KV precision measured on both models (`docs/benchmarks/*/data/kv_precision_ppl.json`) but not against long-context quality, and the Pythia-14M cause is open; to v0.3 |
| v0.2.4.7 | Roofline model calibrated against measured kernel timings. **Deferred** (27 November 2026): roofline calibration not done; to v0.3 |
| v0.2.4.8 | Speculative decoding measured end to end, replacing formula estimates. **Deferred** (27 November 2026): speculative decoding not measured end to end; to v0.3 |
| v0.2.4.9 | Energy measurement where hardware counters are available, with the method stated. **Deferred** (27 November 2026): energy counters not confirmed on this machine; to v0.3 |

## v0.2.5 — Math engine foundations

**Goal:** validated numerical primitives in `src/engine`, each tested against an oracle outside
its own code, with one implementation per method (research dossier v3.1, Appendix M).
**Exit criteria:** every primitive returns `EngineResult`, never panics on bad input, and passes
its oracle tests; no method is implemented twice in the crate.

| # | Item | Status |
| :--- | :--- | :--- |
| v0.2.5.1 | Engine error type and finite-value guard (WP1, THME-3001) | **Done**: every variant reached by a test |
| v0.2.5.2 | Exact dynamic-programming allocator beside greedy and thresholds (WP2, THME-3002) | **Deferred** (27 November 2026): the allocator matches exhaustive search (done-means met); the comparison on real measured cost tables needs model runs; to v0.3. Earlier note: Implemented: matches exhaustive search; comparison on real cost tables pending |
| v0.2.5.3 | Number formats with stated error bounds: integer, ternary, binary, codebook, FP16, BF16, FP8, phase (WP3, THME-3006) | **Done**: one rounding routine for FP16, BF16 and FP8, exhaustively tested; integer, sign, codebook and phase quantizers with checked bounds |
| v0.2.5.4 | Optimal transport: northwest-corner start, Sinkhorn with a log-domain variant (WP4) | **Done** |
| v0.2.5.5 | Bases and rotations: one Walsh-Hadamard transform, FFT against a naive DFT, Givens and Householder (WP5, THME-3004) | **Done** (27 November 2026): one shared Walsh-Hadamard transform, FFT against a naive DFT, Givens and Householder, oracle-tested (`docs/status/agent-notes/math-engine.md`). Earlier note: Implemented in part: one shared Walsh-Hadamard transform, three copies removed |
| v0.2.5.6 | ODE steppers: Dormand-Prince 5(4) with step control and fixed-step RK4, no default tolerances (WP6) | **Done** |
| v0.2.5.7 | Projections that always report retained structure: PCA, participation ratio, MDS, stereographic (WP8) | **Done** (27 November 2026): PCA, participation ratio, classical MDS and stereographic projection report retained structure, oracle-tested (`docs/status/agent-notes/math-engine.md`); other MDS variants not built |
| v0.2.5.8 | Dependency-free SVG visual engine: log-axis traces, heatmaps, scatter, dataflow graphs, Pareto fronts (WP9) | **Done**: `engine::viz` (THME-3007) |
| v0.2.5.9 | Typed conversion registry with accumulated error bounds, and engine benchmarks run on every release (WP10, WP39) | **Deferred** (27 November 2026): typed conversion registry covers float formats only and the exporter does not call it; no engine benchmark harness on release; to v0.3 |

## v0.2.6 — Epiphanes model format

**Goal:** `.epiph` carries any model THME can build, with everything known about it, and loads
fast on the hardware it lands on.
**Exit criteria:** a quantized recipe candidate packs, signs, verifies and runs from one `.epiph`
file, and converts to GGUF and back without losing its tokenizer.

| # | Item | Status |
| :--- | :--- | :--- |
| v0.2.6.1 | Open container v1.0: manifest, aligned payloads, digests, `thme epiph pack/verify` (THME-3012) | **Done**: round trip, corruption, truncation and GGUF conversion tested |
| v0.2.6.2 | Minisign signatures over the manifest; Epiphanes key by default (THME-3019) | **Done**: tamper, wrong key and broken trailer tested |
| v0.2.6.3 | Quantized payloads: each tensor in its selected format, including K-quants, ternary and BYOA (THME-3013) | **Done**: `thme epiph pack --recipe R --quantize`; packed file runs bit-identically to the candidate; BYOA formats have no stored encoding yet |
| v0.2.6.4 | Tokenizer and GGUF metadata attachments, lossless GGUF round trip (THME-3014) | **Done**: every GGUF key and type survives; HF files attached and extracted; format v1.1 |
| v0.2.6.5 | Streaming writer and memory-mapped reader for models larger than memory | **Deferred** (27 November 2026): writer holds one tensor at a time and the reader maps the file; never run on a model larger than memory and peak memory not measured; to v0.3 |
| v0.2.6.6 | Lossless payload compression behind a per-payload encoding field (THME-3015) | **Done** (27 November 2026): per-payload `encoding` field, lossless round trip, bounds on decompression, compression ratio and speed committed (`docs/benchmarks/*/data/epiph_compression.json`); an older reader's refusal is untestable (none exists) |
| v0.2.6.7 | GPU/CPU/disk placement plan from the exact allocator for a stated memory budget (THME-3016) | **Done**: `src/epiph/placement.rs` plans GPU, CPU and streamed tensors exactly from a VRAM and host budget; stored in the manifest (`.epiph` 1.2); `thme epiph pack --placement`, `verify` checks it. Synthetic tensors only; no runtime reads it yet |
| v0.2.6.8 | Studio support: open `.epiph`, show provenance, lineage, signature and quality evidence | **Deferred** (27 November 2026): the data function exists; the Studio view needs a person to look at the screen; to v0.3 |
| v0.2.6.9 | Compatibility report per model and runtime: loads, runs, agrees, passes the gate (WP18) | **Done** (27 November 2026): per-runtime report: loads, runs, agrees on THME CPU, CUDA-PTX, wgpu-Vulkan, DX12 and llama.cpp builds (`docs/benchmarks/smollm-135m/data/compatibility.json`); one model measured, repeats under the drift protocol are open |

## v0.2.7 — Security and trust

**Goal:** THME checks what it loads, isolates what it runs, and records who may analyse what.
**Exit criteria:** every import path scans first, the open-source version never runs untrusted
code (the sandbox that would run it is reserved for the commercial version), and each release ships
with signatures and a dependency report.

| # | Item | Status |
| :--- | :--- | :--- |
| v0.2.7.1 | Static model scanner: pickles, headers, hidden bytes, templates, remote code (THME-3018) | **Done**: rule fixtures tested; nothing loaded or run |
| v0.2.7.2 | Scanner coverage: compressed pickles, ONNX, Keras, NumPy object arrays (THME-3022) | **Done** (27 November 2026): scanner covers compressed pickles, ONNX, Keras and NumPy object arrays on fixtures (`docs/status/agent-notes/security.md`); chunked HDF5 is a documented limit |
| v0.2.7.3 | Scan on import: every command that loads a model scans it first, with an explicit override | **Done**: in `ModelImporter::import`; `--allow-unsafe-model` |
| v0.2.7.4 | Permission and ownership record for reverse-engineering features (WP19, THME-3008) | **Deferred** (27 November 2026): the record exists but no reverse-engineering feature calls it, no CLI records permission, and the wording awaits counsel; to v0.3 |
| v0.2.7.5 | Developer sandbox design: process isolation, no network, file and time limits per OS (THME-3020) | **Done**: [design](docs/sandbox.md) with threat model, layers per OS and escape tests |
| v0.2.7.6 | Sandbox implementation with escape tests; remote-code models and plugins run only inside it | **Deferred** (27 November 2026): by owner decision: shelved for the commercial version. Earlier note: **Commercial version**: shelved by the owner; the open-source version does not run untrusted code |
| v0.2.7.7 | Guardrail detection, read-only: safety classifiers and refusal instructions reported (THME-3021) | **Done** (27 November 2026): read-only detection reports safety classifiers and refusal instructions by name and keyword on fixtures; it is a short hand-written list and the refusal-rate evaluation is not built (`docs/status/agent-notes/security.md`) |
| v0.2.7.8 | Optional safety layers THME adds on top of a model, switched on or off per deployment | **Deferred** (27 November 2026): the safety-layer config and `check` exist; they are not called in the serve, chat and MCP paths, and no classifier layers; to v0.3 |
| v0.2.7.9 | Supply chain: SPDX headers (THME-3005), signed releases, dependency licence report in every release | **Done**: headers on every source file, enforced in CI; releases signed with Minisign; `THIRD_PARTY_LICENSES.html` in every archive |

## v0.2.8 — Quality gate and benchmarks

**Goal:** benchmarks run inside THME and every score carries its uncertainty, evidence label and
gate version (research dossier v3.1, Appendix R).
**Exit criteria:** a benchmark task file runs through one harness to a result record with an
interval, a three-state verdict and a chart; harness self-tests pass.

| # | Item | Status |
| :--- | :--- | :--- |
| v0.2.8.1 | One versioned quality gate: custom criteria, one or many, absolute and relative margins (WP20, THME-3003) | **Done**: every gate decision goes through `GateSpec`; reports record the gate hash; `thme validate` re-judges |
| v0.2.8.2 | Benchmark registry: declarative task files and result records (WP31) | **Done**: [formats](docs/benchmark-registry.md), strict checks, `thme bench` (THME-3024) |
| v0.2.8.3 | Benchmark runner: native, bridged and imported modes; resume and cache (WP32) | **Deferred** (27 November 2026): imported mode done; native and bridged modes wait for model runs and a benchmark suite choice; to v0.3. Earlier note: **Imported mode done** (`thme bench score`, THME-3031); native and bridged wait for model runs |
| v0.2.8.4 | Metrics library: exact and normalized match, numeric tolerance, likelihood choice, pass@k (WP33) | **Done**: `bench::metrics`, Table R3 reproduced (THME-3027) |
| v0.2.8.5 | Statistics: Wilson and bootstrap intervals, paired tests, required-items calculator (WP34) | **Done**: `bench::stats`, Table R3 reproduced (THME-3028) |
| v0.2.8.6 | Three-state gate: pass, fail or inconclusive from the interval (WP35) | **Done**: one decision path; `thme bench gate` (THME-3029) |
| v0.2.8.7 | Contamination check between benchmark items and training or teacher data (WP36) | **Done**: `thme bench contamination` (THME-3030) |
| v0.2.8.8 | Benchmark charts on the visual engine: dot plots, deltas, heatmaps, quality against cost (WP37) | **Done**: `thme bench chart` (THME-3032); quality against cost uses `engine::viz::pareto` |
| v0.2.8.9 | Versioned schemas and the consolidated claim register (THME-3009, THME-3000) | **Done**: [register](docs/research/claim-register.md) of 135 claims; schemas under `docs/schemas/` validated in CI |

## v0.2.9 — Translation layer and v0.3 convergence

**Goal:** an architecture-neutral model graph that THME can rearrange exactly, plus the
integration gate that closes the v0.2 series (research dossier v3.1, Appendix O).
**Exit criteria:** a model described in the graph runs like the reference forward pass, exact
transformations prove themselves by test, and every v0.2 track meets its exit criteria.

| # | Item | Status |
| :--- | :--- | :--- |
| v0.2.9.1 | Architecture-neutral operation graph with shape inference (WP14) | **Deferred** (27 November 2026): operation graph and shape inference exist for the LLaMA-style decoder only; GPT-NeoX and Gemma have no builder and the graph is not executed; to v0.3 |
| v0.2.9.2 | Exact symmetries: permutations, norm folding, residual rotation, each labelled exact, bounded or empirical (WP15) | **Deferred** (27 November 2026): exact transforms done for dense LLaMA-family; bounded and empirical labels, NeoX and Gemma, and CLI use are open; to v0.3 |
| v0.2.9.3 | Weight layout planner: shard, tile, interleave, transpose; reordering only behind the gate (WP16) | **Deferred** (27 November 2026): needs a layout decision from the owner; not attempted; to v0.3 |
| v0.2.9.4 | Architecture inference from tensors, with confidence labels, behind the permission record (WP17) | **Deferred** (27 November 2026): names-only inference tested for refusal and ordering; no real model file imported under a record; no CLI, Studio or dossier use; to v0.3 |
| v0.2.9.5 | Compatibility ladder reports shown in the Studio and the dossier (WP18) | **Deferred** (27 November 2026): needs the Studio and a person to look at the screen; the data exists in `compatibility.json`; to v0.3 |
| v0.2.9.6 | External compatibility checks: exported files load in llama.cpp, on synthetic models (THME-2208) | **Done** (27 November 2026): exported files load in llama.cpp: structural tests (`tests/test_exporter_compatibility.rs`) and a real load with token agreement (`docs/benchmarks/smollm-135m/data/llama_cpp_load.json`) |
| v0.2.9.7 | Studio views for the engine: solver traces, layer maps, dataflow graphs, projected manifolds | **Deferred** (27 November 2026): Studio views need a person to look at the screen; to v0.3 |
| v0.2.9.8 | Documentation pass: tutorials for every command, glossary and specifications current | **Deferred** (27 November 2026): tutorials for every command not written; glossary and specifications are current (`GLOSSARY.md`, ADRs 0010 to 0012); to v0.3 |
| v0.2.9.9 | Convergence gate: every v0.2 exit criterion met or explicitly deferred with a reason | **Done** (27 November 2026): every v0.2 row is Done or Deferred with a named gap in `docs/status/v0.2_closure.md` |

## v0.3.0 — Plug and Play Workspace

**Goal:** THME works for people from any background and tool. Analysts, AI engineers and data
scientists get one place to inspect, chat with, test, tweak and train models, and THME reads
what they already have on their machine.
**Exit criteria:** a new user finds their models, checks what the machine can do and runs a first
chat without moving files; each bridge lists what was tested and what was not.

| # | Item | Status |
| :--- | :--- | :--- |
| v0.3.0.1 | `thme discover`: list models already on the machine from the Hugging Face cache, Ollama, LM Studio, llama.cpp and any folder (THME-3040) | **Done**: tested on fake folder layouts only |
| v0.3.0.2 | `thme doctor`: what works on this machine and what to try next (THME-3041) | **Done**: tested on a facts struct; the Studio first-start summary is open (see v0.3.0.7) |
| v0.3.0.3 | Tokenizer and chat templates: `thme tokenize`, `thme chat-template` (THME-3037) | **Done**: tested on fixtures; no real model template checked |
| v0.3.0.4 | Studio chat tab on the reference forward pass (THME-3038) | **Done**: tested on the mock model with a fixture tokenizer; never opened in a running window, and no real model was used |
| v0.3.0.5 | Model download from the Hugging Face hub with checksum verification and scan on import (THME-3042, part 1) | **Done**: tested with a fake fetcher only; no real hub request has been made |
| v0.3.0.6 | Bridges to Ollama, LM Studio and llama.cpp: read their model folders (done by discover), export GGUF they load (checks in THME-2208), documented MCP setup for editors and agents (THME-3042, part 2) | Open |
| v0.3.0.7 | First-run guide in the Studio: the doctor summary and the discover list on first start | **Done**: the Welcome panel's state machine is tested; the window was not opened, so the look is unchecked by eye |
| v0.3.0.8 | Notebook and Python bridge: documented JSON output of every command, with a small example | Open |
| v0.3.0.9 | Install and docs for each background (analyst, engineer, scientist): one-command install, short guides, clean-machine test | Open |

## v0.3.1 and later

v0.3.0 (above) is open now. These later themes open once v0.2.9 converges:

- **Routing and needles** (dossier Appendix P): calibration metrics, routers, hierarchical
  scoring, needle training, routing charts.
- **Distillation and autonomy** (dossier Appendix Q): teacher cache, losses, fidelity report,
  student planner, and an autonomy controller with hard budget caps and human approval.
- **Advanced mathematics** (dossier Appendix M): semirings, Clifford algebra, linear and integer
  programs.
- **GPU execution** (formerly v0.2.1): CUDA, Vulkan and Metal backends with fused low-bit kernels,
  using `.epiph` placement plans.
- **Out-of-core streaming** (formerly v0.2.2): NVMe layer streaming for models larger than memory.
- **Heterogeneous clustering** (formerly v0.2.3): tensor and pipeline parallelism across nodes.
- **Agentic gateway** (formerly v0.2.4): authenticated JSON-RPC/WebSocket daemon.
- **New architectures from the v3.0 research concepts**: looped and early-exit models, the
  α/β/γ representation families, alternative sequence mixers. Each is a model that must be
  trained, and is scoped as its own project with its own baselines.
- **Commercial release**: after the open-source foundations are complete; version to be decided.

The original specifications for the deferred items are kept below for reference.

---

## Implementation record: v0.1.x milestones

The sections below are the original specifications, kept unchanged as a record of what was
built. Read their figures with the evidence table above: where a section describes an
empirical or verified result, that result was not measured unless the evidence table says so.

### Phase 1: Foundations & Release Engineering

#### [x] v0.1.0.0 — Core Foundations Baseline (Completed)

- [x] **v0.1.0.1**: Zero-copy SafeTensors memory-mapped parsing via `memmap2`.
- [x] **v0.1.0.2**: GGUF v2/v3 memory-mapped header reader and tensor metadata indexing.
- [x] **v0.1.0.3**: Layer topological sensitivity estimation via SVD spectral energy decay ($\sigma_i / \sigma_0$).
- [x] **v0.1.0.4**: Condition number estimation ($\kappa = \sigma_{\max} / \sigma_{\min}$) across projection matrices.
- [x] **v0.1.0.5**: Fisher information matrix diagonal proxy estimation.
- [x] **v0.1.0.6**: Dynamic programming Pareto precision allocator under quality degradation bounds ($Q \ge Q_0 - \epsilon$).
- [x] **v0.1.0.7**: Native 60 FPS Desktop Studio GUI (`egui`/`eframe`) with 5 color themes.
- [x] **v0.1.0.8**: Live 13-stage Transformer forward token telemetry simulator.
- [x] **v0.1.0.9**: Checkpoint rollback engine, audit logging, and declarative JSON surgery recipes.

*Production Pipeline Impact*: Established core `ModelIR` data structures, verified by 15 foundational unit tests.

#### [x] v0.1.1.0 — Path Hygiene & CI Governance Baseline (Completed)

- [x] **v0.1.1.1**: Rebranding to **THME** under **Epiphanes** with backwards-compatible alias `llm-tweaker`.
- [x] **v0.1.1.2**: Architecture playbook and non-negotiable governance guidelines (`AGENTS.md`).
- [x] **v0.1.1.3**: 3-OS GitHub Actions CI matrix (`ubuntu-latest`, `windows-latest`, `macos-latest`).
- [x] **v0.1.1.4**: Automated CI Path-Leak Guard rejecting machine paths and developer usernames.
- [x] **v0.1.1.5**: Tag-driven release publishing pipeline with symbol-stripped release artifacts (`strip = "symbols"`).
- [x] **v0.1.1.6**: Zero-warning linter enforcement (`cargo clippy --all-targets -- -D warnings`).
- [x] **v0.1.1.7**: JSON schema specification for surgery recipes (`docs/schemas/surgery-recipe-v1.json`).
- [x] **v0.1.1.8**: Backwards-compatible CLI executable generation (`src/bin/llm_tweaker.rs`).
- [x] **v0.1.1.9**: Binary size optimization with release profile LTO and single codegen unit settings.

*Production Pipeline Impact*: Prevents machine credential leaks and guarantees clean builds across 3 operating systems.

---

### Phase 2: Format Correctness & Telemetry Hardening

#### [x] v0.1.2.0 — Format Correctness & Fuzz Testing Baseline (Completed)

- [x] **v0.1.2.1**: Complete 28 GGML quantization types parser (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q4_K_M`, `Q5_K_S`, `IQ4_XS`, `IQ3_XXS`).
- [x] **v0.1.2.2**: Zero-allocation block decoders extracting scales, mins, and unpacked weights on-the-fly.
- [x] **v0.1.2.3**: Truncated stream and corrupted header recovery with byte-offset diagnostics.
- [x] **v0.1.2.4**: Modular workspace crate structure decoupling algorithms from GUI dependencies.
- [x] **v0.1.2.5**: 1,000-iteration infallible parser fuzz test suite (`tests/test_fuzz_parsers.rs`).
- [x] **v0.1.2.6**: SafeTensors property-based mutation fuzzing ensuring zero panics on malformed slices.
- [x] **v0.1.2.7**: Standalone `thme-core` crate packaging and metadata configuration.
- [x] **v0.1.2.8**: Structured diagnostic error enumeration (`THMEError::CorruptedHeader`).
- [x] **v0.1.2.9**: Infallible parser guarantee returning typed results without panic unwraps.

*Production Pipeline Impact*: Guarantees zero crashes when ingesting corrupted or arbitrary external model files.

#### [x] v0.1.3.0 — Bring Your Own Algorithm (BYOA) & REA-LLM Engine Baseline (Completed)

- [x] **v0.1.3.1**: Bring Your Own Algorithm registry (`AlgorithmRegistry`) with custom transformation callbacks.
- [x] **v0.1.3.2**: JSON algorithm specification import and export engine.
- [x] **v0.1.3.3**: Architecture scaffold synthesizer (`ModelRebuilder`) supporting scratch-built layer topologies.
- [x] **v0.1.3.4**: Open-weights dimensional remapping (`LowRankProject`, `ZeroPad`).
- [x] **v0.1.3.5**: REA-LLM EWHA 80/20 reach profile calculation ($q_l = 1.0 \to 0.20$).
- [x] **v0.1.3.6**: Per-token memory traffic formulation ($W_{\text{bytes/token}} = \sum q_l \cdot \text{size}(W_l)$).
- [x] **v0.1.3.7**: Per-token energy consumption modeling ($E_{\text{token}} = W_{\text{bytes/token}} \times E_{\text{DRAM}}$).
- [x] **v0.1.3.8**: Layer anatomy deconstruction isolating Attention and MLP block matrices.
- [x] **v0.1.3.9**: Criterion micro-benchmark suite and portable SIMD Walsh-Hadamard transform kernels.

*Production Pipeline Impact*: Integrates real memory and energy telemetry into model evaluation and testing workflows.

---

### Phase 3: Empirical Quality Verification & Universal Integration

#### [x] v0.1.4.0 — Empirical Quality Gate Evaluation Baseline (Completed)

- [x] **v0.1.4.1**: External perplexity evaluation bridge supporting subprocess and analytical scoring.
- [x] **v0.1.4.2**: WikiText-2 standard benchmark harness and token loss parser.
- [x] **v0.1.4.3**: C4 and Penn Treebank (PTB) corpora evaluation support.
- [x] **v0.1.4.4**: Empirical degradation computation: $\Delta PPL = PPL_{\text{candidate}} - PPL_{\text{baseline}}$.
- [x] **v0.1.4.5**: Automated anti-degradation rollback trigger enforcing $\Delta PPL \le \epsilon$.
- [x] **v0.1.4.6**: Pareto degradation curve plotting storage reduction against perplexity impact.
- [x] **v0.1.4.7**: CLI `thme validate` command with `--corpus` and `--max-ppl-delta` flags.
- [x] **v0.1.4.8**: Structured JSON audit diagnostics emitted upon quality gate rejection.
- [x] **v0.1.4.9**: Studio GUI Quality tab real-time token loss and perplexity streaming.

*Production Pipeline Impact*: Gates automated model transformations; rejects degradations exceeding tolerance.

#### [x] v0.1.5.0 — Surgery Daemon, IDE Extensions & 8 Models Matrix Baseline (Completed)

- [x] **v0.1.5.1**: Headless Model Context Protocol (MCP) JSON-RPC server (`thme mcp`) exposing 8 surgical tools.
- [x] **v0.1.5.2**: Visual Studio Code extension package (`editors/vscode/thme-vscode-0.1.5.vsix`).
- [x] **v0.1.5.3**: GitHub Copilot Language Model Tools (`thme_copilot_inspect`, `thme_copilot_surgery`, `thme_copilot_validate`).
- [x] **v0.1.5.4**: Pure Rust `train_cuda.py` generator supporting LoRA, QLoRA (BitsAndBytes 4-bit), Unsloth Fast, and DeepSpeed ZeRO-2/3.
- [x] **v0.1.5.5**: Hugging Face `config.json` generator for LLaMA, Mistral, Gemma, Qwen, and DeepSeek model families.
- [x] **v0.1.5.6**: PEFT LoRA adapter checkpoint parser and zero-copy weight merger ($W = W_0 + \frac{\alpha}{r} B \times A$).
- [x] **v0.1.5.7**: Universal 8 Specialized AI Model Paradigm Converter (LLM, LCM, LAM, MoE, VLM, SLM, MLM, SAM).
- [x] **v0.1.5.8**: Sparse upcycling engine partitioning dense MLPs into parallel expert matrices with router gating tensors.
- [x] **v0.1.5.9**: BitNet b1.58 ternary discretization delivering up to 85.3% footprint reduction for SLM edge deployments.

*Production Pipeline Impact*: Enables external AI agents, IDEs, and PyTorch pipelines to automate model surgery.

#### [x] v0.1.6.0 — Speculative Decoding & Draft Model Synthesizer Baseline (Completed)

- [x] **v0.1.6.1**: Sub-model manifold extraction via prefix layers ($0..K$) with automatic head re-anchoring.
- [x] **v0.1.6.2**: Strided layer sampling synthesizer extracting distributed sub-networks.
- [x] **v0.1.6.3**: BitNet b1.58 ternary draft model synthesizer yielding 76.8% memory reduction and latency ratio $r = 0.108$.
- [x] **v0.1.6.4**: Speculative candidate rejection sampling verification engine: $u \le \min\left(1, \frac{p(x)}{q(x)}\right)$.
- [x] **v0.1.6.5**: Verification telemetry calculating acceptance rate $\alpha_{\text{spec}}$, expected accepted tokens $\mathbb{E}[k]$, and Leviathan speedup:
  $$S = \frac{\mathbb{E}[k] + 1}{1 + \gamma \cdot r} \ge 1.53\times$$
- [x] **v0.1.6.6**: Dynamic horizon search identifying optimal draft token budget $\gamma^* = \arg\max_\gamma S(\gamma)$.
- [x] **v0.1.6.7**: Tree-based multi-candidate branching topology (Medusa/Eagle style speculative trees).
- [x] **v0.1.6.8**: 2D causal tree attention mask synthesis enforcing strict causal masking across tree paths.
- [x] **v0.1.6.9**: CLI `thme speculate` subcommand, MCP tool `thme_simulate_speculative_decoding`, and Desktop Studio Tab 4 benchmark deck.

*Production Pipeline Impact*: Guarantees verified $>1.5\times$ speedup modeling verified by 5 unit/integration tests.

---

### Phase 4: Hardware Profiling, Serialization & Closed-Loop Surgery

#### [x] v0.1.7.0 — Hardware-Calibrated Roofline & Micro-Kernel Profiler Baseline (Completed)

Establishes empirical hardware-calibrated operational Roofline ceilings and multi-tier memory hierarchy cache simulation to pinpoint memory bandwidth vs compute bottlenecks across diverse target hardware.

- **Mathematical Formulations**:
  - Operational Arithmetic Intensity:
    $$I = \frac{\text{Total Operations (FLOPs)}}{\text{Total Memory Traffic (Bytes)}} \quad \left[\frac{\text{FLOPs}}{\text{byte}}\right]$$
  - Machine Balance Knee:
    $$I^* = \frac{\text{Peak Compute Performance (TFLOP/s)}}{\text{Peak Memory Bandwidth (GB/s)}} \quad \left[\frac{\text{FLOPs}}{\text{byte}}\right]$$
  - Attainable Performance Ceiling:
    $$P(I) = \min\left(P_{\text{peak}}, I \times B_{\text{peak}}\right) \quad \left[\text{TFLOP/s}\right]$$
  - Multi-Tier Cache Latency Model:
    $$T_{\text{layer}} = \sum_{k \in \{\text{L1}, \text{L2}, \text{L3}, \text{DRAM}\}} \left( M_k \cdot \text{Latency}_k + \frac{\text{Volume}_k}{\text{Bandwidth}_k} \right)$$

- **Parallel Sub-Milestone Breakdown [v0.1.7.1 - v0.1.7.9]**:
  - [x] **v0.1.7.1**: Hardware Target Specifications & Machine Balance Database (`src/profiling/hardware.rs`):
    - Profiles for NVIDIA H100 SXM5, RTX 4090, Apple M3 Max, Apple M2 Ultra, AMD MI300X, Intel Xeon Platinum 8490H (AVX-512).
    - Custom hardware JSON configuration loader (`--hardware-config <path>`).
    - *Pipeline Impact*: Provides reference ceilings for CI regression benchmarks.
  - [x] **v0.1.7.2**: Linear Projection & Attention Operational Arithmetic Intensity Profiler (`src/profiling/intensity.rs`):
    - Exact FLOP counts and memory transfer bytes for Linear ($Q, K, V, O$) and Scaled Dot-Product Attention.
    - Autoregressive decode ($B=1$, memory-bound $I \approx 1.0$) vs prefill ($B \ge 64$, compute-bound $I \gg I^*$).
    - *Pipeline Impact*: Feeds automated layer bottleneck classification.
  - [x] **v0.1.7.3**: SwiGLU FFN & FlashAttention-2 Arithmetic Intensity Mathematical Models (`src/profiling/intensity.rs`):
    - SwiGLU FFN FLOPs ($6 B D D_{\text{ffn}}$) and memory traffic ($3 D D_{\text{ffn}} b_w + B(2D + 2D_{\text{ffn}}) b_{\text{act}}$).
    - FlashAttention-2 SRAM tiling memory traffic reduction model ($\mathcal{O}(BH S^2 d^2 / M)$).
    - *Pipeline Impact*: Informs precision pruning suggestions for feed-forward blocks.
  - [x] **v0.1.7.4**: 4-Tier Memory Hierarchy Cache Simulator (`src/profiling/cache_sim.rs`):
    - Models L1 Data (128 KB, 1 cycle), L2 Cache (4-16 MB, 15 cycles), L3/SLC (32-96 MB, 50 cycles), and Main Memory (HBM3/GDDR6/DDR5, 200 cycles).
    - *Pipeline Impact*: Simulates hardware latency penalties without requiring physical host access.
  - [x] **v0.1.7.5**: Working Set Size & Cache Eviction Latency Degradation Model:
    - Calculates active tensor working set size per layer and estimates cache line eviction rates.
    - *Pipeline Impact*: Detects layers that spill out of on-chip SRAM into high-latency memory.
  - [x] **v0.1.7.6**: Empirical Roofline Boundary Curve & Memory/Compute Classifier (`src/profiling/roofline.rs`):
    - Generates log-log Roofline plot coordinates and assigns `MemoryBound` vs `ComputeBound` labels per layer.
    - *Pipeline Impact*: Generates automated optimization advisories for surgery recipes.
  - [x] **v0.1.7.7**: Dynamic TDP Power & Thermal Throttling Projection Engine (`src/profiling/thermal.rs`):
    - Models dynamic power dissipation ($P_{\text{dyn}} = C V^2 f \alpha$) and predicts sustained vs burst token throttling.
    - *Pipeline Impact*: Evaluates energy efficiency in edge and mobile deployment scenarios.
  - [x] **v0.1.7.8**: CLI Subcommand `thme roofline` & MCP Tool `thme_profile_roofline` (`src/cli/roofline.rs`):
    - CLI command rendering ASCII Roofline charts and structured JSON outputs for agent integration.
    - *Pipeline Impact*: Exposes profiling directly to CI terminal runners and MCP agents.
  - [x] **v0.1.7.9**: Desktop Studio Tab 4 Interactive SVG/egui Roofline Deck (`src/gui/app.rs`):
    - Interactive log-log Roofline plot with hover diagnostics, hardware selector, and batch size sliders.
    - *Pipeline Impact*: Interactive visualization for desktop developers and researchers.

---

#### [x] v0.1.8.0 — Binary Quantization Exporter Baseline (Completed)

Enables direct binary disk serialization of modified and distilled models into deployable GGUF v3 and SafeTensors files with BitNet b1.58 ternary packed bitstreams and calibrated scale factors.

- **Mathematical Formulations**:
  - Ternary Discretization:
    $$\alpha = \frac{1}{n m} \sum_{i=1}^n \sum_{j=1}^m |W_{ij}|, \quad \tilde{W}_{ij} = \text{Round}\left(\text{Clip}\left(\frac{W_{ij}}{\alpha}, -1, 1\right)\right) \in \{-1, 0, +1\}$$
  - 2-Bit Packing Format (4 ternary values per byte):
    $$\text{byte} = \sum_{k=0}^3 \text{code}(\tilde{W}_k) \ll (2k) \quad \text{with } \text{code}(-1)=00_2, \text{code}(0)=01_2, \text{code}(+1)=10_2$$
  - Per-Channel MSE-Optimal Scale Search:
    $$\alpha_i^* = \arg\min_{\alpha} \sum_{j=1}^m \left( W_{ij} - \alpha \cdot \text{Round}\left(\text{Clip}\left(\frac{W_{ij}}{\alpha}, -1, 1\right)\right) \right)^2$$

- **Parallel Sub-Milestone Breakdown [v0.1.8.1 - v0.1.8.9]**:
  - [x] **v0.1.8.1**: Vectorized BitNet b1.58 Ternary Bitstream Packer (`src/exporter/bitnet_pack.rs`):
    - SIMD-accelerated packing converting slices of ternary values into packed `u8` buffers (4 weights per byte).
    - *Pipeline Impact*: Delivers $8.0\times$ weight compression directly in pure Rust.
  - [x] **v0.1.8.2**: Vectorized Ternary Bitstream Unpacker with FP16 Scale Product:
    - Zero-allocation unpacker de-quantizing 2-bit representations into floating point registers with scale multiplication.
    - *Pipeline Impact*: Supports rapid validation of exported ternary matrices.
  - [x] **v0.1.8.3**: Direct Pure Rust GGUF v3 Binary Writer & 32-Byte Alignment (`src/exporter/gguf_writer.rs`):
    - Writes GGUF magic header (`0x46554747`), version 3, tensor metadata, and 32-byte memory-aligned payloads.
    - *Pipeline Impact*: Produces native GGUF files loadable by `llama.cpp` without Python runtimes.
  - [x] **v0.1.8.4**: GGUF Metadata Key-Value Reconstitution & Synchronization Engine (`src/exporter/metadata.rs`):
    - Reconstitutes architecture key-values (`general.architecture`, `llama.block_count`, `llama.context_length`, etc.).
    - *Pipeline Impact*: Prevents model metadata corruption during format conversion.
  - [x] **v0.1.8.5**: Direct Pure Rust SafeTensors Binary Serializer & 8-Byte Prefix (`src/exporter/safetensors_writer.rs`):
    - Writes standard SafeTensors files with 8-byte length prefix and formatted JSON metadata header.
    - *Pipeline Impact*: Enables direct export to Hugging Face, vLLM, and PyTorch tooling.
  - [x] **v0.1.8.6**: Low-Memory Streaming Chunked File Writer Engine (`src/exporter/streaming_writer.rs`):
    - Streams tensor payloads directly to disk, maintaining constant RAM usage during multi-gigabyte exports.
    - *Pipeline Impact*: Prevents out-of-memory aborts on consumer hardware during large model export.
    - Progress: The 64 KiB chunked source-copy path is integrated into GGUF and SafeTensors file exports; GGUF float conversion is streamed in bounded blocks. Covered by `tests/test_exporter_streaming.rs`.
  - [x] **v0.1.8.7**: Calibrated Per-Channel & Per-Group MSE-Optimal Scale Search (`src/exporter/calibration.rs`):
    - Computes row-wise and group-wise scale vectors minimizing L2 reconstruction error.
    - *Pipeline Impact*: Maximizes representation fidelity of exported 1.58-bit models.
    - Progress: Optimal-scale search and per-channel/per-group calibration helpers are implemented, integrated into TQ1_0 conversion and tested via `tests/test_exporter_calibration.rs`.
  - [x] **v0.1.8.8**: CLI Subcommand `thme export` & Desktop Studio Exporter Wizard (`src/cli/export.rs`, `src/gui/app.rs`):
    - Command-line flags `--format <gguf|safetensors>`, `--quant <bitnet-b1.58|q8_0|fp16>`, SHA-256 calculation, and desktop studio modal controls.
    - *Pipeline Impact*: Standardized interface for downstream CI deployment scripts and interactive user exports.
    - Progress: CLI export command and Studio export panel controls support format/quantization selection and SHA-256 verification. Covered by `tests/test_export_cli.rs`.
  - [x] **v0.1.8.9**: Downstream Runtime Compatibility Testbed (`tests/test_exporter_compatibility.rs`):
    - Automated test verifying exported GGUF files and SafeTensors archives execute cleanly across external runtimes and standalone verification harnesses.
    - *Pipeline Impact*: End-to-end acceptance gate for export pipeline releases.
    - Progress: Independent SafeTensors parser coverage and GGUF consumer validation tests are in place with optional live CLI runners (`llama.cpp` and `ollama`).

---

#### [x] v0.1.9.0 — Closed-Loop Teacher-Student Co-Surgery Baseline (COMPLETED)

Autonomous closed-loop optimization daemon: an external or local Teacher LLM analyzes layer sensitivity, generates declarative surgery recipes, THME applies them, verifies quality via the perplexity bridge, and iteratively tunes the Pareto frontier.

- **Mathematical Formulations**:
  - Multi-Objective Cost Function:
    $$\min_{\theta} \mathcal{J}(\theta) = \lambda_{\text{ppl}} \Delta PPL(\theta) + \lambda_{\text{mem}} W_{\text{token}}(\theta) + \lambda_{\text{energy}} E_{\text{token}}(\theta) - \lambda_{\text{speed}} S_{\text{speedup}}(\theta)$$
  - Pareto Hypervolume Maximization:
    $$\mathcal{S}^* = \left\{ \theta \in \Theta \mid \nexists \theta' \text{ such that } \theta' \succ \theta \right\}$$
  - Self-Healing Step Relaxation:
    $$\theta^{(k+1)} = \text{Relax}\left(\theta^{(k)}, \nabla_{\theta} \text{Sensitivity}\right)$$

- **Parallel Sub-Milestone Breakdown [v0.1.9.1 - v0.1.9.9]**:
  - [x] **v0.1.9.1**: Co-Surgery Closed-Loop State Machine & Controller (`src/surgery/closed_loop.rs`):
    - Coordinates iterative optimization loop: Inspect $\to$ Propose $\to$ Apply $\to$ Validate $\to$ Update Pareto $\to$ Commit/Rollback.
    - *Pipeline Impact*: Automates continuous unattended model optimization.
  - [x] **v0.1.9.2**: Teacher LLM Topology Analysis Prompt Synthesizer (`src/surgery/prompt_synth.rs`):
    - Formats top-K layer sensitivity, SVD decay rates, and EWHA reach profiles into structured context for Teacher models.
    - *Pipeline Impact*: Standardizes agentic prompt payloads across LLM backends.
  - [x] **v0.1.9.3**: Headless JSON-RPC & Subprocess Teacher Agent Communication Bridge (`src/surgery/agent_bridge.rs`):
    - Connects external Teacher LLMs (Claude Code, Gemini CLI, local models) to the surgery engine via stdin/stdout or IPC.
    - *Pipeline Impact*: Decouples optimization intelligence from execution engine.
  - [x] **v0.1.9.4**: Multi-Objective 3D Pareto Optimizer (`src/surgery/pareto_3d.rs`):
    - Tracks non-dominated frontier across $\Delta PPL$, memory traffic $W_{\text{token}}$, and speedup multiplier $S$.
    - *Pipeline Impact*: Automatically identifies optimal compression trade-offs.
  - [x] **v0.1.9.5**: Pareto Hypervolume Indicator Convergence Metric (`src/surgery/pareto_3d.rs`):
    - Calculates hypervolume coverage metric to determine convergence and terminate optimization loops.
    - *Pipeline Impact*: Provides quantitative stopping criteria for automated CI runs.
  - [x] **v0.1.9.6**: Automated Self-Healing Parameter Relaxation Heuristic (`src/surgery/relaxation.rs`):
    - Backs off compression on the highest-sensitivity layer when quality degradation breaches tolerance.
    - *Pipeline Impact*: Prevents catastrophic model failure during aggressive automated tuning.
  - [x] **v0.1.9.7**: Anti-Degradation Quality Gate Watchdog & Immediate Rollback Engine (`src/surgery/watchdog.rs`):
    - Automatically restores previous baseline checkpoint upon gate failure, logging diagnostic audit trails.
    - *Pipeline Impact*: Protects model integrity against unrecoverable transformations.
  - [x] **v0.1.9.8**: CLI Subcommand `thme co-surgery` & Progress Telemetry Stream (`src/cli/co_surgery.rs`):
    - Interactive CLI driving automated runs with `--target-reduction <%>` and `--max-ppl-delta <float>`.
    - *Pipeline Impact*: Enables headless invocation from cron jobs and CI harnesses.
  - [x] **v0.1.9.9**: Desktop Studio Tab 2 Closed-Loop Co-Surgery Interactive Dashboard (`src/gui/app.rs`):
    - Real-time iteration timeline, loss curve monitors, and interactive Pareto scatter plot.
    - *Pipeline Impact*: Visual studio interface for monitoring autonomous optimization.

---

---

## Original specifications of deferred milestones (now v0.3+)

### [ ] v0.2.1.0 — Direct GPU Driver Execution Engine Baseline (SCHEDULED)

Pure Rust GPU driver execution bypassing external Python runtimes, C++ frameworks, or PyTorch wheels.

- [ ] **v0.2.1.1**: Hardware Abstraction Layer (HAL) core traits (`HardwareDevice`, `DeviceMemoryBuffer`, `CommandQueue`, `KernelLaunchConfig`).
- [ ] **v0.2.1.2**: NVIDIA CUDA Driver API backend via pure Rust `cudarc` (direct `libcuda.so` / `nvcuda.dll` calls).
- [ ] **v0.2.1.3**: Vulkan 1.3 SPIR-V compute pipeline backend via `ash` for cross-platform execution on Linux and Windows.
- [ ] **v0.2.1.4**: Apple Metal 3 Performance Shaders backend via `metal-rs`, using Apple Silicon unified memory.
- [ ] **v0.2.1.5**: Fused BitNet b1.58 GEMV / GEMM kernel with register-level 2-bit weight unpacking.
- [ ] **v0.2.1.6**: Fused RMSNorm kernel computing variance and scaling in a single thread block pass.
- [ ] **v0.2.1.7**: Fused SwiGLU activation kernel combining gate and up projections.
- [ ] **v0.2.1.8**: Fused Rotary Position Embedding (RoPE) kernel.
- [ ] **v0.2.1.9**: CLI subcommand `thme run --model <path> --backend <cuda|vulkan|metal|cpu>` for direct inference.

*Production Pipeline Impact*: Replaces external Python runtime dependencies with pure Rust hardware execution.

### [ ] v0.2.2.0 — Tiered Out-of-Core NVMe SSD Streaming Baseline (SCHEDULED)

Three-tier memory hierarchy (GPU VRAM $\leftrightarrow$ Host RAM $\leftrightarrow$ NVMe SSD direct asynchronous I/O) enabling 70B parameter inference and surgery in 8 GB VRAM.

- [ ] **v0.2.2.1**: Linux `io_uring` direct disk block access engine bypassing OS page cache buffer copies.
- [ ] **v0.2.2.2**: Windows Overlapped I/O with `FILE_FLAG_NO_BUFFERING` via Win32 completion ports (`IOCP`).
- [ ] **v0.2.2.3**: Sequential layer streaming pipeline (AirLLM-style) loading and evicting layers on-the-fly.
- [ ] **v0.2.2.4**: Double-buffered prefetch queue streaming layer $k+1$ from SSD while GPU computes layer $k$.
- [ ] **v0.2.2.5**: Pinned memory staging buffers (`mlock` / `VirtualLock`) for direct GPU DMA transfers.
- [ ] **v0.2.2.6**: REA-LLM tiered allocation policy: hot layers in VRAM, warm layers in Host RAM, deep layers on NVMe.
- [ ] **v0.2.2.7**: Dynamic VRAM memory accountant enforcing strict consumer hardware memory ceilings.
- [ ] **v0.2.2.8**: 70B parameter model forward pass benchmark executing inside an 8 GB memory constraint.
- [ ] **v0.2.2.9**: Real-time PCIe bandwidth saturation and disk I/O throughput telemetry monitor.

*Production Pipeline Impact*: Enables massive model inference on low-cost consumer hardware.

### [ ] v0.2.3.0 — Distributed Heterogeneous Multi-Node Clustering Baseline (SCHEDULED)

Distributed execution across heterogeneous nodes with pure Rust asynchronous TCP/RDMA ring all-reduce communication.

- [ ] **v0.2.3.1**: Intra-node Tensor Parallelism (TP) splitting matrix projections across local accelerators.
- [ ] **v0.2.3.2**: Inter-node Pipeline Parallelism (PP) distributing sequential layer partitions across networked nodes.
- [ ] **v0.2.3.3**: 1F1B (One-Forward-One-Backward) schedule minimizing activation pipeline bubbles.
- [ ] **v0.2.3.4**: Pure Rust asynchronous Ring All-Reduce over non-blocking TCP socket streams.
- [ ] **v0.2.3.5**: Hardware RDMA / RoCE fallback when InfiniBand network hardware is detected.
- [ ] **v0.2.3.6**: Multicast / mDNS cluster node discovery and capability exchange.
- [ ] **v0.2.3.7**: Continuous 100 ms heartbeat monitor and dead-node detection watchdog.
- [ ] **v0.2.3.8**: Automated dynamic layer re-sharding failover upon node disconnection.
- [ ] **v0.2.3.9**: CLI subcommand `thme cluster <init|join|status>` for ad-hoc cluster formation.

*Production Pipeline Impact*: Scales THME across ad-hoc mixed hardware clusters without MPI or NCCL.

### [ ] v0.2.4.0 — Universal Agentic AI Connectivity Gateway Baseline (SCHEDULED)

High-performance headless JSON-RPC 2.0 daemon and bidirectional WebSocket event streaming gateway connecting autonomous AI agents, CI/CD harnesses, desktop apps, and IDE copilots.

- [ ] **v0.2.4.1**: High-throughput asynchronous WebSocket event streaming server (`thme daemon --port 9090`).
- [ ] **v0.2.4.2**: JSON-RPC 2.0 method router exposing all THME capabilities (inspect, surgery, validate, export).
- [ ] **v0.2.4.3**: Cryptographic HMAC-SHA256 surgery recipe signing and provenance verification engine.
- [ ] **v0.2.4.4**: Autonomous CLI Agent adapter (Claude Code, Gemini CLI, Aider, OpenHands).
- [ ] **v0.2.4.5**: CI/CD Orchestration Harness adapter (Harness CI/CD, GitHub Actions, GitLab CI).
- [ ] **v0.2.4.6**: Desktop Studio remote connection bridge connecting `thme-gui` to remote GPU daemons.
- [ ] **v0.2.4.7**: IDE & Copilot extension bridge (VS Code, Cursor, Windsurf, Copilot LM Tools).
- [ ] **v0.2.4.8**: Real-time event broadcasting: per-token throughput, layer execution, thermal, and memory pressure.
- [ ] **v0.2.4.9**: CLI subcommand `thme daemon` with full authentication and remote access control flags.

*Production Pipeline Impact*: Provides a universal control plane connecting any AI agent or IDE to THME.

---

## Long-term research initiatives

These advanced algorithmic initiatives are documented in the backlog and intentionally deferred to subsequent major milestones:

- **Topological Hyper-Graph Neural Architecture Search**: Automated micro-circuit rewiring using topological data analysis (TDA) persistent homology to detect and prune redundant manifold loops.
- **Continuous Online RL Adaptation**: Real-time layer manifold adjustment guided by continuous reinforcement learning feedback loops during live conversational inference.
- **Dynamic Mixture-of-Experts Sub-Manifold Synthesis**: Real-time conditional routing dynamically spawning expert sub-networks based on input token semantic entropy.

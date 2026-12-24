<p align="center">
  <img src="assets/brand/thme-banner.gif" alt="THME title spread in black-and-white manga style: the mascot breathing in the left panel; in the right panel a Calabi-Yau manifold turning in 3D and through its fourth dimension inside focus lines, under the THME wordmark" width="900" />
</p>

<h1 align="center">THME</h1>

<p align="center">
  <strong>Topological Heterogeneous Manifold Engine</strong> by Epiphanes<br>
  A pure-Rust workbench for taking language models apart, changing how they are stored and run,<br>
  and measuring what each change costs.
</p>

<p align="center">
  <a href="https://github.com/EdEpiphanes/THME-Epiphanes/actions/workflows/ci.yml"><img src="https://github.com/EdEpiphanes/THME-Epiphanes/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <img src="https://img.shields.io/badge/Rust-2021%20%C2%B7%20MSRV%201.95-orange?logo=rust&style=flat-square" alt="Rust 2021, MSRV 1.95" />
  <img src="https://img.shields.io/badge/Formats-SafeTensors%20%C2%B7%20GGUF%20v2%2Fv3%20%C2%B7%20.epiph-10b981?style=flat-square" alt="Formats" />
  <a href="LICENSING.md"><img src="https://img.shields.io/badge/License-AGPL--3.0-blue?style=flat-square" alt="License: AGPL-3.0; commercial license planned" /></a>
</p>

<p align="center">
  <a href="#highlights">Highlights</a> ·
  <a href="#measurements">Measurements</a> ·
  <a href="#what-is-real-today">What is real today</a> ·
  <a href="#thme-studio">Studio</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#status">Status</a> ·
  <a href="#roadmap">Roadmap</a> ·
  <a href="docs/research/THME_measured_findings_2026-11.md">Research notes</a>
</p>

---

## Why THME

Most compression tools apply one format to every layer and report a size. THME is built on
the opposite premise: every tensor can have its own representation, chosen by measuring what
it costs. You describe a change as a declarative **recipe** (or bring your own algorithm via
the **BYOA** registry), THME applies it, runs the model, and a quality gate accepts or rolls
it back.

Each figure is labelled Measured, Tested, Estimate or Simulated. Measured results come only from committed
reports under docs/benchmarks/ (see [Measurements](#measurements)). Anything THME cannot yet measure is labelled as an
estimate or a simulation.

## Highlights

v0.2 is closed: **61 of 90 sub-milestones done, 29 deferred with a named gap** ([closure table](docs/status/v0.2_closure.md)).
Every number below comes from a committed report under [docs/benchmarks/](docs/benchmarks/).

| What | Result | Report |
| :--- | :--- | :--- |
| **Recover a 4-bit model** | SmolLM-135M Q4_0 perplexity 23.70 (round-to-nearest), 22.04 (AWQ), 22.23 (GPTQ), **20.41 with quantization-aware LoRA recovery**; float32 ceiling 19.80 | [qad_lora.json](docs/benchmarks/smollm-135m/data/qad_lora.json) |
| **Run in llama.cpp** | A THME export loads in llama.cpp (CPU, CUDA, Vulkan) and produces the same greedy tokens as THME on 5 prompts | [llama_cpp_load.json](docs/benchmarks/smollm-135m/data/llama_cpp_load.json) |
| **One engine, many backends** | THME CPU, CUDA-PTX, wgpu-Vulkan and DX12 and three llama.cpp builds compared on the same model | [compatibility.json](docs/benchmarks/smollm-135m/data/compatibility.json) |
| **Honest negative results** | Hadamard rotation gave no usable 4-bit or ternary result on either model; recorded, not hidden | [hadamard_comparison.json](docs/benchmarks/smollm-135m/data/hadamard_comparison.json) |
| **KV cache precision** | int8 and int4 caches measured per model; on Pythia-14M the loss comes from the keys | [kv_precision_ppl.json](docs/benchmarks/pythia-14m/data/kv_precision_ppl.json) |
| **A model in one file** | `.epiph` packs weights, recipe, provenance and quality evidence, verified by hash and signature | [format spec](docs/formats/epiph-v1.md) |
| **Safe by default** | `thme scan` inspects a model for code-executing pickles, template injection and hidden executables without loading it | [subsystems](docs/subsystems.md) |
| **Acceptance bands from a standard** | The quality gate's tolerances are checked against US EPA Performance Specification 16 (paper v5.1, section 3.8) | [paper v5.1](docs/research/paper/THME_Epiphanes_Paper_v5.1.md) |

Everything is labelled Measured, Tested, Estimate or Simulated. Next: **v0.3**, plug-and-play workspace, a unified engine
(best permissive features of other engines, gap by gap) and the deferred rows. Plan: **[Now, next, later](ROADMAP.md#now-next-later)**.

## See inside a model

`thme figure MODEL` draws any model it can load as a parts tray: one tray per layer, one block per
tensor. A block's footprint follows the tensor's stored bytes and its height follows its measured
bits per weight. Everything is read from the model file's header; no weights are copied.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/pythia-14m-dark.svg">
  <img alt="Pythia-14M drawn as a parts tray: six layer trays of tensor blocks and the embedding blocks" src="docs/figures/pythia-14m-light.svg" width="760">
</picture>

*Pythia-14M (EleutherAI, Apache-2.0): 6 layers, 76 tensors, 14,067,712 parameters, drawn by
`thme figure models/pythia-14m --out docs/figures`.*

<table>
  <tr>
    <td width="50%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/pythia-14m-layers-dark.gif"><img src="docs/figures/pythia-14m-layers.gif" alt="Pythia-14M, one frame per layer: the tensors of the layer in turn light up" /></picture><br><sub><b>Layers in turn</b>: real layer structure of Pythia-14M</sub></td>
    <td width="50%"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/figures/mock_llama-forward-dark.gif"><img src="docs/figures/mock_llama-forward.gif" alt="The synthetic mock model: every tensor lights up in forward-pass order as ink glass" /></picture><br><sub><b>Forward pass</b> on the synthetic mock model (not a trained model)</sub></td>
  </tr>
</table>

More figures, and how they are made: [docs/figures.md](docs/figures.md).

Models that passed THME's checks, with their evidence: [docs/hall-of-fame.md](docs/hall-of-fame.md).

## Plug and play

THME is meant to work for people who arrive from any background and with whatever tools they use,
so it reads what you already have instead of asking you to move files.

- **Find your models.** `thme discover` lists the models already on your machine from the Hugging
  Face cache, Ollama, LM Studio, llama.cpp and any folder you name (`--path DIR`, `--json`). It is
  read-only and needs no network.
- **Open anything.** SafeTensors, GGUF v2/v3 and `.epiph` load directly (`.epiph` is the Epiphanes
  format: a single verifiable file with weights, model description, recipe, provenance and quality
  results, see [the spec](docs/formats/epiph-v1.md)); pickle files are scanned before they are
  opened.
- **Talk to it from your editor or agent.** `thme mcp` runs a stdio server that other tools can drive.
- **One window.** The Studio shows the same models, and the numbers it can only estimate say so.

- **Get a model.** `thme download ORG/NAME` fetches config, tokenizer and weights from the Hugging Face hub, prints the
  licence first, verifies checksums, skips pickle files unless you name them, and scans the result. Tested
  with a fake server; no real download has been tried yet.
- **Chat in the Studio.** The Chat tab talks to a loaded model through THME's own CPU forward pass, with the model's chat
  template, and shows the measured speed. It steps a KV cache, but the Studio tab itself has not been tried on a real
  model (the command-line `thme chat` has: SmolLM-135M on the CPU).
- **Text in, text out.** `thme tokenize` encodes and decodes text with a model's own `tokenizer.json`, and
  `thme chat-template` renders the model's own chat template from a messages file. Tested on fixtures; a
  the Studio's Chat tab builds on them.
- **A welcome screen.** With no model loaded the Studio shows what `thme doctor` and `thme discover` found, and Open
  loads a model through the safety scan. Its logic is tested; nobody has looked at the window yet.
- **Know your machine.** `thme doctor` says what works here (system, memory, disk, GPU adapter, the models
  found) and what to try next. It marks each fact as checked or assumed.
- **Guides and notebooks.** [Getting started](docs/getting-started.md) has install steps and short guides for analysts, AI engineers and data scientists; [notebooks](docs/notebooks.md) lists the `--json` output of each command.

Planned, not built yet: bridges to Ollama and llama.cpp as model sources (THME-3042 in the [backlog](BACKLOG.md)). Notebooks already work through the `--json` output of each command, with no separate bridge.

## Works today, and not yet

Works (labels as in the table below; details in [CHANGELOG.md](CHANGELOG.md) Unreleased):

- **`thme serve`**: OpenAI-compatible server (`/v1/chat/completions` with streaming, tools, thinking off by default). Engine `auto` uses llama.cpp when a `llama-server` is found, else THME's own native Qwen3.5 CUDA decode (with MTP speculative decoding, `--mtp-depth`, `--no-mtp`). Flags exist for `--kv-type`, `--kv-layers`, `--ctx`, `--ctx-auto`, `--brain claude`, `--strata-config`, `--share tailscale|funnel|cloudflare`, `--no-preamble`, `--no-memory`. Rooms, memory with compaction, the `brief` and `spawn_agent` tools are in. Most of these are unit-tested, not yet run live.
- **MedGemma 2 26B** runs through the PolyStrata bridge (`--strata-config`), not through THME's own engine.
- **Studio shell** (`thme gui`): Chat, Terminals, Models, Server, Share, Options, Review, Lab. Hand-tested; 18 open defects ([hand test](docs/gui-hand-test-2026-12-17.md)).

Not yet:

- No native Gemma 4 decode; native decode covers Qwen3.5 only (THME-3207).
- No real tunnel run through Share (THME-3205); the public modes are unit-tested only.
- No 256k context measurement (THME-3227); the native engine takes `--ctx` up to 65,536, run on Bonsai up to 11k tokens ([report](docs/benchmarks/bonsai-27b/native-ctx-2026-12-24.md)).
- No committed report for the Bonsai prefill speed; acceptance rates of MTP were not recorded.

## Measurements

Perplexity on the full WikiText-2 test split, quality gate at a rise of 0.45 or less (gate v2: 2.25 percent at 20 and above).
The full tables, charts and method are in [docs/benchmark_dossier.md](docs/benchmark_dossier.md); datasets and licences in
[docs/benchmark-datasets.md](docs/benchmark-datasets.md).

| Model | Source | Uniform Q8_0 | Q4_0 round-to-nearest | Q4_0 AWQ | Q4_0 GPTQ | Q4_0 + LoRA recovery |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM-135M | 19.80 | 19.83 (passes) | 23.70 | 22.04 | 22.23 | **20.41** |
| Pythia-14M | 114.29 | 115.12 (passes gate v2, fails v1) | 193.00 | 170.70 | 180.55 | not run |

Read with care: one run per cell unless a report says otherwise; AWQ is the mean of five seeds and recovery the mean of
three; Pythia-14M's Q8_0 result has not been cross-checked with a reference quantizer. Each comparison was registered before it
ran ([method](docs/research/measurement-drift-protocol.md)).

## What is real today

| Capability | Status | Evidence |
| :--- | :--- | :--- |
| SafeTensors, GGUF v2/v3 and .epiph import, 28 GGML types | Implemented | Unit and fuzz tests |
| Reference forward pass (LLaMA family, GPT-NeoX) | Tested | `scheduled_forward_matches_plain_forward_and_validates_inputs` and `uniform_model_has_perplexity_equal_to_vocabulary_size` (`src/inference/`) |
| Precision round trips: FP16, BF16, Q8_0, Q4_0, ternary TQ1_0 | Tested | `every_fp16_code_round_trips`, `decode_matches_the_bit_shift_definition_of_bf16`, `q8_round_trip_stays_within_half_a_step`, `ternary_round_trip_leaves_three_levels_per_block` |
| GGUF v3 export | Tested | Writer round trips and structure checks (`tests/test_gguf_writer.rs`, `tests/test_exporter_compatibility.rs`); per-tensor formats (Q4_K, Q5_K, Q6_K, ternary) also tested |
| Precision sweep, random-placement control, depth probe | Implemented | `examples/precision_sweep.rs`, `examples/depth_probe.rs`; random placements keep format counts (`matched_random_keeps_format_counts`) |
| `thme validate --report`, `thme co-surgery MODEL --tokens` | Tested | Stored verdicts are re-judged by the gate (`src/cli/validate.rs`); co-surgery in `tests/test_co_surgery.rs` |
| Surgery recipes, BYOA registry | Implemented | Recipes are measured through the verification pipeline and co-surgery |
| Layer sensitivity profiler (`thme profile`) | Estimate | Analytic model; not yet calibrated against measured sensitivity |
| `thme evaluate --recipe`, `thme search` | Tested | `search_runs_end_to_end_and_emits_a_recipe` (`src/cli/search.rs`); exact DP solver checked against exhaustive search (`equals_exhaustive_search`, `src/engine/alloc.rs`); real-model results pending |
| Pareto allocator (`thme plan`) | Estimate | Analytic costs; superseded by `thme search` for measured allocation |
| Co-surgery without tokens, Studio Co-Surgery tab | **Simulated** | Analytic proxy, labelled as simulated in the output |
| Native Qwen3.5 (Bonsai Ternary 27B) on CUDA, decode and prefill | Measured, single runs | Plain 31.0 and MTP depth 2 52.7 tokens/s, RTX 4060 Ti, three prompts: [report](docs/benchmarks/bonsai-27b/mtp-depth-2026-12-18.md). The 121 tokens/s prefill figure is one run with no report (THME-3195, 3196) |
| `thme serve` (OpenAI-compatible, streaming, cancel) | Tested | Serve unit tests; live run on Bonsai; Hermes run pending (THME-3197) |
| GPU kernels for 11 more GGML types (Q8_0, Q4_K, Q5_K, Q6_K, Q4_1, Q5_0, Q5_1, Q3_K, Q2_K, F16, BF16) | Tested for correctness | Match the CPU decoders on random blocks; no speed measured, no real model per type (THME-3199) |
| New Studio shell (Chat, Terminals, Models, Server, Share, Options, Review, Lab) | Hand-tested | 18 open defects: `docs/gui-hand-test-2026-12-17.md` (THME-3201, 3202) |
| Speculative decoding formula, roofline, energy | Model | Formulas over published hardware specs; no timing measured |
| Paradigm converter | Implemented | Rewrites the IR; converted models are not evaluated |
| PyTorch/CUDA scripts, LoRA merge, MCP server, VS Code extension | Implemented | Unit tests |
| BYOA algorithms in recipes | Tested | Contract-checked; Hadamard-rotated ternary and 4-bit built-ins; invalid transforms refused |
| Studio Live 3D view | Tested | Per-tensor activity, residual updates and anomalies from the forward-pass probe (`src/inference/probe.rs`) |
| `.epiph` model files | Tested | Round trip, corruption and truncation, GGUF conversion byte-identical to the source |
| `thme scan` security scanner | Tested | Built fixtures for each rule; nothing is loaded or run |
| Engine primitives (`src/engine`) | Tested | Oracles: explicit Hadamard matrix, exhaustive search, round-and-clamp |
| Other Studio tabs | Implemented | Real screenshots below; telemetry uses a synthetic demo model |

## THME Studio

A native desktop workbench (`thme-gui`, egui) in a black-and-white manga style: paper, ink,
screentone and glass panels, set in Chakra Petch. Every image here is the actual app, captured by
`scripts/capture_studio.ps1` and `scripts/record_gif.ps1`.

### Live 3D model view

Watch a model compute. The default **Manifold** view binds each of the 25 patches of a
Calabi-Yau quintic cross-section to a layer: a patch's tone is the layer's format family and its
light is the layer's **measured** residual update in the current window. The surface turns
through its fourth dimension while token particles ride across it. The geometry is
illustrative; the tones and light are measured. **Layer slabs** shows the detail: every slab is
one applied layer, every row a linear tensor split into output-channel groups, lit by measured
output magnitude, with particles carrying the residual stream between layers. Non-finite
values, exploding residuals and dead MLP units are marked and listed beside the view. Drag to
orbit, scroll to zoom, hover for statistics. Point it at any local LLaMA-family or GPT-NeoX
folder, or run the built-in synthetic demo shown here.

<p align="center">
  <img src="assets/gifs/live-3d-manifold.gif" alt="Recording of the Live 3D manifold view: a black-and-white manga-shaded Calabi-Yau surface turning and morphing through its fourth dimension, patches toned by format family and lit by measured layer activity, token particles flowing, and the patches of one layer at a time turning to ink glass as the forward pass walks through the layers" width="760" />
</p>

<table>
  <tr>
    <td width="50%"><img src="assets/gifs/live-3d-slabs.gif" alt="Recording of the Live 3D layer-slab view with measured per-channel activity and token-flow particles; the layer the forward pass is on turns to ink glass with a manga ink splash" /><br><sub><b>Layer slabs</b>: tensors, channel groups, residual flow; ink glass marks the layer in turn</sub></td>
    <td width="50%"><img src="assets/gifs/dashboard.gif" alt="Recording of the Studio dashboard in the Manga Panel theme" /><br><sub><b>Manga Panel</b> theme (default); <b>Manga Night</b> and <b>Manga Ink</b> keep the red</sub></td>
  </tr>
</table>

<sub>Recorded from the real app with `scripts/record_gif.ps1` while it runs the synthetic demo
(pseudo-random weights, mixed formats), so perplexity is not meaningful; the activity is real
computation. Binary and phase families and adaptive routing are in the legend as not implemented.</sub>

### Workspaces

The other tabs below show the Studio's built-in synthetic demo model, so every number on screen
is illustrative rather than measured.

<table>
  <tr>
    <td width="50%"><img src="assets/screenshots/00-dashboard.png" alt="Studio dashboard tab" /><br><sub><b>Dashboard</b>: model summary, sensitivity allocation, audit stream</sub></td>
    <td width="50%"><img src="assets/screenshots/02-layer-tweaker.png" alt="Studio layer tweaker tab" /><br><sub><b>Layer Tweaker</b>: per-layer anatomy, α/β/γ ratios, BYOA sub-block algorithms</sub></td>
  </tr>
  <tr>
    <td><img src="assets/screenshots/03-matrix-engine.png" alt="Studio matrix engine tab" /><br><sub><b>Matrix Engine</b>: per-parameter transformation decisions</sub></td>
    <td><img src="assets/screenshots/04-benchmarks.png" alt="Studio benchmarks tab" /><br><sub><b>Benchmarks</b>: flow simulator, KV-cache scaling, roofline deck</sub></td>
  </tr>
</table>

<details>
<summary>All ten tabs</summary>

| | |
| :---: | :---: |
| <img src="assets/screenshots/01-models.png" alt="Models tab" /><br><sub>Models</sub> | <img src="assets/screenshots/05-history.png" alt="History tab" /><br><sub>History</sub> |
| <img src="assets/screenshots/06-audit-log.png" alt="Audit log tab" /><br><sub>Audit Log</sub> | <img src="assets/screenshots/07-surgery-export.png" alt="Surgery and export tab" /><br><sub>Surgery & Export</sub> |
| <img src="assets/screenshots/08-dev-lab.png" alt="Dev lab tab" /><br><sub>Dev Lab & Training</sub> | <img src="assets/screenshots/09-co-surgery.png" alt="Co-surgery tab" /><br><sub>Co-Surgery</sub> |

</details>

## Quickstart

Requires Rust 1.95 or newer. Measuring perplexity also needs Python with `tokenizers`.

```bash
git clone https://github.com/EdEpiphanes/THME-Epiphanes.git
cd THME-Epiphanes
cargo build --release
```

**Explore without any download** (synthetic fixture):

```bash
cargo run --example generate_mock_model
./target/release/thme inspect examples/mock_llama
./target/release/thme scan examples/mock_llama                       # security scan, loads nothing
./target/release/thme epiph pack examples/mock_llama --out target/mock.epiph
./target/release/thme epiph verify target/mock.epiph                 # digests, shapes, types
./target/release/thme gui
./target/release/thme serve MODEL.gguf --listen 127.0.0.1:8080   # OpenAI-compatible server (Qwen3.5 native; other models via llama-server)
./target/release/thme serve MODEL.gguf --gpu-layers 56   # llama.cpp path: fewer layers on the GPU, less VRAM, slower; --chats N answers N chats at once (default 1)
./target/release/thme serve MODEL.gguf --calculus-off kv_waterfill,epi_tree   # calculus switch (or `all`); env THME_CALCULUS_OFF. In serve it drives only native split-K and the llama.cpp KV plan (needs --kv-type q4_0); the other laws are not used by serve yet
./target/release/thme room recipe ROOM task.json --param key=value   # task with pass/fail checks and retries (Goose recipe format, JSON); needs a running `thme serve --workdir DIR --allow "cargo test"`
```

**Measure a real model.** Put a Hugging Face checkpoint (`model.safetensors` + `config.json`)
in `models/<name>/`. Weights are never committed.

```bash
pip install tokenizers
python scripts/prepare_eval_tokens.py --repo EleutherAI/pythia-14m

# Quality gate: source vs exported GGUF vs surgery recipe. production_verification only
# accepts its --target models (SmolLM-135M here); Pythia-14M is measured with the tools below.
python scripts/prepare_eval_tokens.py
cargo run --release --example production_verification -- --target smollm135m \
    --model-path models/SmolLM-135M --tokens target/eval/wikitext2_test.SmolLM-135M.u32

# Gate the report it wrote
./target/release/thme validate --report target/verification_report.json

# What does each format, role and layer cost?
cargo run --release --example precision_sweep -- \
    --model-path models/Pythia-14M --tokens target/eval/wikitext2_test.pythia-14m.u32 --layer-scan

# How early do predictions settle; what do repeated or skipped layers do?
cargo run --release --example depth_probe -- \
    --model-path models/Pythia-14M --tokens target/eval/wikitext2_test.pythia-14m.u32

# Write the recipe as a GGUF file, each tensor in its own format
./target/release/thme export models/SmolLM-135M -o smollm-mixed.gguf --recipe recipe.json

# Search a mixed-precision recipe under a size budget, then re-check it
./target/release/thme search models/Pythia-14M --tokens target/eval/wikitext2_test.pythia-14m.u32 \
    --budget 0.5 --formats q8_0,q4_0 --emit-recipe target/searched.json
./target/release/thme evaluate models/Pythia-14M --recipe target/searched.json \
    --tokens target/eval/wikitext2_test.pythia-14m.u32

# Closed-loop co-surgery with measured perplexity
./target/release/thme co-surgery models/Pythia-14M --tokens target/eval/wikitext2_test.pythia-14m.u32
```

Each run writes a JSON report. `scripts/generate_dossier.py` and `scripts/generate_charts.py`
turn committed reports into a dossier and charts; neither script contains numbers of its own.

| Model | Role | Full-split evaluation on a 6-core desktop CPU |
| :--- | :--- | :--- |
| [Pythia-14M](https://huggingface.co/EleutherAI/pythia-14m) | Fast iteration on techniques | About 50 s |
| [SmolLM-135M](https://huggingface.co/HuggingFaceTB/SmolLM-135M) | Release verification | About 9 min |

## Architecture

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontFamily': 'Chakra Petch, Bahnschrift, Arial Narrow, sans-serif', 'primaryColor': '#ffffff', 'primaryTextColor': '#0b0b0b', 'primaryBorderColor': '#0b0b0b', 'lineColor': '#0b0b0b', 'secondaryColor': '#f6f6f4', 'tertiaryColor': '#ffffff', 'clusterBkg': '#f6f6f4', 'clusterBorder': '#0b0b0b', 'edgeLabelBackground': '#ffffff', 'noteBkgColor': '#ffffff', 'noteBorderColor': '#0b0b0b', 'actorBkg': '#ffffff', 'actorBorder': '#0b0b0b', 'signalColor': '#0b0b0b', 'labelBoxBkgColor': '#ffffff'}}}%%
flowchart LR
    classDef measured fill:#0b0b0b,stroke:#0b0b0b,stroke-width:2px,color:#ffffff;
    classDef impl fill:#ffffff,stroke:#0b0b0b,stroke-width:1.5px,color:#0b0b0b;

    subgraph In["Import"]
        ST["SafeTensors"]:::impl
        GG["GGUF v2/v3"]:::impl
    end
    IR["ModelIR<br/>tensors, roles, sources"]:::impl
    subgraph Change["Change"]
        R["Surgery recipe / BYOA"]:::impl
        P["Profiler and planner"]:::impl
    end
    subgraph Measure["Measure"]
        F["Reference forward pass<br/>LLaMA · GPT-NeoX"]:::measured
        G["Perplexity gate<br/>accept or roll back"]:::measured
    end
    E["GGUF export"]:::measured
    D["Reports → dossier, charts"]:::measured

    ST & GG --> IR --> P --> R --> F --> G
    G -- accept --> E --> F
    G --> D
```

Solid ink stages are backed by measurements today; white stages are implemented and tested. The full subsystem reference (profiler,
allocator, speculative decoding, roofline, paradigm converter, PyTorch bridge, MCP, CLI flags)
is in **[docs/subsystems.md](docs/subsystems.md)**.

## Status

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/status/status-dark.svg">
  <img alt="Project status board: milestones and sub-milestones done, in progress and open for the v0.1 and v0.2 series, active backlog tickets by area, and tests by module" src="docs/status/status-light.svg" width="900">
</picture>

<sub>Generated by `scripts/generate_status.py` from [ROADMAP.md](ROADMAP.md),
[BACKLOG.md](BACKLOG.md) and the test suite. CI regenerates it and fails if the committed board is stale.</sub>

## Roadmap

Two views of one plan. The **[now, next, later](ROADMAP.md#now-next-later)** view groups work by track; the milestones below show where each version stands. Measurements run on Pythia-14M and SmolLM-135M until results are stable.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'fontFamily': 'Chakra Petch, Bahnschrift, Arial Narrow, sans-serif', 'primaryColor': '#ffffff', 'primaryTextColor': '#0b0b0b', 'primaryBorderColor': '#0b0b0b', 'lineColor': '#0b0b0b', 'secondaryColor': '#f6f6f4', 'tertiaryColor': '#ffffff', 'clusterBkg': '#f6f6f4', 'clusterBorder': '#0b0b0b', 'edgeLabelBackground': '#ffffff', 'noteBkgColor': '#ffffff', 'noteBorderColor': '#0b0b0b', 'actorBkg': '#ffffff', 'actorBorder': '#0b0b0b', 'signalColor': '#0b0b0b', 'labelBoxBkgColor': '#ffffff'}}}%%
flowchart LR
    classDef done fill:#0b0b0b,stroke:#0b0b0b,stroke-width:2px,color:#ffffff;
    classDef active fill:#ffffff,stroke:#0b0b0b,stroke-width:4px,color:#0b0b0b;
    classDef next fill:#ffffff,stroke:#0b0b0b,stroke-width:1.5px,stroke-dasharray:4 3,color:#52514e;

    A["v0.1.x<br/>Foundations<br/>done"]:::done
    B["v0.2.0<br/>Measured core"]:::done
    C["v0.2.1<br/>Recipe and BYOA lab<br/>done"]:::done
    D["v0.2.2<br/>Formats and calibration"]:::done
    E["v0.2.3<br/>Recovery and distillation"]:::done
    F["v0.2.4<br/>Runtime, speed, KV cache"]:::done
    H["v0.2.5<br/>Math engine"]:::done
    I["v0.2.6<br/>Epiphanes model format"]:::done
    J["v0.2.7<br/>Security and trust"]:::done
    K["v0.2.8<br/>Quality gate,<br/>benchmarks"]:::done
    L["v0.2.9<br/>Translation layer,<br/>convergence"]:::done
    M["v0.3.0<br/>Plug and play workspace"]:::active
    G["v0.3<br/>Routing, distillation,<br/>GPU, scale-out"]:::next
    A --> B --> C --> D --> E --> F --> H --> I --> J --> K --> L --> M --> G
```

<sub>Solid ink: closed · thick frame: in progress · dashed: next. Live counts are on the [status board](#status).</sub>

| Milestone | State | What remains |
| :--- | :--- | :--- |
| v0.2.0 to v0.2.9 | **Closed** (61 done, 29 deferred) | The deferred rows and their gaps: [closure table](docs/status/v0.2_closure.md) |
| **v0.3.0 Plug and play workspace** | In progress | Models found on the machine, a doctor command, tokenizer and chat templates, one Studio place to chat, test and tweak |
| v0.3 Engine and scale | Next | Unified engine port from other permissive engines, GPU weight budget, routing, distillation beyond testing, scale-out |
| v0.4 to v0.5 | Later | Studio visual checks; CUDA backward pass inside THME (shelved, [THME-3107](BACKLOG.md)) |

Full plan with sub-milestones: **[ROADMAP.md](ROADMAP.md)** · Tickets: **[BACKLOG.md](BACKLOG.md)**

## Research

<img src="assets/brand/thme-mascot-loop.gif" align="right" width="360" alt="The THME mascot, drawn in black-and-white manga style, breathing slowly while a wireframe Calabi-Yau manifold turns in her hands" />

THME is also a research programme into heterogeneous representations for language models. Index: [docs/research/](docs/research/README.md).

- **[Epiphanes Math paper, version 5.1](docs/research/paper/THME_Epiphanes_Paper_v5.1.md)** (the quality gate, allocator and measured evaluation; adds the US EPA PS-16 acceptance bands and the measurements committed since version 5; [what changed and what is missing](docs/research/paper/README.md))
- [Research Programme v2](docs/research/THME_Research_Programme_v2.pdf): hypotheses, method, controls
- [Measured findings, November 2026](docs/research/THME_measured_findings_2026-11.md): what the first experiments support and refute
- [Research Dossier v3.1](docs/research/THME_Research_Dossier_v3.1_2026-11-13.pdf) (theoretical proposal and engineering brief; no measurements of its own) and its [review against the repository](docs/research/REVIEW_dossier_v3.1.md)

## Contributing

Read [AGENTS.md](AGENTS.md) (rules for humans and AI agents), [CONTRIBUTING.md](CONTRIBUTING.md)
and the [production workflow](docs/WORKFLOW.md) (backlog, pull requests, CI gates, releases).
Planned work lives in [BACKLOG.md](BACKLOG.md).
Before any change: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test`.
New benchmark numbers must come from a committed report under `docs/benchmarks/`.

Security: [SECURITY.md](SECURITY.md) · Conduct: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) ·
License: [AGPL-3.0](LICENSE). A commercial license is planned for a later release ([LICENSING.md](LICENSING.md)).

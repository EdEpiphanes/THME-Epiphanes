# AGENTS.md

> Operational Guidelines, Non-Negotiable Standards, and Architecture Playbook for AI Coding Agents and Human Contributors.

---

## 1. Project Identity & Governance

- **Project Name**: THME (Topological Heterogeneous Manifold Engine)
- **Organization / Company**: Epiphanes
- **Repository**: `https://github.com/EdEpiphanes/THME-Epiphanes`
- **Backwards-Compatible CLI Alias**: `llm-tweaker`
- **Core Mission**: Provide an open-source, mathematically principled framework for zero-copy LLM memory profiling, layer sensitivity estimation, Pareto precision optimization, and automated Teacher LLM surgery.

---

## 2. Non-Negotiable Rules

All agents and contributors must uphold these rules without exception:

1. **Clean Git Hygiene**:
   - Never commit or print absolute paths from developer machines or personal usernames in code, configurations, logs, or documentation.
   - Use relative workspace paths or forward-slash Unix-style paths.
   - Keep path remapping active to avoid embedding developer machine paths in release binaries: `.cargo/config.toml` strips symbols, and the release workflow passes `--remap-path-prefix` for the cargo home, rustup home and workspace through `RUSTFLAGS` (a committed config cannot name machine prefixes). Machine-local build limits stay in the global `~/.cargo/config.toml`.

2. **No Unverified Empirical Claims**:
   - Never present simulated numbers or synthetic benchmarks as measured hardware results.
   - Published figures must regenerate from a committed report under `docs/benchmarks/` (see `scripts/generate_dossier.py`).
   - Any synthetic telemetry or simulated token flow must be explicitly labeled as simulated or benchmark projections.

3. **Zero Committed Binaries or Model Weights**:
   - Never commit `.safetensors`, `.gguf`, `.bin`, `.pt`, `.onnx`, `.thme`, `.epiph`, `.exe`, `.dll`, `.so`, `.dylib`, or `.pdb` files.
   - Use mock generator scripts (`examples/generate_mock_model.rs`) for testing and CI validation.

4. **Infallible Parsers & Graceful Error Handling**:
   - Model parsers, header readers, and tensor mappers must never panic (`panic!`, `unwrap()`, or `expect()` on external I/O).
   - Return structured `Result<T, E>` types with actionable diagnostic contexts.
   - Enforced by the compiler: `src/lib.rs` and every binary deny `clippy::unwrap_used`, `expect_used`, `panic`, `unreachable`, `unimplemented` and `todo` outside tests, so `cargo clippy -- -D warnings` fails on any new one.


5. **Clean-Room Learning**:
   - Learn from other projects through public documentation, specifications, papers and black-box measurements; do not read, copy or translate their source or shader code (see [docs/clean-room.md](docs/clean-room.md)).
   - Any code taken from outside the repository needs the reference audit, a third-party register entry and the owner's approval first.
   - Owner decision (26 November 2026, widened 27 November 2026, while THME ships only as open source): code under any permissive licence that lets THME use, change and relicense it without conditions beyond notices may be translated or included. That means MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, Zlib, CC0-1.0 and the Unlicense (for example llama.cpp and ggml, MIT). Each import keeps the upstream copyright and permission notice in the file (for Apache-2.0 also the NOTICE text and a statement of changes), has a `docs/third-party.md` row and a provenance entry, and is labelled as derived, never as clean-room. The licence is read from the upstream's own licence file, not from a README or a package index. Copyleft (GPL, AGPL, LGPL, MPL, EPL, CDDL), non-commercial or no-derivatives terms (CC BY-NC, CC BY-ND), custom community licences (such as the Llama licences), code with no licence and code of unclear copyright stay excluded until the owner and counsel decide. Revisit before any commercial release.
---

## 3. Code Standards & CI Requirements

Before submitting any Pull Request or committing changes:

```bash
# 1. Format verification
cargo fmt --check

# 2. Linter with zero warnings tolerated
cargo clippy -- -D warnings

# 3. Full test suite execution
cargo test
```

- **Toolchain**: Rust 2021 edition (version >= 1.95, enforced by the CI `msrv` job).
- **Binary Footprint Constraints**:
  - Release GUI binary (`thme-gui`): <= 25 MB (raised from 15 MB on 25 November 2026 for the embedded PTX kernels, CUDA backend, and GPU diagnostics in the unified binary).
  - Release CLI binary (`thme` / `llm-tweaker`): <= 16 MB (raised from 10 MB on 19 November 2026 for the tokenizer, chat templates, figures and GPU checks in one binary).
- **Dependencies**: Pure Rust wherever feasible; avoid heavy C/C++ runtimes or external dynamic linking requirements.
- **Vocabulary**: Use the terms defined in [CONTEXT.md](CONTEXT.md) in code, docs and reports (for example *quality gate* and *criterion*, never a bare "gate"; *nominal* vs *measured* bits per weight).
- **Process**: Follow [docs/WORKFLOW.md](docs/WORKFLOW.md). Work starts from a ticket in BACKLOG.md, lands through a pull request using the template, and merges only when every blocking CI gate passes (hygiene, fmt/clippy on the pinned toolchain, tests on three OSes, MSRV, measured-claims regeneration, cargo-deny).

---

## 4. Conventional Commits & Branch Naming

- **Branch Naming**:
  - `feature/<name>`: New capabilities or algorithms.
  - `fix/<name>`: Bug fixes and parser hardening.
  - `perf/<name>`: Performance improvements and memory reductions.
  - `docs/<name>`: Documentation, specs, and playbooks.
- **Commit Messages**:
  - `feat(...)`: New user-facing features.
  - `fix(...)`: Bug fixes.
  - `perf(...)`: Performance optimizations.
  - `docs(...)`: Documentation changes.
  - `chore(...)`: Maintenance, dependency updates, repo metadata.
  - `refactor(...)`: Code restructuring without behavioral changes.

---

## 5. Versioning & Production Roadmap (v0.1 to v0.3)

### 5.1 Sub-Milestone Execution Architecture

Every major release milestone $v0.1.x$ is governed by a 4-level sub-milestone decomposition:
$$v0.1.x.0 \longrightarrow \left[ v0.1.x.1, v0.1.x.2, v0.1.x.3, \dots, v0.1.x.9 \right] \longrightarrow v0.1.(x+1).0$$

- **Baseline Contract ($v0.1.x.0$)**: Architectural specification, trait contracts, and baseline benchmark definitions.
- **Parallel Sub-Functions ($v0.1.x.1 \dots v0.1.x.9$)**: Exactly 9 interdependent sub-milestones executed concurrently across modular subsystems, feeding continuously into CI/CD quality gates.
- **Convergence ($v0.1.(x+1).0$)**: End-to-end integration and verification gate preceding the subsequent milestone cycle.

### 5.2 Milestone Progress Ledger

Current focus and priorities live in the **now / next / later** view at the top of [ROADMAP.md](ROADMAP.md#now-next-later); pick work from its *Now* table.

| Version | Focus Area | Sub-Milestones [1-9] Summary | Status |
| :--- | :--- | :--- | :--- |
| **v0.1.0.0** | Core Foundations | [v0.1.0.1 - v0.1.0.9] SafeTensors/GGUF mmap, SVD decay, condition number, Fisher proxy, Pareto allocator (threshold-based; exact DP added later as `thme search --solver dp`), 60 FPS studio, token simulator, recipe engine. | Completed |
| **v0.1.1.0** | Path Hygiene & CI | [v0.1.1.1 - v0.1.1.9] Rebranding, AGENTS.md governance, 3-OS CI matrix, path-leak guard, tag release pipeline, zero warnings, recipe schema, alias, symbol stripping. | Completed |
| **v0.1.2.0** | Format Correctness | [v0.1.2.1 - v0.1.2.9] 28 GGML quant types, zero-alloc decoders, header recovery, crate modularization, 1k fuzz suite, SafeTensors fuzzing, crates.io prep, diagnostic errors. | Completed |
| **v0.1.3.0** | BYOA & REA-LLM Engine | [v0.1.3.1 - v0.1.3.9] Algorithm registry, JSON import/export, architecture rebuilder, open-weights remapping, EWHA reach profile, memory metric, energy model, layer anatomy, SIMD benches. | Completed |
| **v0.1.4.0** | Quality Gate (analytic) | [v0.1.4.1 - v0.1.4.9] Gate decision logic, external evaluator bridge, delta-PPL math, rollback, CLI validate, JSON audit, studio telemetry. Built-in perplexity was an analytic proxy; superseded by the measured gate in v0.2.0. | Completed (Tested) |
| **v0.1.5.0** | Surgery Daemon & 8 Models | [v0.1.5.1 - v0.1.5.9] MCP JSON-RPC server, VS Code .vsix, Copilot LM tools, train_cuda.py, HF config generator, PEFT LoRA merger, 8 model paradigms, sparse upcycling, SLM BitNet. | Completed |
| **v0.1.6.0** | Speculative Decoding | [v0.1.6.1 - v0.1.6.9] Prefix manifold extractor, strided sampler, BitNet draft, rejection sampling, Leviathan speedup math, horizon search, tree topology, 2D attention mask, CLI speculate. | Completed |
| **v0.1.7.0** | Roofline & Kernel Profiler | [v0.1.7.1 - v0.1.7.9] Hardware DB, linear/attn intensity, SwiGLU math, 4-tier cache sim, eviction latency model, roofline boundary, thermal TDP, CLI roofline, Tab 4 deck. | Completed |
| **v0.1.8.0** | Quantization Exporter | [v0.1.8.1 - v0.1.8.9] BitNet packer, ternary unpacker, pure GGUF v3 writer, metadata sync, SafeTensors writer, streaming chunk I/O, MSE scale search, CLI export, downstream testbed. | Completed |
| **v0.1.9.0** | Closed-Loop Co-Surgery | [v0.1.9.1 - v0.1.9.9] Co-surgery state machine, prompt synthesizer, agent bridge, 3D Pareto optimizer, hypervolume indicator, self-healing relaxation, rollback watchdog, CLI co-surgery, Tab 2 dashboard. | Completed |
| **v0.2.0.0** | Measured Core | [v0.2.0.1 - v0.2.0.9] Reference forward pass (LLaMA, GPT-NeoX), WikiText-2 tokenization with hashes, measured gate, report-driven dossier and charts, precision sweep and depth probe, HF reference cross-check, retire analytic proxy, real Studio screenshots and GUI fixes, release engineering. | Closed 27 November 2026; no v0.2.0 release, first release will be a beta ([closure table](docs/status/v0.2_closure.md)) |
| **v0.2.1.0** | Recipe & BYOA Lab | [v0.2.1.1 - v0.2.1.9] `thme evaluate --recipe`, BYOA encode/decode contracts, measured cost table, greedy allocator on measured costs, global refinement, automatic random controls, measured Pareto front, calibration/validation/test split, Studio recipe workbench. | Closed 27 November 2026 ([closure table](docs/status/v0.2_closure.md)) |
| **v0.2.2.0** | Formats & Calibration | [v0.2.2.1 - v0.2.2.9] Per-tensor GGUF formats, Q4_K/Q5_K/Q6_K, calibration activations, AWQ-style scaling, GPTQ-style rounding, Hadamard rotation, SmoothQuant migration, llama.cpp compatibility, measured artifact size. | Closed 27 November 2026 ([closure table](docs/status/v0.2_closure.md)) |
| **v0.2.3.0** | Recovery & Distillation | [v0.2.3.1 - v0.2.3.9] Backward pass or trainer bridge, quantization-aware distillation, LoRA recovery, teacher calibration data, loop and early-exit objectives, exit heads, recovery cost accounting, overfitting guard, recovered-candidate reports. | Closed 27 November 2026 ([closure table](docs/status/v0.2_closure.md)) |
| **v0.2.4.0** | Runtime, Speed & KV Cache | [v0.2.4.1 - v0.2.4.9] Incremental decoding, KV bytes vs context, CPU throughput, quantized kernels, peak memory, KV quantization, calibrated roofline, measured speculative decoding, energy where measurable. Bonsai native CUDA decode, MTP and `thme serve` landed 17 December 2026 (THME-3195 to 3199); MTP depth 2 default with a committed report 18 December (THME-3196). | Closed 27 November 2026 ([closure table](docs/status/v0.2_closure.md)) |
| **v0.2.5.0** | Math Engine Foundations | [v0.2.5.1 - v0.2.5.9] Error type, exact DP allocator, number formats with bounds, transport, bases and rotations, ODE steppers, projections, SVG visual engine, conversion registry. | Closed 27 November 2026 ([closure table](docs/status/v0.2_closure.md)) |
| **v0.2.6.0** | Epiphanes Model Format | [v0.2.6.1 - v0.2.6.9] .epiph container, signatures, quantized payloads, tokenizer, streaming, compression, GPU/CPU placement, Studio support, compatibility reports. | Closed 27 November 2026 ([closure table](docs/status/v0.2_closure.md)) |
| **v0.2.7.0** | Security & Trust | [v0.2.7.1 - v0.2.7.9] Model scanner, more formats, scan on import, permission record, sandbox design and build, read-only guardrail detection, optional safety layers, supply chain. | Closed 27 November 2026 ([closure table](docs/status/v0.2_closure.md)) |
| **v0.2.8.0** | Quality Gate & Benchmarks | [v0.2.8.1 - v0.2.8.9] Versioned gate, benchmark registry, runner, metrics, statistics, three-state gate, contamination check, charts, schemas and claim register. | Closed 27 November 2026 ([closure table](docs/status/v0.2_closure.md)) |
| **v0.2.9.0** | Translation Layer & Convergence | [v0.2.9.1 - v0.2.9.9] Operation graph, exact symmetries, layout planner, architecture inference, compatibility ladder, llama.cpp checks, engine Studio views, docs, v0.3 convergence gate. | Closed 27 November 2026 ([closure table](docs/status/v0.2_closure.md)) |
| **v0.3.0.0** | Plug and Play Workspace | [v0.3.0.1 - v0.3.0.9] `thme discover`, `thme doctor`, tokenizer and chat templates, Studio chat tab, Hub download with scan on import, Ollama, LM Studio and llama.cpp bridges, MCP setup, first-run guide, notebook bridge, installs per background. New shell window and terminal panes in review 17 December 2026 (THME-3201 to 3203); serve harness (Claude brain, PolyStrata bridge, share modes, KV and context flags, Review page) built 18 December (THME-3224 to 3231), unit-tested, no real tunnel run. | Active |
| **v0.3.1+** | Routing, Distillation, GPU, Scale-out, New Architectures | Routing and needles, distillation and autonomy with budget caps, advanced mathematics, CUDA/Vulkan/Metal, NVMe streaming, multi-node, agentic gateway, trained v3.0 architectures; commercial release afterwards (version TBD). | Deferred |

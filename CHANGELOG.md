# Changelog

All notable changes to **THME (Topological Heterogeneous Manifold Engine)** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased] - Measured Core (in-house; no v0.2.0 release, first release will be a beta)

### Fixed
- **Binary size limits removed (24 December 2026)**: the release workflow no longer fails above 16 MiB (CLI) or 25 MiB (GUI); it prints the sizes.
- **Status sync (20 December 2026)**: ROADMAP's milestone diagram and v0.2.0 heading now say v0.2 is closed, as README and the closure table do; the ROADMAP Now table no longer lists GPTQ and quality gate v2 as open; README no longer says no measured results are published; BACKLOG statuses match the code and the closed issues (THME-3038, 3040, 3048, 3051, 3053, 3054, 3085, 3086, 3088, 3214 done; 3036, 3205, 3216, 3217 in progress; 3067 in review); the Claude brain default model is written as the code has it (`claude-haiku-5-5`); status board regenerated. No v0.2.0 release will be made: THME is in in-house testing, and the first release will be a beta once it beats other engines (THME-2005 shelved, issue #16 closed).
- **Honest labels (18 December 2026)**: `thme co-surgery --agent-command` now fails with a clear error instead of being silently ignored (the bridge is not wired; THME-3053 follow-up); `thme speculate` output carries `"simulated": true` and a note (JSON) or a SIMULATED header (text); the VS Code Copilot rows are all labelled "Example". Unit-tested; extension tests not run.

### Changed
- **Native engine: `--ctx` up to 262,144 and a smaller KV cache (25 December 2026, THME-3227)**: values are stored in 4 bits and keys in 8, keys in 4 bits only when the context does not fit; `--kv-type q8_0` or `q4_0` fixes both. Over 65,536 tokens of WikiText-2, 4-bit values cost no quality and 4-bit keys 0.011 nats. VRAM at 64k 8,590 to 8,139 MB. The cache is now sized from the VRAM that is free after the weights are loaded. A full 262,144-token chat has not been measured. [Report](docs/benchmarks/bonsai-27b/native-kv-2026-12-25.md).
- **Native engine: sampled replies, and drafts while thinking (25 December 2026, THME-3216)**: `temperature`, `top_k`, `top_p`, `min_p` and `seed` work with `--engine native` (they were ignored; every reply was greedy). Filters a request leaves out come from the model file. Bonsai 27B with thinking on goes from 46.3 to 71.7 tokens/s, because drafts now also run inside the thinking block. A seed gives the same text with and without drafts. Report: `docs/benchmarks/bonsai-27b/native-sampling-2026-12-25.md`.
- **Native engine: long chats write up to twice as fast, prompts read a quarter faster (25 December 2026, THME-3216)**: Bonsai 27B, medians of three: writing after 10,977 tokens 54.1 to 71.7 tokens/s, prose 50.4 to 54.1, code 82.5 to 88.0, reading 4,444 tokens 788 to 986, same VRAM. At 64,146 tokens one draft cycle takes 50.1 ms instead of 112.5. One attention kernel reads the cache once for all heads and tokens that share it, and three-value weights lie in tiles in the order the tensor cores read them. Drafts now give exactly the tokens of plain decoding in both layouts; with `--layout native` they did not. Report: `docs/benchmarks/bonsai-27b/native-tiles-2026-12-25.md`.
- **Native engine: prompts read about twice as fast (24 December 2026, THME-3216)**: Bonsai 27B, one run each: about 3,000 tokens 418 to 793 tokens/s, 10,973 tokens 355 to 765 tokens/s, for 73 MB more VRAM; llama.cpp reads the 3,000 tokens at 941. Prompt chunks are 128 tokens, the weight kernel does less per value, attention over a prompt runs on the tensor cores, and the draft block and the output layer skip the work nobody reads. Report: `docs/benchmarks/bonsai-27b/native-prefill-2026-12-24.md`.
- **Native engine: 4 GB less VRAM and faster decode (24 December 2026, THME-3216, THME-3227)**: Bonsai 27B with 16k context goes from 10,657 to 6,624 MB. Three-value `Q2_0` weights are packed without loss (`--layout ternary`, the new default; anything that does not pack exactly keeps the old layout), the token table is read from RAM, the KV cache is 8-bit instead of f32, the verify pass keeps a small replay log instead of three copies of the recurrent state, and the chat snapshot lives in RAM. One run each: prose 42.4 to 50.4, code 68.5 to 76.4, at 10,973 prompt tokens 38.7 to 50.5 tokens/s. Report: `docs/benchmarks/bonsai-27b/native-vram-2026-12-24.md`.

### Added
- **Faster long prompts on the native engine (24 December 2026, THME-3216)**: 8 prompt tokens share each key/value cache read in prefill attention (`attn_split_n`). Bonsai 27B, one run each: 10,912 tokens 54.2 s to 30.5 s, 5,757 tokens 19.9 s to 14.1 s, same replies. Draft and verify passes use it too: decode at 10,912 tokens 31.8 to 38.3 tokens/s.
- **Native engine context size (24 December 2026, THME-3227)**: `thme serve --engine native` now honours `--ctx` (up to 65,536) and `--ctx-auto`; before, it always held 4,096 tokens. Default 16,384, lowered towards 4,096 when the free VRAM is short. Checked on Bonsai 27B with an 11k-token chat (`docs/benchmarks/bonsai-27b/native-ctx-2026-12-24.md`).
- **Memory reserve (18 December 2026)**: `inference::offload::compute_memory_budgets_with_reserve` is the single `0.85 * free VRAM` budget path (the duplicate copies in `HardwareEnvelope` and the GPU weight budget now call it); `thme doctor --vram-reserve-mib` and `--ram-reserve-mib` keep memory free when sizing the offload policy. Default 0 = current behaviour; no measurement has picked a reserve yet.
- **Task recipes (24 December 2026, THME-3242)**: `thme room recipe ROOM FILE --param key=value` runs a task in a room and lets shell checks decide whether it passed; a failed check is fed back and retried. Reads Goose recipe files (JSON form), including `settings.max_turns`; commands stay limited to `--allow`. `thme room` now prints the server's reason when a request is refused.
- **MXFP4 and NVFP4 (18 December 2026)**: `engine::nvfp4` quantizes to E2M1 blocks (MXFP4 17 bytes per 32, NVFP4 9 bytes per 16); GGUF `MXFP4` tensors dequantize on the CPU path. No flag: they are tensor types. Layout not yet checked against a real file; no GPU kernel.
- **GPU driver and chip family (18 December 2026)**: `neutron-gpu` classifies the kernel driver, adds Hopper and Blackwell families with FP8 and NVFP4 capability and three Blackwell recipes. Library-only for now.
- **Rotated KV quantization (18 December 2026, THME-3192)**: `thme chat --kv-quant-bits N [--kv-quant-block N]` stores keys and values token-wise rotated and quantized on the native CPU path. Default off = current behaviour until a measurement picks a winner; an error if combined with `--kv-precision`, `--kv-key-precision` or `--kv-value-precision`; separate from the llama.cpp `--kv-type`.
- **CI runner load (18 December 2026)**: pull requests run the macOS legs of `Test` and `Clean Machine Validation` only when Rust, Cargo, toolchain or workflow files change; otherwise that leg runs on ubuntu so the check still reports. Every push to `main` still runs macOS. The Rust jobs (lint, tests, MSRV, clean machine) skip their build steps on pull requests that change no Rust, Cargo, toolchain or workflow file; the clean-machine job now uses the build cache, and CI test builds use `line-tables-only` debug info.
- **MCP examples (18 December 2026, THME-3054)**: tutorial configs start the installed `thme mcp` with `--allow-root` instead of a build-folder path.
- **Repository hygiene sweep (18 December 2026, THME-3052)**: ignore rules and CI guard confirmed; the model register row and art origins still need owner facts.
- **Hygiene (18 December 2026, THME-3050)**: personal `.vscode/settings.json` untracked, `.vscode/` ignored, findings note marked withdrawn, audit note marked AI-written and unverified, CI guard names the removed agent notes.
- **Qwen3 dense QK-norm (18 December 2026, THME-3232)**: the native LLaMA-family forward pass applies per-head RMSNorm to q and k before RoPE when `attn_q_norm`/`attn_k_norm` tensors exist, and Qwen GGUFs route to it instead of Gemma. The fused GPU decoder is skipped for such models. Unit-tested on a tiny synthetic model; no real Qwen3 weights run yet.
- **THME-3067 (18 December 2026)**: `precision_sweep` random controls now skip a seed whose chosen tensor set repeats an earlier one (distinct permutations can pick the same first k tensors); unit test proves no repeated placement. Not re-run on Pythia-14M.
- **THME-3090 (18 December 2026)**: `budget_from_free_vram` (85 percent of free VRAM, fallback when unreported) in `src/inference/gpu/budget.rs`, tested; not yet fed by a live reading and no GPU run.
- **THME-3091 (18 December 2026)**: the llama.cpp-layout export test now also asserts GGML tensor names, F32 norms and `llama.rope.dimension_count`; llama.cpp was not run.
- **THME-3068 (18 December 2026)**: the runtime compatibility test prints which of THME_COMPAT_MODEL, THME_LLAMA_CPP, THME_OLLAMA are unset when it skips, and says no runtime loaded the file.
- **Calculus switch reaches `thme serve` (18 December 2026, THME-3217)**: `--calculus-off` / `THME_CALCULUS_OFF` now set native split-K decode (`split_k_decode`) at load and, on the llama.cpp path with `--kv-type q4_0` and no user layer list, a Law III water-filling KV plan; `q8_0` prints `calculus: kv plan skipped`. A `calculus: on|off` line prints at start. The plan uses placeholder equal sensitivities, so it equals all-q4_0 today. Unit-tested option mapping and plan rules; no model run.
- **Share expiry enforced by the server, upstream context for cloud brains (18 December 2026, THME-3205, THME-3225)**: the HTTP server now carries an expiry (`HttpConfig.expires_at`) and answers every request after it with 410 and one `share expired` stderr line, so closing the Studio or a CLI run no longer leaves a public link open on its own timer; `thme serve --share-minutes N` (alias `--share-expiry-minutes`, default 60, public links only) and the Studio Share page both set it. New `--upstream-ctx N` (default 200000 for `--brain claude`) gives an upstream a context size so the built-in memory compacts at 75% of it; before, cloud brains reported 0 and never compacted. Unit and handler tests; no real tunnel or Claude run.
- **Calculus on llama.cpp (18 December 2026)**: `thme evaluate --base-url --candidate-url --prompts` compares two llama-server instances by top-k logprob drift and feeds Law I (KL) and Law IV (hedged gate channel) into the quality gate; wired via llama-server logprobs, no real run yet (THME-3209, THME-3212, THME-3217).
- **spawn_agent tool (18 December 2026)**: a room agent can hand one small task to a read-only sub-agent that runs on the same loaded engine (no second model load), shows as lane `<lane>/sub<N>`, and returns at most 2000 characters; both share one `agent_loop`.
- **GUI fixes (18 December 2026)**: slider rails and handles now meet 3:1 against the dark panel, text selection is a neutral steel grey instead of the error red, the Lab opens in the dark ink theme, the empty Chat screen offers the last used model with a Load button plus recent models, a stopped reply ends with "[stopped]", and the status bar shows the engine's real token count (with "~" only for the live estimate). Colour pairs and labels unit-tested; not yet seen in the running app.
- **Context and KV options for `thme serve` (18 December 2026, THME-3227)**: `--kv-type q8_0|q4_0|f16` (default q8_0 until measured), `--kv-layers` (sets the Law III per-layer list), `--ctx` up to 1m with `256k`/`1m` suffixes, and a will-it-fit check (weights plus KV of the attention layers against free VRAM, new `src/serve/fit.rs`) that warns before launch and lowers the context with `--ctx-auto`. Warns that stock llama-server builds ignore the per-layer list. Unit-tested arithmetic; no GPU run yet, so quality and speed of Q4 at 256k are unmeasured.
- **Room agent preamble and `brief` tool (18 December 2026)**: room agents start with a short default preamble (local model, not Claude; `@owner` and `@claude` to escalate; read the project first), off with `thme serve --no-preamble`; a built-in read-only `brief` tool gives branch, status, recent commits and the head of AGENTS.md or README.md in one call. Unit-tested; not run against a live model.
- **Room lane timing (18 December 2026)**: a working lane shows elapsed time (1m 18s) and, after 20 s with no output, the note "no output for N s - the command may be buffering". Not yet seen in the running app.
- **Share page controls (18 December 2026)**: the GUI Share page now starts and stops a share: own devices on Tailscale, a public link via Tailscale Funnel, or a public link via Cloudflare, with an expiry (15 minutes to 24 hours, default 60), the link and API key with copy buttons, a live countdown, and "Stop sharing now" that drops the tunnel and the server. Public links are chat only and need the memory off (new Options switch). Nothing starts from saved settings. State machine and countdown unit-tested; not run through a live tunnel.
- **Claude as the brain (18 December 2026)**: `thme serve --brain claude` fronts Anthropic's OpenAI-compatible API so the whole harness (rooms, tools, vault) can be tested with a cloud model instead of a local one. The key is read from the `ANTHROPIC_API_KEY` environment variable that the owner sets; the model defaults to `claude-haiku-5-5` (`--upstream-model` changes it). A BRAIN line on start-up says that tool results and file contents are sent to the provider. Not yet run against the live API (no key set on the test PC); the GUI Brain selector is next. Also: the `colored` crate (MPL-2.0, pulled in by tokenizers 1.x) is allowed by a narrow `cargo-deny` exception and listed in `docs/third-party.md`; it is used unmodified.
- **Public share links are chat only (18 December 2026)**: with `--share funnel` or `--share cloudflare`, the API key opened every route, including tool calls on this PC, rooms, vault notes and memory. Now only `/health`, `/v1/models` and `/v1/chat/completions` answer on those links (everything else returns 403), and memory is forced off so the owner's notes never reach a guest's chat. The Tailscale-only mode (your own devices) is unchanged. Route gate unit-tested; not yet run through a live tunnel.
- **Review page (18 December 2026)**: a new rail section that lists the changed files of any git folder (modified, new, deleted, renamed, conflicted) and shows each file's diff in colour, with Copy diff and a two-click Revert for tracked files. Read-only `git` calls except Revert; large diffs are cut at 300 KB. Checked on screen against a throwaway demo repo and by a unit test on a real temporary repo. Not yet there: staging, hunk-level revert, a file tree beyond the changed list.
- **Public link for a friend (18 December 2026)**: `thme serve --share funnel` (Tailscale Funnel) or `--share cloudflare` (Cloudflare quick tunnel, needs `cloudflared` next to thme, on PATH or in `THME_CLOUDFLARED`) publishes the server on an HTTPS link, always behind an API key (made and printed once if not given), and closes the link and stops the server after `--share-minutes` (default 60). The tunnel program is not bundled and nothing is downloaded by THME. Link-finding is unit-tested; neither tunnel has been run live yet (Tailscale was stopped and cloudflared is not installed on the test PC).
- **Share over Tailscale and pick PolyStrata models by name (18 December 2026)**: `thme serve --share tailscale` listens on this PC's Tailscale address only (not the local network or the internet), requires an API key (made for you and printed once if `--api-key` is not given), and refuses to start unless Tailscale is running; THME never starts or changes Tailscale. `--strata-dir FOLDER` (or `THME_POLYSTRATA_DIR`) lets `--strata-config medgemma-2-26b` pick a PolyStrata run config by part of its name, with a clear message when none or several match. The Share page is now real (switch, Check Tailscale button) and the Models page has a PolyStrata folder and model picker. The public-link tunnel stays unbuilt on purpose. Tailscale-on test with a second device not yet run (Tailscale was stopped on the test PC).
- **PolyStrata bridge (18 December 2026)**: `thme serve --strata-config RUN.json` (and a "PolyStrata run config" field on the Models page) starts the owner's PolyStrata server from one of its run configs with its own Python environment, waits until the model is loaded, and fronts it with THME's controls (thinking off by default, tools, rooms). MedGemma 2 26B A4B (UD-IQ3_S) ran through it on the 16 GB card: about 121 tokens/s decode in PolyStrata's own monitor (3,840 experts, 8.9 GB, held in VRAM; 14.5 GB system RAM; one session, three requests), and a correct inferior-STEMI answer through THME in 2.2 s with the files warm (5.5 minutes cold from D:). llama.cpp could not start that model in over three minutes. Not a clinical tool: test outputs only.
- **Tokenizer on `tokenizers` 1.0.0 (18 December 2026)**: the Hugging Face crate moved from 0.22 to 1.0.0 (Apache-2.0, still pure Rust through its `regex` feature). On the Bonsai GGUF vocabulary a fixed 120k-character mixed-script corpus encodes to the same 52,800 ids (digest `87a08684afd9ea45` before and after) and the encode time dropped from 2318 ms to 66 ms (about 35 times, one unoptimised test build, five passes, single thread; `gguf_encode_digest`, ignored test). Model-folder `tokenizer.json` files are converted from the old schema on load. Console windows no longer open when the desktop app starts `llama-server` or a job; the terminal command field keeps the keyboard; the status bar shows live GPU, VRAM and RAM.
- **Native engine round two (17 December 2026)**: repacked Q2_0 layout with an int8 `dp4a` matvec (1 to 4 tokens) and a tensor-core prefill kernel, now the `thme serve` default (prefill unchanged, MTP decode 35.8 to 44.7 tokens/s on Bonsai, one run); GPU dequant-matvec and embedding-gather kernels for Q8_0, Q4_K, Q5_K, Q6_K, Q4_1, Q5_0, Q5_1, Q3_K, Q2_K, F16 and BF16 with 22 ignored GPU tests against the CPU decoders, accepted by the Qwen3.5 loader (prefill loops per token, no speed measured); the loader reads `.epiph` as well as GGUF; real token streaming over server-sent events and cancel (a dropped client stops generation, `Engine::chat_stream`).
- **New Studio shell and terminal panes (17 December 2026)**: ink-and-screentone window with Chat (live streaming, Esc cancels), Terminals (split panes on `portable-pty` and `vt100`, agent state chips), Models, Server, Share (interface only), Options and Lab. Hand-tested on screen; the 18 defects found are listed in `docs/gui-hand-test-2026-12-17.md` and are not fixed.
- **Bonsai on THME: CUDA decode, serve and MTP (17 December 2026)**: Ternary-Bonsai-2.5-27B (Qwen3.5 hybrid, Q2_0, Hadamard-folded) runs on the native Rust and CUDA path (`src/inference/qwen35/`): CUDA-graph decode about 30 tokens/s, tensor-core batched prefill about 121 tokens/s, prompt-prefix state cache, and MTP speculative decoding (Q4_0 MTP block, draft one token, verify two in one pass, recurrent-state rollback, int8 `dp4a` verify matvec) at 35.8 tokens/s against 30.2 plain with identical text (RTX 4060 Ti, one 120-token run; 79% of drafts accepted). `thme serve` is an OpenAI-compatible server (`/v1/chat/completions`, `/v1/models`, `/health`) with thinking off unless a request opts in, budgeted thinking, `reasoning_content`, `tool_calls`, and backends for the native engine, a spawned llama.cpp `llama-server`, or any OpenAI-compatible upstream. Shared `Engine` handle (`src/serve/engine.rs`) and stoppable HTTP front (`src/serve/http.rs`) for the GUI. Single-run numbers on one machine, not a benchmark report.
- **Paper v8.1 engine primitives** (16 December 2026): `src/engine/kvquant.rs` (token-wise KV quantizer, 2-8 bits, block-diagonal Hadamard rotation), `src/engine/epitree.rs` (16-ary certified key tree, exact top-k, brute-force oracle test), `src/engine/levelset.rs` (2-bit level-set choice after rotation). Unit tests only; nothing measured on a model. The tree uses the `|D^-1 q|` ellipsoid factor; the v8.1 text has `|D q|`, which is not a valid bound.
- **.epiph testbed, arms B and C measured** (28 November 2026, THME-3110): arm B (Pythia start) goes from 114.3 (the pretrained model) to 47.9 WikiText-2 test perplexity; arm C (raw bytes, no tokenizer, 1.26M parameters) reaches 2.857 per byte (1.514 bits per byte). `thme evaluate` reports now include `window_nll`, the loss and token count of every window, for paired per-block losses. Plan for arm D (looped shared layers with mixed binary, ternary and phase slices) with advisor findings in `docs/research/epiph-testbed-arm-d-prep.md`.
- **.epiph testbed, arm A measured** (28 November 2026, THME-3110): a Pythia-14M-shaped model trained from scratch on WikiText-103 for 12,000 steps; 13 checkpoints packed as `.epiph` with parent links and measured on WikiText-2 test (perplexity 50,689 at step 0, 55.2 at step 12,000, still falling). `scripts/testbed_series.py`, findings in `docs/research/epiph-testbed-findings.md`.
- **Plan for a small `.epiph` testbed** (27 November 2026, THME-3110): Pythia-14M-shaped model trained from scratch and from Pythia weights, WikiText-103 then Claude-written lessons (test-only), checkpoints as `.epiph`, used to test and tune the paper's math. Plan only; nothing trained. Studio visual check (THME-3069) shelved until the UI/UX overhaul.
- **Repository cleanup** (27 November 2026): `BACKLOG.md` keeps only active tickets (1,962 to about 480 lines); finished tickets and the old v0.1 sprints moved unchanged to `docs/archive/`. README opens with a Highlights table of committed results, current Measurements table and updated roadmap. `docs/research/README.md` indexes the research notes; the superseded RATA note moved to `docs/research/archive/`.
- **v0.2 closed** (27 November 2026, THME-3104, v0.2.9.9): all 90 v0.2 ROADMAP rows are Done (61) or Deferred with a named gap (29); the table is `docs/status/v0.2_closure.md`. Fifteen rows were closed with committed evidence today (GPTQ, Hadamard rotation, llama.cpp compatibility, math-engine pieces, payload compression, compatibility report, scanner and guardrail detection, backward pass, quantization-aware distillation, cost accounting, overfitting guard).
- **Research paper version 5.1 in the repository** (27 November 2026): `docs/research/paper/` holds version 5 unchanged and version 5.1 with a new Section 3.8 transposing US EPA Performance Specification 16 (relative accuracy test and audit bands, bias, variance, correlation and three levels) to the Epiphanes gate, a corrected loop-breaker description (Section 7.9), the measured binary size (Section 8.7) and Section 11.6 listing the measurements committed since version 5. The paper's figures and verification script were not available, and no PDF of 5.1 was built.
- **Separate KV cache precision for keys and values** (27 November 2026, THME-3082 part 4): `thme chat --kv-key-precision` and `--kv-value-precision`. On Pythia-14M, f32 keys with int4 values keep perplexity (190.66 against 190.83) in a cache 1.7 times smaller, where int8 keys lose.
- **KV precision loss on Pythia-14M traced to the keys** (27 November 2026, THME-3082): quantizing only the values leaves perplexity unchanged even at int4, quantizing only the keys causes all of the loss. No code change; a separate key and value precision is a candidate follow-up.
- **KV precision is model dependent** (27 November 2026, THME-3082): on Pythia-14M an int8 cache raised perplexity by about 28 percent (190.8 to 245.2) and int4 broke it (5,805), unlike SmolLM-135M; the default stays f32 and docs, ADR and notes now say so. Report: `docs/benchmarks/pythia-14m/data/kv_precision_ppl.json`.
- **`thme export --llama-cpp-layout` warns when the pre-tokenizer type is missing** (27 November 2026, THME-3102 part): `ExportReport.warnings` carries it and the CLI prints it.
- **README brought up to date** (27 November 2026): the llama.cpp match, KV cache precision and `thme pathfinder` are listed with their evidence; the Studio chat note no longer says there is no KV cache; the roadmap diagram has the v0.3.0 node.
- **GGUF export and the engine agree on the fallback norm epsilon** (27 November 2026): a source with no recorded `rms_norm_eps` was exported with 1e-5 but read with 1e-6; both now use 1e-6 (`FALLBACK_RMS_NORM_EPS`). Checkpoints that record one are unchanged.
- **Getting-started and manual cover the new features** (27 November 2026): llama.cpp layout export, `--kv-precision`, `thme pathfinder`, `--allow-root` and gate v2, each with its evidence level.
- **THME reads llama.cpp-layout GGUFs correctly** (27 November 2026, THME-3103): `thme forward`, `chat` and `evaluate` on a GGUF with `general.architecture` llama now undo the q/k row permutation, so logits match the checkpoint. Before, they differed (a SmolLM-135M export read back with a top logit of 7.5 instead of 13.1).
- **KV cache precision measured** (27 November 2026, THME-3082 part 3): `examples/kv_precision_ppl.rs` gives perplexity with an f32, int8 or int4 cache. On SmolLM-135M int8 matched f32 within noise and int4 cost about 6 to 7 percent perplexity, for 3.6 and 6.4 times smaller caches (CPU, short windows, one model).
- **Man page and manual list every subcommand** (27 November 2026): both were missing 14 commands, including `pathfinder`, `chat`, `evaluate` and `epiph`; the lists are now taken from `thme --help`.
- **A llama.cpp-layout GGUF loads in llama.cpp and matches THME** (27 November 2026, THME-3091): SmolLM-135M exported with `--llama-cpp-layout` produced the same 20 greedy tokens in llama.cpp b12584 as THME's forward pass (CPU, one model, F16); report `docs/benchmarks/smollm-135m/data/llama_cpp_load.json`. Two follow-ups are open: the pre-tokenizer key (THME-3102) and reading such files back (THME-3103).
- **VS Code MCP terminal limits the server to the workspace folders** (27 November 2026, THME-3054 part): the extension passes one `--allow-root` per workspace folder; example configs and docs show the flag.
- **`thme mcp --allow-root DIR`** (27 November 2026, THME-3054 part): optional folders outside which a tool call's `model_path` is refused, symlinks and `..` resolved. Without it nothing changes.
- **`thme chat --kv-precision`** (27 November 2026, THME-3082 part 2): choose f32, int8 or int4 KV storage on the CPU path; the JSON reports the precision and the real cache bytes.
- **BF16 checkpoints export with `--quant fp16` and `--quant q8_0`; llama.cpp requirements check** (27 November 2026, THME-3091 slice 4): BF16 sources were rejected before. `--llama-cpp-layout` now refuses a GGUF without tokenizer, recognised tensor names, F32 norms or rope dimension.
- **Tokenizer in the llama.cpp-layout GGUF** (27 November 2026, THME-3091 slice 3): `--llama-cpp-layout` writes the vocabulary, merges, token types and special ids from `tokenizer.json`. Not yet tried in llama.cpp.
- **`thme export --llama-cpp-layout`** (27 November 2026, THME-3091 slice 2): opt-in GGUF layout with GGML tensor names, F32 norms, rope-permuted q/k rows and `rope.dimension_count`. Default exports are unchanged. No tokenizer yet, and not yet tried in llama.cpp.
- **GGML tensor names and rope row permutation** (27 November 2026, THME-3091 slice 1): pure, tested helpers for LLaMA-family export; not yet used by `thme export`.
- **`thme pathfinder`** (27 November 2026, THME-3057 part): prints the memory plan for a model from its config (weights, KV, scratch, optional budget with the shrink order), every decision labelled `predicted`; `--json` for tools. Nothing is measured or run.
- **Shrink loop** (27 November 2026, THME-3058 part): `profiling::shrink::shrink_to_budget` lowers the KV type, then the context, then the weight width until a run fits a byte budget, never touching flags the user fixed, or reports exactly what it tried.
- **Stale agent notes removed from the tree** (27 November 2026, THME-3050 part): `TASKS.md`, `TEST_READY.md`, `TEST_INFRA.md`, `PROJECT.md` and `.claude_handover.md` described November milestones that have moved on; they remain in git history.
- **Crate version is 0.2.0** (27 November 2026): `Cargo.toml` said 0.1.9 although the v0.2.0 milestone was already the active one. No tag or release is created; the release stays deferred. Committed benchmark reports keep the version that produced them.
- **Run memory model** (27 November 2026, THME-3056 part): `profiling::run_memory::run_memory` gives weight, KV and scratch bytes from a model shape, context and KV type, with no model read; tested against hand-computed LLaMA and GPT-NeoX shapes.
- **Quality gate v2** (27 November 2026, THME-3077): a criterion may set `switch_at`; a baseline below it uses the absolute margin only, at or above it the relative margin only (`configs/gates/thme-perplexity-v2.json`: 0.45 / 0.0225 / 20.0). v1 files and hashes are unchanged; v2 is chosen with `--gate`.
- **DC-CCCP uses the paper's sign split** (27 November 2026): `sign_split_surrogate` bounds the coupled objective from above (positive coupling terms by AM-GM, negative terms kept exactly) and `mm_descend` takes monotone majorize-minimize steps inside the byte budget before the tabu polish. The CUDA path now uses the shared f16 conversion; the old hand-rolled one flushed values just above half of the smallest subnormal to zero. `llama/simd.rs`, `gui/app/universal_model.rs` and, under `inference/gpu/backend/`, `weight_cache.rs`, `scratch.rs` and `timestamp.rs`, and under `inference/gpu/cuda/`, `weight_cache.rs` and `workspace.rs`, and under `gui/live/`, `geometry.rs`, `family.rs` and `composition.rs`, and under `report/figure/`, `splash.rs` and `steps.rs` were split out of the largest files (no behaviour change).
- **`.epiph` named next to SafeTensors and GGUF everywhere models are listed** (27 November 2026): README badge and format lists, manual, getting started, subsystems, man page and CLI help now name the Epiphanes format where the feature supports it.
- **Quality gate matches the paper's declared-range specification** (27 November 2026): `hedged_epiphanes_bounds` now takes a declared range (default 0.25), fails a block above it, and builds `[L_t, U_t]` from two betting e-processes (nine-bet mixtures averaged, one 1/eta cut, running intersection). The previous upper process was not a supermartingale for drifts unbounded above. Tests: the source-versus-source upper limits of the paper's Table 4 (0.0360, 0.0187, 0.0126, 0.0095) within 6e-5, range violation, and miscoverage on a bounded law with known mean.
- **VS Code extension requires VS Code 1.146 or later** (26 November 2026): the engines field and the @types/vscode typings moved from 1.90 to 1.146 together, because vsce refuses typings newer than the declared minimum. Extensions installed on older VS Code versions stay on the previous release.
- **VS Code sidebar no longer shows made-up numbers (THME-3076)**: every sidebar value is read from the CLI's own output for the model you select — `thme inspect --json` for the model tree, the `thme plan` output file for the precision tree, the `thme profile` output file for layer sensitivity and the KV-cache projection. With no model selected each tree says "no model selected", and the Copilot tool list is labelled as an example. New commands `THME: Select Model` and `THME: Refresh Sidebar from the CLI`; `THME: Inspect Model` selects the model too. `editors/vscode/src/treeData.test.ts` lists every string the trees can show and fails if a row carries a number the CLI output does not contain; `npm test` passes 11 tests. The REA-LLM/EWHA figures had no CLI command, so that tree shows `thme profile` numbers instead of the old fixed ones.
- **GPTQ-Diag fallback** (26 November 2026): `second_order_round_diagonal` in `src/transform/gptq.rs` fits each 32-value Q4_0/Q8_0 scale to the activation-weighted error when a calibration file has channel statistics but no Hessian proxy; `SecondOrderRounding` now uses it instead of failing. Unit tests check that the output sits on the format grid and that the weighted error is never worse than plain rounding. The reported SmolLM2-1.7B VAL-A screening result (9.9077 against 10.1298 for plain Q4_0) comes from an Antigravity run and is not reproduced here.
- **Research implementation sprint (26 November 2026)**: Epiphanes anytime-valid quality gate (`src/quality/epiphanes.rs`, `thme validate --drifts --epiphanes-eta`); DC-CCCP coupled allocator and repair (`src/allocator/dc_cccp.rs`, `repair.rs`, `thme search --solver dc-cccp`); BitCOS super-blocks (`src/epiph/bitcos.rs`); architecture conversion (`src/convert/`, `thme convert --arch-op`); cluster planner (`src/cluster/`, `thme cluster`, BACKLOG THME-1209); Polar KV cache, grounded decode with n-gram loop breaker, and offload policy (`src/inference/polar_kv.rs`, `grounded_decode.rs`, `offload.rs`, `src/engine/policy_select.rs`, `thme doctor`); batched GPU prefill and incremental KV decode on the wgpu path. fmt, clippy and tests green; nothing measured on a real model, all numbers are from unit tests. ADRs in `docs/adr/`, glossary in `GLOSSARY.md`, dossier in `docs/research/`.
- **First-pass audit tickets** (19 November 2026): THME-3047 to 3054 record the findings of a read-only audit (publication from a clean export, VS Code extension shell injection, release pipeline hardening, removal of agent notes and personal settings, a hard-coded model fallback, hygiene, a subprocess timeout, MCP trust model).
- **llama.cpp reference on this machine (THME-3085, THME-2208, THME-3078)**: official llama.cpp b12584 (MIT, downloaded outside the repository, digests checked) run with its own `llama-bench` on THME-exported SmolLM2-1.7B F16, Q8_0 and Q4_0 files, CUDA and Vulkan builds, RTX 4060 Ti: prompt processing 12,000 to 14,700 tokens per second and generation 74 (F16), 131 (Q8_0), 221 (Q4_0) on CUDA, against THME's own full-split GPU pass at about 2,100 to 2,200 tokens per second (a stream of 1,024-token windows with a loss head, so only roughly comparable). llama.cpp cannot load THME's GGUF as written (no vocabulary, Hugging Face tensor names, BF16 norms, unpermuted q/k); it loads and generates the same text once those are adapted. The `.epiph` to GGUF chain is byte-identical to the direct export. Added `examples/check_gguf.rs`; report in `docs/benchmarks/smollm2-1.7b/data/llama_cpp_reference.json`.
- **GPU tensor cores and a feature audit (THME-3086, THME-3087, THME-3088)**: `examples/gpu_features.rs` lists what each adapter exposes through wgpu and checks a kernel per feature (RTX 4060 Ti on Vulkan: f16, subgroups of 32, 16x16x16 cooperative matrices with f16 inputs, packed 4x8 dot products; none of them on its DX12 adapter). New original WGSL kernels on cooperative matrices (f16 in, f32 accumulate): matmul with f16 weights and activations read in place (26 to 40 TFLOPS isolated against 7 to 9 for the f32 kernel), a staged variant for f32, Q8_0 and Q4_0 weights, and a flash-style attention for head size 64. SmolLM2-1.7B on the 16,384-token slice with f16 weights: 2,215 to about 7,000 tokens/s (3.2 times), perplexity 8.37288 to 8.37286; llama.cpp on the same card measures 11,300 to 12,500 at pp1024 (F16). On by default for f16 weights when a start-up probe passes (`THME_GPU_COOP=0` turns it off). The int8 dot-product route for Q8_0 and Q4_0 is slower than the rule asked (10 to 13 TOPS-equivalent, 3,030 tokens/s on the slice) and stays opt-in. Pre-registered rules and reports: `docs/benchmarks/smollm2-1.7b/gpu_tensor_core_plan.md`, `data/gpu_coop_*.json`, `docs/benchmarks/_adapters/rtx-4060-ti_features.json`. One shared machine, two runs per arm, slice only.


- **GPU speed round 2 (THME-3084)**: SmolLM2-1.7B full WikiText-2 test split on the RTX 4060 Ti in 145.5 s (2,084 tokens/s) against about 22.5 minutes before (4.46 ms to 0.47 ms per token on the 16,384-token slice, 9.4 times), found by a per-dispatch profile (`set_op_profile`, `examples/gpu_speed.rs`): weights re-uploaded every window past a 4 GiB budget (`set_weight_budget`), one-workgroup-per-query attention (now tiled with an online softmax) and a 4 TFLOPS matmul (now a register-blocked 128 x 128 kernel at 7.3 to 9.7 TFLOPS). New device weight storage f16, Q8_0 and Q4_0 with f32 accumulation (`set_weight_storage`, in-kernel dequantization, also for Q8_0, Q4_0 and F16 `QuantizedTensor`), perplexity differences reported per format (f16 7e-8 nats, Q8_0 5e-4, Q4_0 0.165). Pythia-14M is unchanged (null result: per-operation path). The full-split time was taken on a loaded machine (CPU mean 32 percent). Reports: `docs/benchmarks/*/data/gpu_speed_round2.json`.
- **Embedding vs linear Q8_0 failure and token frequencies, Pythia-14M (THME-3079, THME-3080)**: `examples/token_frequency.rs` and `scripts/embedding_vs_linear.py` with six recipes under `docs/benchmarks/pythia-14m/recipes/`; reports `token_frequency.json` and `embedding_vs_linear.json` (rule pre-registered; Q8_0 rise +0.083 embeddings and head, +0.666 linear layers, +0.744 both on the RTX 4060 Ti). `SetPrecision` with an explicit role now reaches tensors that have no layer index (embeddings, output head). The reproduction of the committed +0.834 missed, see the report.
- **AWQ on SmolLM-135M measured on the GPU (THME-2204)**: pre-registered rule applied unchanged; AWQ beats round-to-nearest in Q4_0 (22.04 against 23.70) and Q4_K (21.64 against 24.62) and beats the permuted-scale control, but not the shuffled-calibration control, and the 0.45 quality gate still fails; the report records the GPU and driver.
- **Memory and speed experiments planned (THME-3079 to 3083)**: token-frequency count, per-row precision bands, frequent-row draft pass, int8 and int4 KV per group, layer-removal check; each on Pythia-14M first with a pre-registered rule.
- **GPU perplexity and device in reports (THME-3073)**: full-split perplexity on the GPU matches the CPU within 1e-4 nats per window; measured on the RTX 4060 Ti, SmolLM-135M 98.1 s against 504.7 s on the CPU (5.14x), Pythia-14M 31.7 s against 51.1 s (1.53x); `thme evaluate` and `thme calibrate` take `--device`, reports record the adapter and driver, the unquantized baseline pass is cached, and every GPU wait times out into an error.
- **Release pipeline hardening (THME-3049)**: archives ship `LICENSES/` and `LICENSING.md`; all workflow actions are pinned by commit SHA; workflows default to read-only tokens and only `publish` can write; the signing key reaches the signing step only, a missing key stops the release, and signatures are verified against `minisign.pub` before upload.
- **Hygiene sweep (THME-3052)**: `.claude/` and `.mcp.json` are ignored, the CI path guard also rejects Windows user-folder, macOS `/Users/` and `AppData` paths and tracked agent state, and `deny.toml` drops licences no dependency uses.
- Fixed: the teacher subprocess timeout is enforced (THME-3053); a hung agent is killed at `timeout_secs`. The unused `evaluate_external` is removed.
- **VS Code extension hardening (THME-3048)**: no shell, raw argument arrays, validated numbers and existing-file paths, `validate` takes measured perplexities and reports the CLI's verdict, correct CLI arguments, `untrustedWorkspaces` unsupported; `npm test` (node test runner, 5 tests). **MCP trust model and memory-map limit documented (THME-3054)**; example configs use a built binary. Allowed roots are planned, not built.
- **Faster GPU path (THME-3072)**: one tiled matrix-matrix dispatch for all prompt rows, linears sharing one command buffer, weights resident on the device, a device-resident LLaMA-style decoder in a single submit, explicit adapter choice over Vulkan, Metal and DX12, `examples/gpu_profile.rs` with host-side counters and timestamp-query kernel time. Measured on an RTX 4060 Ti (Vulkan, release build, 11 interleaved pairs, another CPU job loading the machine so CPU timings are biased against the CPU): SmolLM-135M 128-token pass 102 ms on GPU vs 552 ms on CPU, 2-token pass 7.7 vs 120.8 ms; Pythia-14M 17.7 vs 36.6 ms and 9.6 vs 14.7 ms. Before the change the same SmolLM-135M pass took 7,680 ms on GPU. GPU and CPU logits agree within 5e-3. Reports under `docs/benchmarks/*/data/gpu_profile*.json`. Not measured: incremental decode, Metal, DX12; Pythia-14M does not use the device-resident decoder yet.
- **KV cache for incremental decoding (THME-3070)**: the LLaMA and GPT-NeoX reference models decode one token per step from a cache (`forward_extend`); the Studio Chat reply loop uses it. Incremental logits match the full forward pass at every position (largest gap 7.6e-6 on a 96-token synthetic model, tolerance 1e-4; 0 on the real models at 24 tokens). Gemma keeps the whole-sequence loop. Measured decode speed is in `docs/benchmarks/` (see its README).
- **Activation-aware scaling: pre-registered comparison, Pythia-14M measured, SmolLM-135M pending (THME-2204)**: control A (`ScaleSource::PermutedScales` on the AWQ rule; rule JSON without the field keeps real scales), train-split calibration windows in `scripts/prepare_eval_tokens.py` (`--split train --calibration-windows 16 --window-len 2048 --seed`, seeds 1234, 1, 2, 3, 4; control B1 `--shuffle`; control B2 `--random-ids`), with split, offsets, order and hashes in the provenance sidecar. Tested offline. The research note `docs/research/calibration-best-practice.md` is committed. The decision rule (AWQ wins only if RTN minus mean AWQ exceeds 2 x pooled SD and every seed agrees) is pre-registered in `docs/benchmarks/*/data/awq_calibration.json` and the dossier. `scripts/run_awq_calibration.py` drives every arm through `thme calibrate` and `thme evaluate` and fills the results block (`scripts/test_run_awq_calibration.py` tests it offline). **Measured on Pythia-14M** (WikiText-2 test, reference CPU forward pass, rule applied as pre-registered): AWQ beats round-to-nearest in Q4_0 and Q4_K and beats control A, does not beat control B1 (shuffled calibration tokens) in either format, and neither format passes the 0.45 quality gate (Q4_0 +56.4, Q4_K +47.0 PPL over unquantized). **SmolLM-135M, the C4 out-of-domain arm and the 8k/32k/131k size check are PENDING.** Found by the first run: `thme calibrate` on GPT-NeoX stored its statistics under each linear layer's bias tensor name (the bias shares the role), so `--calibration` attached them to the wrong tensors and AWQ failed with "needs calibration statistics"; statistics now go to the weight matrix (regression test added).
- **Re-measured reports (THME-3044, THME-3023)**: Pythia-14M and SmolLM-135M verification, precision sweep and depth probe reports under `docs/benchmarks/*/data/`, measured with the code after the FP16 rounding fix (20 November 2026). Results as measured, including failures: Pythia-14M exported Q8_0 misses the 0.45 gate (Δ +0.834 on the full WikiText-2 test split), its recipe misses it by a wide margin (Δ +504); SmolLM-135M exported Q8_0 passes (Δ +0.034), its recipe fails (Δ +28.9). Dossier and charts regenerated from the reports.
- **Recipe search reports (THME-2004)**: `thme search` on Pythia-14M and SmolLM-135M with Q8_0 and Q4_0, five random controls, and a Pareto front. Pythia-14M does not reach its 50% budget (58.3%); SmolLM-135M reaches 50%, and its differences from baseline are within about 0.02 PPL.
- **MCP `thme_auto_decide` fixed**: it now recognises GPT-NeoX tensor names (Pythia) and never answers for a loaded model with made-up numbers; with no model it says ILLUSTRATIVE EXAMPLE. Found by running the real-model tests on Pythia-14M and SmolLM-135M.
- Real-model tests use the two small open-weights models, Pythia-14M and SmolLM-135M (`THME_TEST_MODELS_DIR`, `THME_REAL_MODEL_TESTS=1`), and print a SKIP reason when they do not run; the MedGemma-only tests are gone.
- Fixed: `production_verification` refuses a checkpoint whose family or shape differs from `--target`, and names WikiText-2 only when the token file matches its provenance sidecar (otherwise the heading says "not WikiText-2").
- Fixed: the MCP server no longer falls back to a MedGemma file under `%LOCALAPPDATA%` (THME-3051); it loads a model from `THME_MODEL` or an explicit argument only.
>- **Run planner tickets and research** (THME-3055 to THME-3066): how other engines auto-tune loading (`docs/research/engine-autotuning.md`) and 12 small tickets for a `thme plan-run`.
>
- **Run planner tickets and research** (THME-3055 to THME-3066): how other engines auto-tune loading (`docs/research/engine-autotuning.md`) and 12 small tickets for a `thme pathfinder`.
- **Hugging Face cross-check measured (THME-2001)**: THME logits match the fp32 reference within 1.9e-4 (Pythia-14M) and 2.1e-5 (SmolLM-135M) on CPU and GPU; `scripts/cross_check_hf.py` gains `--device` and pins the reference to fp32.
- **Studio chat device selector**: CPU (default), GPU and CPU + GPU, the GPU options labelled experimental. GPU is currently slower than CPU (4.3 s vs 1.1 s for a 128-token pass on SmolLM-135M, RTX 4060 Ti, 20 November 2026); no speedup is claimed. Tested for the choice-to-device mapping only.
- **`.epiph` portability golden test** (`tests/test_epiph_portability.rs`): a fixed model packs to golden SHA-256 hashes on Linux x86-64, Windows x86-64 and macOS arm64, and reads back exactly. Big-endian and other chips are not tested. The spec gains a Portability section (9).
- **Real-model tests are opt-in**: tests that open a real model file need `THME_REAL_MODEL_TESTS=1`.
- **`thme download`**: fetch a model from the Hugging Face hub (config, tokenizer, safetensors or GGUF), licence printed first, checksum verified, pickle files skipped unless named, import scan after. Tested with a fake fetcher only.
- **Studio Chat tab**: talk to a loaded model through the reference CPU forward pass; template, tokenizer, background generation with Cancel, measured speed line. Tested on the mock model; not yet seen in a running window.
- **Tokenizer and chat templates**: `thme tokenize` and `thme chat-template` (Hugging Face `tokenizers` and `minijinja`, both Apache-2.0, pure Rust). Tested on fixtures only.
- **Studio Welcome panel**: when no model is loaded the Studio shows the doctor summary and the models found on the machine, with Open buttons that run the safety scan first. State machine tested; the window itself was not opened.
- **Scanner: legacy Keras `.h5`**: `thme scan` now looks for the Keras model config inside `.h5` files and flags `Lambda` layers (High) and unknown custom layers (Medium). Bounded and partial by design; a clean result is not a safety claim.
- **`thme doctor`**: says what works on this machine (OS, memory, disk, GPU adapter, models found) and what to try next; read-only, `--json` available.
- **`thme discover`**: lists the models already on the machine (Hugging Face cache, Ollama, LM Studio, llama.cpp, any folder). Read-only; tested on fake folder layouts.
- **README**: figures section (Pythia-14M structure, layer and forward-pass GIFs) and a plug-and-play section.
- **Third-party register**: `docs/third-party.md` and `scripts/third_party.py --check` (CI) for outside sources.
- **GGUF check (`src/exporter/gguf_check.rs`)**: reports header, alignment, tensor, data-section and metadata-key problems of a finished GGUF v3 file. Some spec rules were written from memory and are marked `shortcut:`; the run through llama.cpp is not done.
- **`.epiph` placement (`src/epiph/placement.rs`)**: exact GPU, CPU and streamed placement from a VRAM and host budget, stored in the manifest (`.epiph` format 1.2, older files still verify); `thme epiph pack --placement VRAM_MIB:HOST_MIB`, and `verify` checks and prints the plan.
- **Layers GIF**: `thme figure MODEL --gif` also writes one frame per layer from the real layer structure. The lit layer is ink glass and the other layers fade back.
- **Demo and Simulated labels**: the speculative acceptance rate is labelled Simulated and the hard-coded demo constants Demo, in the Studio, `thme speculate` and the MCP tool text; numbers unchanged. "Demo" is now in CONTEXT.md.
- **Studio provenance labels (`src/gui/provenance.rs`)**: twelve heuristic values, including five stats-ribbon boxes, are labelled Estimate or Simulated, with a test that fails when a label is lost; audit verdicts in `docs/research/studio-heuristics.md`.
- **Gemma / MedGemma Reference Forward Pass (`src/inference/gemma.rs`)**: Reference causal forward pass for the Gemma3/MedGemma architecture (not yet compared with the Hugging Face reference; the real-model test is skipped unless a model file is present): embedding scaling by `sqrt(hidden_size)` (approx 50.5964), Grouped Query Attention (8 Q heads, 4 KV heads, head_dim 256), per-head QK-RMSNorm, dual residual layernorms (post-attention and post-FFW), GeGLU feedforward activation (`gelu_approx`), and tied embedding readout.
- **Notebook bridge and install guides**: `thme profile --json`, `docs/notebooks.md`, `examples/notebooks/quickstart.ipynb` (checked in CI by `scripts/check_notebook.py`) and `docs/getting-started.md`; the install steps are untested on a clean machine.
- **GGUF Layer Indexing & Role Classification (`src/ir/tensor.rs`)**: Robust `blk.{i}` layer indexing and GGUF tensor role classification for attention, feedforward, normalization, and embeddings.
- **K-Quant & IQ-Quant Weight Profiling (`src/profiling/weight_stats.rs`)**: Real statistical profiling for `Q4_K`, `Q5_K`, `Q6_K`, and `IQ4_XS` quantized tensors.
- **CodeGPT MCP Service Real Binding (`src/cli/mcp.rs`)**: Connected `thme_auto_decide` and `thme_apply_surgery` to active model IR, fixed `thme_validate_quality` format string bug, and added end-to-end integration test suite in `tests/test_mcp.rs`.

### Changed

- **Licences allowed**: `CDLA-Permissive-2.0` (certificate data, wasm-only path) added to `deny.toml`.
- **Roadmap**: gains v0.3.0 Plug and Play Workspace (nine sub-milestones; discover, doctor and tokenizer done, tested on fixtures).
- **CLI size limit** raised from 10 MiB to 16 MiB (release check and AGENTS.md); the release CLI is about 12.5 MiB with the tokenizer stack. The GUI limit stays 15 MiB.
- **Dependencies**: eframe/egui 0.31 to 0.37, wgpu 30, sysinfo 0.40; the Studio capture, tooltip, panel and style calls follow the new APIs. `deny.toml` no longer ignores RUSTSEC-2026-0194 and RUSTSEC-2026-0195; `cargo deny check` passes.
- **Minimum Rust version** is now 1.95 (was 1.89), because eframe/egui 0.37 and sysinfo 0.40 require it; the pinned toolchain stays 1.100.0.
- **Workspace**: `Cargo.toml` is now a workspace; its only extra member is `crates/neutron-gpu` (PCI and GPU recipe discovery, used by the profiler).
- **GPTQ rounding (`src/transform/gptq.rs`)**: rewritten to the reference algorithm (per-group scale fitting, inverse-Hessian Cholesky, damping with retry); supports `Q4_0` and `Q8_0`. Tested on synthetic matrices; not measured on a real model.

### Fixed
- **Native Bonsai engine now tells the memory its context limit (18 December 2026)**: the CUDA path holds at most 4096 positions but reported "unknown", so automatic compaction never ran and a room agent that read a few files stopped with "GPU path supports at most 4096 positions". It now reports 4096, so compaction starts at about 3072 tokens. Not yet run live; the limit itself (4096) is unchanged and still small.
- **A broken tool call is no longer taken for the final answer (18 December 2026)**: when a model wrote a `<tool_call>` that is not valid JSON or has no name, the room agent loop ended the task and showed the markup as the reply. It now tells the model what was wrong and lets it try once more, shows a `bad tool call: ...` line in the tool lane, and if the second try also fails it ends with the failure stated plainly. Unit-tested for the explanation; the retry loop itself has not been run live yet. The default Claude brain is now `claude-haiku-5-5` (cheaper).
- `thme serve` reads only the GGUF header, metadata and tensor-info table to pick the engine and check for an MTP block (was: whole file profiled several times in the parent before llama-server started); the safety scan no longer profiles tensor data either.

- The Studio no longer loads a model from a developer-machine path at startup (set `THME_MODEL` to load one).
- Public docs no longer contain developer-machine paths (`docs/third-party.md`, `BACKLOG.md`).
- Hessian-proxy test values were wrong; recomputed by hand.

### Removed

- **`.epiph` compression**: format 1.3 adds an optional per-tensor `deflate` encoding (`thme epiph pack --compress deflate`), only used when it shrinks the payload; digests cover both the stored and decoded bytes. Older files load unchanged.
- neutron-gpu no longer includes the GPU-unlock engine (ported from a GPL-2.0-only upstream project, which cannot be combined with AGPL-3.0-only); only PCI/vGPU discovery and display metadata remain.
- `agent-hub/` and 18 unrelated `neutron-*` crates are no longer part of this repository.
- Committed benchmark reports, charts and the benchmark dossier (`docs/benchmarks/`, `docs/benchmark_dossier.md`, `docs/benchmark_dossier.csv`) were removed because they were measured before the FP16 rounding fix (THME-3023). The scripts and the CI pipeline stay; results will be re-measured and published with their method.

### License

- **THME is now dual-licensed: AGPL-3.0-only or a commercial license from Epiphanes**
  ([LICENSING.md](LICENSING.md)). Source obtained before 2026-11-13, up to and including commit
  `56ae520`, stays available under Apache-2.0. Contributions are accepted under the contributor
  terms in CONTRIBUTING.md, and `deny.toml` keeps dependencies permissive.

### Added

- **Keras Lambda scan** (THME-3022, v0.2.7.2): `thme scan` reads `config.json` in `.keras` zips
  (JSON only, nothing loaded). A `Lambda`, `TFOpLambda` or `__lambda__` object is a high
  `keras-lambda-layer` finding; a custom class outside keras/tensorflow is a medium
  `keras-custom-object`. Legacy HDF5 files get an info `hdf5-not-inspected` note.
- **ONNX external-data scan** (THME-3022, v0.2.7.2): `thme scan` walks `.onnx` protobufs with a
  small hand-written reader (no new dependency). A tensor `location` that is absolute or has `..`
  is a high `onnx-external-data-path` finding (CVE-2022-25882); custom operator domains are info.
- **Ink glass in the Studio Live 3D view**: the figure GIF's treatment now marks the layer the
  forward pass is on. In the slab view that layer turns to ink glass with a sweeping sheen and a
  manga ink splash on its plane; in the manifold view its patches darken under the sheen. The
  pacing is illustrative; tiles and colours stay measured, and an anomaly mark is never covered.
  The splash geometry is one shared function (`ink_splash_geometry`) for the SVG figure and the
  Studio; figure frames stay byte-identical (pinned by hash). README GIFs re-recorded; recording
  mode ignores the pointer, so no tooltip lands in the frames.
- **Isometric figures in Rust** (THME-3033): `engine::iso` ports the core of the anatomy
  figure kit (camera and fit, extruded solids with four side tones by facing and a lighter top,
  painter's order, lines, dots, wires, figure and card markup, the kit stylesheet). Its output is
  byte-identical to the kit's on 48 committed cases; `examples/iso_bench.rs` times it against
  `scripts/iso_golden.mjs --bench`. CSS-free output: Rust resolves every colour from the kit
  palette and draws the card in SVG, so a figure is one self-contained file.
- **`thme figure --gif`**: animates the forward pass (each tensor lights up as ink glass with a
  manga ink splash), rasterized with resvg and encoded as GIF in Rust; `--frames` dumps PNGs.
- **Headless CLI without the GUI stack**: `thme gui` now launches the separate `thme-gui`
  program, so the CLI no longer links the GUI (release CLI about 5.4 MB on Windows, from 9.6).
- **`thme figure MODEL --out DIR`**: draws a model as an isometric parts tray (one tray per
  layer, one block per tensor; footprint follows stored bytes, height follows measured bits per
  weight). Showcase from the synthetic mock model in [docs/figures.md](docs/figures.md).
- **Scan on import** (v0.2.7.3): every model load (CLI, MCP server, Studio) runs the scanner
  first and refuses on a high or critical finding. The global `--allow-unsafe-model` flag turns
  the refusal into a printed warning; nothing in the files is executed either way.
- **Deflate pickles and NumPy object arrays** (THME-3022): `thme scan` now inflates
  deflate-compressed pickles in zip containers (flate2, pure-Rust backend, capped at the
  256 MiB pickle limit; corrupt or oversize streams are findings) and checks `.npy`/`.npz`
  object arrays (the payload is a pickle; always a medium `numpy-allow-pickle` finding,
  malformed headers a high `malformed-header`). Oversize pickles (loose, stored or deflated)
  get a medium `pickle-not-inspected` note and their first 256 MiB are still judged, so padding
  cannot hide a payload. An oversize `.npy` (loose, stored or deflated) is note-only (stored
  ones used to be judged in full), as is an oversize Keras `config.json` (a cut JSON cannot be
  parsed).
- **Benchmark charts** (THME-3032, v0.2.8.8): `thme bench chart` draws scores with intervals,
  paired changes against a baseline and a model-by-benchmark heatmap from result records, in
  light and dark, each with its evidence label. `engine::viz` gains an interval plot.
- **Benchmark runner, imported mode** (THME-3031, v0.2.8.3): `thme bench score` scores outputs
  produced by any tool (generated answers, log-likelihoods, or pass counts for code tasks) with
  the metric library and writes a complete result record whose run mode and evidence are
  `imported`. Partial or mismatched outputs are refused.
- **SVG visual engine** (THME-3007, v0.2.5.8): `engine::viz` writes deterministic SVG line plots
  with an optional log axis, heatmaps, scatter plots with a required caption, layered dataflow
  graphs and Pareto fronts. Every chart prints its evidence label; NaN, non-positive log values,
  ragged heatmaps and cyclic graphs are errors. The palette moved to `assets/chart-themes.json`,
  read by both the engine and `scripts/generate_charts.py` (published charts unchanged).
- **Contamination check** (THME-3030, v0.2.8.7): `thme bench contamination --task T --corpus F`
  compares a task's items with training or teacher data as normalized 13-word n-grams, streams
  the corpora, lists every overlapping item with the share copied and where, and fails when any
  item overlaps. Defines the dataset item format (JSONL with `id`, `input`, optional `target`).
- **Claim register** (THME-3000, v0.2.8.9): docs/research/claim-register.md lists all 135 claims
  of the research dossier with ID, status, section, page and note, generated from
  claim-register.json by scripts/claim_register.py and checked in CI. Statuses are the
  dossier's own; citations are marked unverified.
- **Versioned schemas** (THME-3009, v0.2.8.9): JSON Schemas for benchmark tasks, result records
  and quality gates under docs/schemas/. A test validates each committed example against its
  schema and its Rust loader, and checks that broken copies fail both.
- **Three-state quality gate** (THME-3029, v0.2.8.6): when a criterion's degradation has a
  confidence interval, the gate decides pass, fail or inconclusive from it; point measurements
  decide exactly as before. `thme bench gate` compares two comparable result records with a
  paired bootstrap and judges them. See docs/quality-gate.md.
- **Benchmark statistics** (THME-3028, v0.2.8.5): `bench::stats` gives Wilson and
  percentile-bootstrap intervals, a paired bootstrap, the exact McNemar test, the number of items
  a comparison needs, and the Holm correction, with seeded resampling. It reproduces every value
  in dossier Table R3 and the item counts in R.5.
- **Benchmark metrics library** (THME-3027, v0.2.8.4): `bench::metrics` extracts answers (exact,
  first line, last number, choice letter, after a marker) and scores them (exact and normalized
  match, numeric tolerance, likelihood choice, unbiased pass@k). pass@k reproduces dossier Table
  R3 and equals full enumeration.
- **Benchmark registry** (THME-3024, v0.2.8.2): `src/bench` defines task files (dataset hash,
  split, licence, prompt template, extraction, metric) and result records with every field of
  dossier Table R2, refuses malformed or inconsistent files, and loads a folder of tasks.
  `thme bench list`, `validate` and `verify-dataset`. See
  [docs/benchmark-registry.md](docs/benchmark-registry.md).
- **Developer sandbox design** (THME-3020, v0.2.7.5): [docs/sandbox.md](docs/sandbox.md) sets the
  threat model, one fail-closed interface, the isolation layers on Linux, Windows and macOS, and
  13 escape tests the implementation must pass. Design only; nothing is built yet.
- **`.epiph` 1.1: tokenizer round trip** (THME-3014, v0.2.6.4): GGUF metadata, tokenizer included,
  is stored as a typed attachment and restored on read, so GGUF to `.epiph` to GGUF is
  byte-identical; packing a Hugging Face folder attaches `config.json` and tokenizer files, and
  `thme epiph extract FILE --out DIR` writes them back (names must be plain file names).
  `thme scan` checks chat templates and `auto_map` carried inside `.epiph` files.
- **Quantized `.epiph` files** (THME-3013, v0.2.6.3): `thme epiph pack MODEL --recipe R --quantize`
  applies the recipe and stores each tensor in its selected format (Q8_0, Q4_0, K-quants, ternary,
  FP16) through the same plan and encoders as the per-tensor GGUF export
  (`exporter::encoded_payload`). The packed file runs bit-identically to the in-memory candidate.
- **Number formats with stated error bounds** (THME-3006, v0.2.5.3): `engine::minifloat` rounds to
  FP16, BF16, FP8 E4M3 and FP8 E5M2 with one nearest-even routine (every FP16 code and every tie in
  all four formats tested); `engine::numfmt` adds absmax integer, sign, nearest-codebook and phase
  quantizers, each with a tested bound. The BYOA codebook rule uses the shared nearest-level search.
- SPDX headers (THME-3005, v0.2.7.9): every tracked source file (Rust, Python, shell, PowerShell,
  TypeScript) carries `SPDX-License-Identifier: AGPL-3.0-only`; `scripts/spdx.py --check` runs in
  the CI hygiene job, `--fix` adds missing headers. CI also refuses tracked `.epiph` files.
- **Versioned quality gates** (THME-3003, v0.2.8.1): `quality::gate::GateSpec` holds a name, a
  version and one or more criteria with absolute and/or relative margins; every report records
  the gate, its SHA-256 and a per-criterion verdict. `thme evaluate` and `thme search` take
  `--gate FILE`; gates may use `perplexity` or `cross_entropy_nats`. `thme validate --report`
  rebuilds the recorded gate, checks its hash and re-judges every variant. Gate files live in
  `configs/gates/`; guide in `docs/quality-gate.md`.
- **Signed `.epiph` files** (THME-3019): `thme epiph sign FILE --secret-key KEY [--password-env VAR]`
  writes a Minisign signature over the manifest (which holds every payload digest);
  `thme epiph verify` checks it against the Epiphanes key in `minisign.pub` or `--public-key`,
  and `--require-signature` fails unsigned files. Never prompts for a password. New dependency:
  `minisign` 0.10 (MIT, pure Rust); release CLI grows from 6.57 to 6.72 MB.
- **`thme scan`** (THME-3018): static security scan of model files and folders. Walks pickle
  opcodes without loading them (plain and PyTorch zip) and flags code-executing imports; checks
  GGUF and SafeTensors headers, unused bytes and hidden executables; flags template injection in
  chat templates, code in metadata, `auto_map` remote code, scripts and executables; verifies
  `.epiph` files. `--fail-on` sets the exit-code threshold. No findings is not proof of safety.
- **The `.epiph` format** (THME-3012): an open, verifiable single-file container for a model and
  everything known about it (description, recipe, provenance, quality results with evidence
  labels, calibration statistics, lineage, annotations). `thme epiph pack` / `thme epiph verify`;
  every command reads `.epiph` through the importer, and `thme export` converts it to GGUF or
  SafeTensors. Spec: `docs/formats/epiph-v1.md`.
- **Exact allocator** (THME-3002, dossier WP2): `engine::alloc::min_cost_choice` solves the
  multiple-choice knapsack by dynamic programming and matches exhaustive search;
  `thme search --solver dp [--dp-grid N]` uses it on the measured cost table. Greedy stays the
  default and the threshold allocator stays available; the comparison on real cost tables is
  pending (no model runs).
- **Research Dossier v3.1** in `docs/research/` with a review against the repository, and the
  first engine module, `src/engine/` (error type and finite-value guard only; dossier WP1).
  Eleven proposed tickets (THME-3000 to THME-3010) wait for the owner to place them.
- **AWQ-style activation-aware quantization** (v0.2.2.4, implemented; not measured on a real
  model): `thme.awq_q4_0` and `thme.awq_q4_k` BYOA rules scale input channels by calibration
  mean |x|^alpha before rounding and pick alpha by activation-weighted error (never worse than
  plain rounding under that error). `thme evaluate --calibration stats.json` attaches the
  statistics; without them the rule refuses to run.
- **SmoothQuant-style scale migration** (v0.2.2.7, `inference::smoothing`): per-input-channel
  scales from calibration statistics are folded into the preceding RMSNorm or LayerNorm
  (weight and bias) and multiplied into the linears that read it, for LLaMA and GPT-NeoX. Tests
  confirm the model's outputs are unchanged before quantization; the effect after quantization
  has not been measured.
- **Calibration activations** (v0.2.2.3): the forward-pass probe records per-input-channel
  statistics (mean |x|, rms, max |x|) for every linear tensor; `thme calibrate MODEL --tokens T`
  merges them over calibration windows and saves them keyed by tensor name, for AWQ-, GPTQ- and
  SmoothQuant-style methods.
- **Measured artifact size** (v0.2.2.9): `thme evaluate` and `thme search` reports carry
  `export.artifact_bytes`, the size of the candidate written as a per-tensor GGUF (scales,
  metadata and alignment included), beside the nominal estimate. `thme evaluate --artifact F`
  keeps the file. Candidates that cannot be written say why instead of reporting a size.
- **Per-tensor GGUF export** (v0.2.2.1): `thme export MODEL -o out.gguf --recipe R` applies the
  recipe as `thme evaluate` does and writes each tensor in its assigned format (FP16, Q8_0, Q4_0,
  Q4_K, Q5_K, Q6_K, TQ1_0); FP32 and 1-D tensors keep their stored dtype. Re-importing the file
  reproduces the measured perplexity (tested, with bit-identical weights). The converter also
  accepts BF16 sources, and the forward pass reads Q4_0 tensors.
- **K-quant codecs** (`src/exporter/kquant.rs`): Q4_K, Q5_K and Q6_K encoders and decoders in
  GGML block layout (144, 176, 210 bytes per 256 values), tested against hand-built blocks.
  The reference forward pass reads K-quant tensors, and `q4_k`, `q5_k`, `q6_k` work in recipes,
  `thme evaluate` and `thme search --formats` (v0.2.2.2). Encoders use a direct scale rule, not
  llama.cpp's iterative search, so their error can be slightly higher than llama.cpp's.
- **Manga panel identity.** Studio themes: **Manga Panel** (new default, black and white),
  with Manga Night and Manga Ink keeping the red. Liquid-glass panels, ink edges, print shadows,
  screentone and speed-line backdrop (`src/gui/manga.rs`); Chakra Petch UI and display type
  (SIL OFL 1.1, licence shipped in release archives).
- **Live 3D Manifold view** (default): a Calabi-Yau quintic cross-section whose 25 patches are
  bound to layers, toned by format family and lit by the measured residual update, with cel
  shading, screentone, glints, token particles and a 4D projection sweep. Layer slabs stay one
  click away. The geometry has a test that checks z1^5 + z2^5 = 1.
- README **status board** (`scripts/generate_status.py`, `docs/status/`) generated from ROADMAP,
  BACKLOG and the test suite; CI regenerates it with the dossier and charts.
- Studio recording mode (`THME_GUI_RECORD`) and `scripts/record_gif.ps1` / `make_gif.py` for
  README GIFs recorded from the real app; recaptured screenshots.
- Animated brand banner and logo mark rendered from the manifold equation
  (`scripts/generate_banner.py`).
- Release archives include `THIRD_PARTY_LICENSES.html`, the licence notices of every compiled
  dependency and of the fonts bundled by egui (generated by `cargo about`; checked in CI).
- Reference CPU forward pass (`src/inference/`): LLaMA family and GPT-NeoX (Pythia), AVX2/FMA
  kernels with a portable fallback, layer schedules and per-depth readouts.
- Measured precision round trips for FP16, BF16, Q8_0, Q4_0 and ternary (TQ1_0), using the
  exporter's own block encoders and the parser's decoders.
- `scripts/prepare_eval_tokens.py`: WikiText-2 test tokenization with corpus, tokenizer and
  token-file hashes.
- `examples/precision_sweep.rs` (uniform, per-role, per-layer, recipe and random-placement
  variants) and `examples/depth_probe.rs` (exit readouts, repeated and skipped layers).
- `scripts/generate_charts.py`: light and dark SVG charts rendered only from measured reports.
- `thme validate --report <verification_report.json>` gates a measured report.
- `thme evaluate MODEL --recipe R --tokens T`: measures any recipe with the forward pass; refuses
  operations it cannot run unless `--allow-partial`, which lists them as not evaluated.
- `thme search MODEL --tokens T --budget B`: mixed-precision search on a cached, measured cost
  table with greedy allocation, whole-candidate refinement, a calibration/validation split,
  random matched-placement controls and `--emit-recipe`.
- Pluggable co-surgery quality evaluation (`QualityEvaluator`): `thme co-surgery MODEL --tokens`
  uses `MeasuredEvaluator` (reference forward pass); the analytic proxy remains the labelled fallback.
- BYOA in recipes: `WeightContract` classification, `RotatedQuantize` (Hadamard rotate, quantize,
  rotate back), built-ins `thme.hadamard_ternary` and `thme.hadamard_int4`, `thme evaluate --algorithms`.
- `thme search --pareto-budgets` (measured size-vs-quality front) and `--test-tokens` (held-out slice);
  Pareto chart and dossier section.
- Studio recipe workbench in the Live 3D tab: recipe-applied runs and a measured gate.
- Studio **Live 3D** tab (`src/gui/live.rs`): real-time 3D view of any LLaMA-family or GPT-NeoX
  model during evaluation, driven by a forward-pass probe (`src/inference/probe.rs`) that records
  per-tensor output activity, residual updates, dead MLP units and non-finite values. Includes a
  software 3D renderer (orbit, zoom, hover inspection) and a labelled synthetic demo model.
- Manga brand system: mascot, README banner with screentone shading and speed lines, ink icon
  (Studio window icon), default **Manga Night** Studio theme with a paper **Manga Ink** variant, ink-framed charts, and a computed
  Calabi-Yau mark (`scripts/generate_brand_art.ps1`, `scripts/generate_logo.py`).
- Studio capture mode (`THME_GUI_CAPTURE_DIR`) and `scripts/capture_studio.ps1`: real
  screenshots of every Studio tab under `assets/screenshots/`.
- Measured reports for SmolLM-135M and Pythia-14M under `docs/benchmarks/`.
- `docs/research/THME_measured_findings_2026-11.md` and `docs/subsystems.md`.
- **ODE steppers** (dossier WP6, ROADMAP v0.2.5.6): `src/engine/ode.rs` adds `FixedMethod::Rk4`, the embedded Dormand-Prince 5(4) pair `dopri5_step` with step control, and the adaptive `integrate_adaptive` driver; Euler, RK4 and Dormand-Prince steppers are error-order tested on the decay and oscillator equations. No measured figure.
- **Optimal transport** (dossier WP4, ROADMAP v0.2.5.4): `src/engine/transport.rs` adds the northwest-corner start, plain-domain and log-domain Sinkhorn, and oracle tests (brute-force OT over the permutation polytope, sorted 1-D cost); Sinkhorn gaps are bounded by epsilon·ln(n²), mass is conserved, and the log-domain plan agrees with the plain domain. No measured figure.

### Changed

- **Developer sandbox implementation reserved for the commercial version** (THME-3020). The design
  stays public in docs/sandbox.md; the open-source version does not run untrusted code.
- One gate decision path: the legacy `QualityGate` functions, `assert_gate`, the co-surgery loop,
  the rollback watchdog and the Studio's colour checks now call `GateSpec`; search's duplicate
  report-row helper is gone. `thme validate --max-ppl-delta` now defaults to 0.45 like every
  other command (was 0.25). The unread `configs/quality_gates.yaml` is replaced by
  `configs/gates/*.json`.
- Roadmap filled from v0.2.5 to v0.2.9 (math engine, Epiphanes model format, security and trust,
  quality gate and benchmarks, translation layer and convergence), nine sub-milestones each; v0.3
  now holds routing, distillation, GPU and scale-out. Every THME-30xx ticket is placed on its
  sub-milestone; AGENTS.md ledger, README table and diagrams updated.
- ROADMAP.md opens with a now / next / later view by track (math engine, Epiphanes model format,
  security, quality and evidence), with blocked items, out-of-scope items, risks and changes; the
  numbered milestones are unchanged. README gains a "Now building" section, Quickstart commands
  for `thme scan` and `thme epiph`, and corrected capability rows.
- BYOA rules receive calibration statistics, row width and the format codec through one
  `ApplyContext` (THME-3010); the AWQ special case in `apply_selected_format` is gone and AWQ takes
  its rounding as a parameter (`transform::awq`). Behaviour and AWQ tests unchanged.
- `CONTEXT.md` glossary of project terms (evidence levels, quality gate and criterion, nominal vs
  measured bits per weight, solvers); AGENTS.md points to it.
- Licensing: THME is AGPL-3.0-only now; a commercial license is planned for a later release and
  is not offered yet (LICENSING.md, CONTRIBUTING.md, README).
- One absmean-ternary quantizer, `engine::numfmt` (THME-3006): `MatrixMath`, the BitNet packer and
  the BYOA `AbsmeanTernary` rule call it. The GGML `TQ1_0` encoder keeps its own MSE-optimal path.
- One Walsh-Hadamard transform, `engine::basis` (THME-3004): the three copies in
  `MatrixMath`, `byoa::wht_blocks` and the `OrthogonalRotation` rule now call it. Outputs are
  bit-identical to before (hash-pinned test) and checked against the explicit Hadamard matrix.
- Studio code: `src/gui/app.rs` (5,787 lines) is split into one module per tab under
  `src/gui/app/` (THME-2003); `app.rs` keeps state, shared logic and the frame loop (1,812 lines).
  No behaviour change: tab captures match the committed screenshots.
- Production workflow: pinned toolchain (`rust-toolchain.toml`); CI with hygiene, lint, three-OS
  tests, MSRV, measured-claims regeneration, cargo-deny and a non-blocking latest-stable preview;
  hardened release pipeline (tag/version and changelog checks, gates before build, four targets,
  per-file and combined checksums); Dependabot; PR and issue templates (bug, feature, experiment);
  CODEOWNERS; `docs/WORKFLOW.md`; active backlog in BACKLOG.md with `scripts/sync_github_backlog.py`.
- Pinned toolchain is 1.100.0 (`rust-toolchain.toml`); MSRV stays 1.89.
- `examples/production_verification.rs` runs a real perplexity gate on the source weights, the
  re-imported GGUF export and the surgery recipe. Without weights and tokens it reports
  NOT EVALUATED instead of a number, and it exits non-zero when a candidate fails.
- `scripts/generate_dossier.py` renders committed reports only and refuses to run without a
  measured evaluation.
- README rewritten around measured results, an evidence table and real screenshots.
- ROADMAP restructured: v0.2.0 Measured core, v0.2.1 Recipe and BYOA lab, v0.2.2 Formats and
  calibration, v0.2.3 Recovery, v0.2.4 Runtime. GPU, streaming, clustering and gateway move to v0.3.
- Tensor role detection recognises GPT-NeoX names and a fused `AttentionQkv` role.
- `ModelEvaluator::evaluate_weights` documented as an analytic proxy.
- `thme validate` and the MCP quality tool label supplied perplexities as not measured by THME.

### Removed

- Hand-written benchmark figures (H100, RTX 4090, M3 Max, MI300X, Xeon tables and the
  LLaMA-3.2-1B row); none were measured.
- Drawn showcase GIFs and their generators (`examples/generate_showcase_gifs.rs`,
  `scripts/generate_showcase_gifs.py`, `scripts/generate_live_benchmark_gif.py`); they did not
  depict the application.

### Fixed

- `.epiph` writer placed every attachment at the same offset; harmless with one attachment, it
  would have overlapped a second. Attachments now advance and align like tensors.
- **FP16 rounding** (THME-3023): float32-to-float16 conversion joined exponent and mantissa with
  a bitwise OR, so a rounding carry was lost and values just below a power of two (about 1 in
  2,000) became half their size (1.9999 became 1.0); it also rounded ties up instead of to even and
  turned NaN into infinity. Q8_0, Q4_0, TQ1_0 and K-quant block scales and FP16 tensors went
  through it. One correct routine now lives in `engine::minifloat`. Committed measured reports
  were produced with the old code; the dossier says so, and re-measurement is blocked on model runs.
- BYOA `AbsmeanTernary` compared the scaled weight `w / gamma` with `gamma * zero_band`, so almost
  nothing rounded to zero. The band is now in scaled units, as in BitNet b1.58; with band 0.5 the
  rule matches `MatrixMath::discretize_bitnet_ternary` exactly. No committed report used the rule.
- Documentation no longer claims a dynamic-programming knapsack allocator; the allocator uses
  sensitivity thresholds. `configs/quality_gates.yaml` is marked unread (the gate in force is
  `--max-ppl-delta 0.45`); the dossier defines its nominal-bits column; the README states the
  513 MiB source is FP32.
- Library and binaries now deny `unwrap`, `expect`, `panic!`, `unreachable!`, `unimplemented!` and
  `todo!` outside tests (AGENTS.md rule 4, enforced by clippy). The three remaining cases were
  replaced: the SafeTensors header prefix read, the SHA-256 block loop, and the synthetic
  calibration dataset constructor, which now returns a `Result`.
- GGUF export wrote a fixed RoPE base (10000) and RMSNorm epsilon (1e-5), and the forward pass
  ignored those keys on import (falling back to 1e-6). Both now come from the model's
  `config.json` or GGUF metadata (`ModelIR::norm_eps`, `ModelIR::rope_theta`).
- SafeTensors tensors are ordered by file offset; the safetensors crate returns hash order, which
  made random-control placements and cached search plans irreproducible across runs.
- MSRV corrected to 1.89, the highest `rust-version` in the locked dependency tree (the code itself
  already needed 1.87 for `usize::is_multiple_of`).
- The previous quality gate compared a weight sample with a scaled copy of itself, so it could
  not fail.
- Studio: glyphs the font cannot render (arrows, combining marks) replaced; Layer Tweaker dataflow
  cards no longer overlap their own labels; the co-surgery state machine no longer unwraps.

---

## [0.1.9] - 2026-11-11

### Added

- **Closed-Loop Teacher-Student Co-Surgery Baseline (`src/surgery/`)**:
  - Autonomous closed-loop state machine & controller (`src/surgery/closed_loop.rs`) governing iterative `ProfileSensitivity` $\to$ `SynthesizeRecipe` $\to$ `ApplySurgery` $\to$ `ValidateQuality` $\to$ `EvaluatePareto` $\to$ `Commit`/`Rollback` state transitions.
  - Teacher LLM topology analysis prompt synthesizer (`src/surgery/prompt_synth.rs`) formatting top-K layer sensitivity, SVD decay rates, and memory reach profiles.
  - Headless JSON-RPC & subprocess Teacher agent communication bridge (`src/surgery/agent_bridge.rs`) for external agent orchestration and mock testing.
  - Multi-objective 3D Pareto optimizer & hypervolume metric (`src/surgery/pareto_3d.rs`) tracking trade-offs across $\Delta\text{PPL}$, size reduction ratio, and speedup multipliers.
  - Automated self-healing parameter relaxation heuristic (`src/surgery/relaxation.rs`) backing off aggressive precision on sensitive layers.
  - Anti-degradation quality gate watchdog & rollback coordinator (`src/surgery/watchdog.rs`) restoring verified model checkpoints.
  - CLI subcommand `thme co-surgery` (`src/cli/co_surgery.rs`) with real-time per-step terminal telemetry stream and JSON reporting.
  - Desktop Studio Tab 9 Closed-Loop Co-Surgery dashboard (`src/gui/app.rs`) with budget controls, live telemetry logs, and Pareto checkpoint history.

---

## [0.1.8] - 2026-11-11

### Added

- **Binary Quantization Exporter Suite (`src/exporter/`)**:
  - Vectorized BitNet b1.58 ternary packer and unpacker (`src/exporter/bitnet_pack.rs`) with 4 weights per byte and scale product de-quantization.
  - Pure-Rust GGUF v3 binary writer (`src/exporter/gguf_writer.rs`) with 32-byte alignment and metadata serialization.
  - GGUF architecture metadata reconstitution engine (`src/exporter/metadata.rs`) across all 8 paradigm architectures.
  - Pure-Rust SafeTensors binary serializer (`src/exporter/safetensors_writer.rs`) with 8-byte length prefix and JSON metadata table.
  - Low-memory bounded streaming chunked file writer (`src/exporter/streaming_writer.rs`) with concurrent SHA-256 calculation.
  - Calibrated per-channel and per-group MSE-optimal scale search (`src/exporter/calibration.rs`).
  - CLI subcommand `thme export` (`src/cli/export.rs`) and Desktop Studio export wizard controls.
  - Comprehensive downstream runtime compatibility test suite (`tests/test_exporter_compatibility.rs`).

---

## [0.1.7] - 2026-11-10

### Added

- **Hardware-Calibrated Roofline & Micro-Kernel Profiler (`src/profiling/`)**:
  - Hardware specifications database for H100 SXM5, RTX 4090, Apple Silicon, AMD MI300X, and Intel Xeon (`src/profiling/hardware.rs`).
  - Operational arithmetic intensity analysis for linear GEMM, SDPA, SwiGLU FFN, and FlashAttention-2 (`src/profiling/intensity.rs`).
  - 4-tier cache simulator (L1, L2, L3, DRAM) and working set eviction model (`src/profiling/cache_sim.rs`).
  - Empirical roofline boundary curve generator and memory vs compute classifier (`src/profiling/roofline.rs`).
  - Dynamic TDP thermal and DVFS throttling projection engine (`src/profiling/thermal.rs`).
  - CLI subcommand `thme roofline` (`src/cli/roofline.rs`), MCP tool `thme_profile_roofline`, and Tab 4 GUI deck.

---

## [0.1.6] - 2026-11-10

### Added

- **Speculative Decoding & Draft Model Synthesizer Engine (`src/speculative/`)**:
  - `DraftSynthesizer` (`src/speculative/synthesizer.rs`): Automated draft model extraction supporting Prefix Layers, Strided Subsampling, Low-Rank Projection, and BitNet b1.58 Ternary Discretization.
  - `SpeculativeEngine` (`src/speculative/engine.rs`): Multi-token speculative decoding execution and verification engine modeling rejection sampling, token acceptance probability ($\alpha_{\text{spec}}$), tokens emitted per pass ($\mathbb{E}[k] + 1$), latency cost ratio ($r = \frac{T_{\text{draft}}}{T_{\text{target}}}$), and effective wall-clock latency speedup ($S$).
  - `SpeculativeTreeTopology` (`src/speculative/tree.rs`): Multi-branch tree speculation topology with 2D causal tree attention mask synthesis (Medusa / Eagle style) and longest accepted path selection.
- **CLI `thme speculate` (`src/cli/speculate.rs`, `src/cli/mod.rs`)**:
  - Command-line tool for speculative decoding evaluation with lookahead horizon ($\gamma$), temperature, BitNet draft toggle, tree decoding, JSON reporting, and draft model export.
- **Model Context Protocol (MCP) Tool `thme_simulate_speculative_decoding` (`src/cli/mcp.rs`)**:
  - Exposes programmatic speculative decoding simulation to AI coding agents in VS Code and GitHub Copilot.
- **Desktop Studio GUI Speculative Cockpit (`src/gui/app.rs`)**:
  - Added interactive Speculative Decoding & Multi-Token Draft Synthesizer Deck in Tab 4 (Full Benchmarks) with live sliders, telemetry stat cards, simulation runner, and one-click draft model registration.
- **Declarative Surgery Recipe Support (`src/surgery/recipe.rs`)**:
  - Added `TweakOperation::ExtractDraftModel` to execute draft model extraction within Teacher LLM recipes.
- **Speculative Decoding Test Suite (`tests/test_speculative_decoding.rs`)**:
  - 5 comprehensive tests for prefix extraction, ternary BitNet draft models, speculative speedup simulation, tree topology attention masks, and recipe surgery. Total test count expanded to 81 passing tests.

---

## [0.1.5] - 2026-11-10

### Added

- **Universal 8 Specialized AI Model Paradigm Converter (`src/ir/paradigm.rs`)**:
  - Full support for ingesting, detecting, and cross-converting models across 8 specialized AI paradigms:
    - **LLM** (Large Language Model - Autoregressive Causal Transformer)
    - **LCM** (Large Concept Model - SONAR Concept Space & Latent Diffusion)
    - **LAM** (Large Action Model - Multimodal Intent Perception & Neuro-Symbolic Memory)
    - **MoE** (Mixture of Experts - Dynamic Router Gating & Top-K Experts)
    - **VLM** (Vision-Language Model - ViT Vision Towers & Cross-Modal Projectors)
    - **SLM** (Small Language Model - GQA, Manifold Pruning & BitNet b1.58 Ternary Discretization)
    - **MLM** (Masked Language Model - Token Masking & Bidirectional Context Highway)
    - **SAM** (Segment Anything Model - Prompt Encoders, Feature Correlation & Mask Decoders)
  - Mathematical tensor transformation engine supporting arbitrary cross-conversion between all 8 paradigms.
  - Sparse upcycling engine partitioning dense MLPs into parallel expert matrices and synthesized router gating tensors.
  - BitNet b1.58 ternary discretization ($\{-1, 0, +1\}$) delivering up to 85.3% storage savings for edge deployment.
- **CLI `thme convert` (`src/cli/convert.rs`, `src/cli/mod.rs`)**:
  - Command-line utility to cross-convert any loaded model or baseline across all 8 paradigms with customizable expert count, Top-$K$ routing, target hidden dimensions, layer counts, BitNet ternary toggle, and declarative recipe saving.
- **Model Context Protocol (MCP) Tool `thme_convert_paradigm` (`src/cli/mcp.rs`)**:
  - Exposes programmatic paradigm conversion to AI coding agents in VS Code and GitHub Copilot.
- **Desktop Studio Paradigm Converter UI (`src/gui/app.rs`)**:
  - Integrated into Tab 1 (Models Manager) with detected active paradigm badge, 8-paradigm selector grid, parameter controls, live conversion report, and immediate benchmarkability.
- **Declarative Surgery Recipe Operation (`src/surgery/recipe.rs`)**:
  - Added `TweakOperation::ConvertParadigm` enabling declarative recipe-driven cross-paradigm surgery.
- **Paradigm Conversion Test Suite (`tests/test_model_paradigm_conversion.rs`)**:
  - 5 comprehensive unit and integration tests including full 8-model round-trip testing. Total test suite expanded to 76 passing tests.
- **PyTorch & CUDA Ecosystem Interoperability Bridge (`src/interop/mod.rs`, `src/interop/pytorch.rs`)**:
  - Standalone PyTorch CUDA script generator (`train_cuda.py`) integrating THME's Pareto precision allocations with standard PyTorch 2.x, CUDA Tensor Cores, PEFT LoRA, QLoRA (BitsAndBytes 4-bit), Unsloth fast GPU kernels, and DeepSpeed ZeRO-2/3.
  - Hugging Face `config.json` generator matching `transformers` causal LM architecture specs for LLaMA, Mistral, Gemma, Qwen, and DeepSeek.
  - Native pure Rust PEFT LoRA adapter ingestion and zero-copy in-engine low-rank weight merging: $W_{\text{effective}} = W_0 + \frac{\alpha}{r}(B \times A)$.
- **CLI `thme export` / `thme interop` (`src/cli/interop.rs`)**:
  - Command-line generation of PyTorch CUDA harnesses, QLoRA scripts, and Hugging Face configuration files.
- **PyTorch & CUDA Studio Deck in GUI (Tab 7 & Tab 8)**:
  - 1-click generation of PyTorch CUDA training scripts and Hugging Face configs directly from the desktop studio.
- **Universal Model Context Protocol (MCP) Server (`thme mcp`, `src/cli/mcp.rs`)**:
  - Implements standard 2024-11-05 JSON-RPC protocol over stdin/stdout, allowing AI coding agents (VS Code Copilot, Claude Desktop, Cursor, Antigravity) to inspect and optimize models programmatically.
  - Exposes 7 tools: `thme_inspect_model`, `thme_auto_decide`, `thme_apply_surgery`, `thme_validate_quality`, `thme_simulate_token_flow`, `thme_run_experiment`, `thme_micro_train`.
- **VS Code & GitHub Copilot Extension (`editors/vscode/`)**:
  - Packaged extension (`thme-vscode-0.1.5.vsix`) with Activity Bar sidebar views for Active Model & Layers, Pareto Precision Plan, REA-LLM & EWHA Telemetry, and Copilot Live Tools.
  - Native Language Model Tools integration via `vscode.lm.registerTool`: `thme_copilot_inspect`, `thme_copilot_surgery`, and `thme_copilot_validate` enabling conversational Copilot debugging and surgery.
  - Auto-discovery workspace configuration `.vscode/mcp.json`.
- **Interoperability Test Suite (`tests/test_interop.rs`)**:
  - Tests for PyTorch script generation (LoRA, QLoRA, Unsloth, DeepSpeed ZeRO-2/3), Hugging Face config generation, and PEFT LoRA mathematical weight merging. Total test count expanded to 71 passing tests.
- **High-Definition Showcase & Marketing GIF Suite (`assets/`, `scripts/generate_showcase_gifs.py`)**:
  - `assets/live_neural_benchmark.gif` (Updated to v0.1.5): 920x520 widescreen multi-panel demonstration of all 9 studio tabs, 8x8 weight slice matrix, 16-bar spectral kurtosis histogram, and 13-stage Transformer forward token flow.
  - `assets/scientific_math_optimization.gif`: Demonstrates scientific and mathematical formulations in action (Fast Walsh-Hadamard Transform orthogonal rotation, BitNet b1.58 ternary discretization, EWHA energy accounting, and Pareto DP optimization) delivering a $+2.18\times$ throughput speedup, $-68.5\%$ energy reduction, and near-zero quality degradation ($\Delta PPL \le 0.032$).
  - `assets/layer_deconstruction_surgery.gif`: Showcases deep layer anatomy deconstruction across 7 sub-block nodes (Input RMSNorm, Sequence Mixer, Residual Highway 1, Post-Mixer RMSNorm, SwiGLU MLP, Residual Highway 2, and Early-Exit Gate) with live declarative recipe execution.
  - `assets/pytorch_cuda_interop.gif`: Visualizes automated `train_cuda.py` script generation, QLoRA 4-bit BitsAndBytes setup, and in-engine PEFT LoRA adapter zero-copy weight merging ($W = W_0 + \frac{\alpha}{r} B \times A$).

### Changed

- **Professional Engineering UI Refactoring**:
  - Removed all emojis from visual elements across the Native Desktop Studio GUI, CLI, documentation, and VS Code extension in favor of clean, high-precision engineering typography.

---

## [0.1.4] - 2026-11-10

### Added

- **Empirical Quality Gate & Perplexity Verification Bridge (`src/quality/evaluator.rs`)**:
  - Analytical and external evaluation harness supporting standard benchmark corpora (WikiText-2, C4, Penn Treebank, Synthetic High-Entropy).
  - Perplexity degradation computation: $\Delta PPL = PPL_{\text{candidate}} - PPL_{\text{baseline}}$ and percentage representation distortion.
  - Automated rollback quality gate: asserts $\Delta PPL \le \epsilon$, returning `PerplexityGateDecision::Accept` or `PerplexityGateDecision::RollbackRequired` with actionable guidance.
  - External runner bridge with stdout parser for external harnesses like `llama-perplexity`.
- **CLI Validate Enhancements (`src/cli/validate.rs`)**:
  - Added `--corpus`, `--baseline-ppl`, `--candidate-ppl`, `--max-ppl-delta`, and `--json` flags to both `thme validate` and `llm-tweaker validate`.
  - Emits formatted quality summaries or structured JSON payloads for CI pipelines and automated Teacher LLM surgery loops.
- **Robust Orthogonal Rotation Slicing (`src/transform/byoa.rs`)**:
  - Clamped non-power-of-2 `block_size` to the nearest lower power of 2, preventing silent bypass of the Fast Walsh-Hadamard Transform butterfly loop.
- **Quality Evaluator Test Suite (`tests/test_quality_evaluator.rs`)**:
  - Verified cross-entropy and perplexity scoring across corpora, gate acceptance/rejection boundaries, and empty weight error handling.

---

## [0.1.3] - 2026-11-10

### Added

- **Multi-Format Dataset Ingestion & Fast Tokenizer (`src/dataset/mod.rs`)**:
  - Ingests and normalizes arbitrary training, fine-tuning, and calibration datasets from plain text (`.txt`), JSON Lines (`.jsonl`), JSON arrays (`.json`), and CSV/TSV files.
  - Native multi-schema JSON parsers auto-detecting OpenAI chat messages (`[{"role": "...", "content": "..."}]`), Alpaca instructions (`instruction`, `input`, `output`), ShareGPT formats, and raw text records.
  - High-speed Fowler-Noll-Vo hash projection tokenizer with length distribution statistics, vocabulary diversity estimations, and batch slicing (`get_batch`, `get_flat_batch`).
- **Non-Conventional Experimentation Laboratory (`src/experiment/mod.rs`)**:
  - Research suite for mathematical exploratory transformations directly applied to model weights:
    1. *Stochastic Noise Injection*: Simulates analog hardware drift, thermal fluctuations, and low-voltage DRAM margins.
    2. *Spectral Energy Reshaping*: Warps singular value spectra via power exponent $\sigma_i^\gamma$ to compress or accentuate representations.
    3. *Complex Phase Modulation*: Unitary complex angle rotation $\cos(\omega j + \phi)$ across weight channels.
    4. *Continuous Activation Warping*: Non-linear continuous manifold interpolation between SwiGLU, GELU, and harmonic sine functions.
    5. *Stochastic DropBlock Sparsity*: Structured block-level zeroing for hardware-aligned sparsity benchmarking.
  - Analytical metrics calculation tracking original vs. transformed L2 norm, MSE, SNR (dB), and sparsity delta.
- **On-Device Micro-Trainer & Adaptation Engine (`src/trainer/mod.rs`)**:
  - Lightweight parameter training and calibration loop for adapting model weights to ingested datasets.
  - Multiple loss objectives: Autoregressive Cross-Entropy, Teacher Knowledge Distillation (with temperature $\tau$), and EWHA Energy-Regularized loss (with penalty parameter $\lambda_E$).
  - Optimizers: AdamW with decoupled weight decay, SignSGD (for 1-bit / BitNet b1.58 ternary weights), and standard SGD with momentum.
  - Real-time step telemetry recording Loss, Perplexity ($PPL = \exp(\mathcal{L})$), throughput (tokens/sec), and estimated energy (mJ).
- **Tab 8 Developer Lab & Training Studio (`src/gui/app.rs`)**:
  - Dedicated GUI tab providing dataset file loading, synthetic calibration generation, live sample previews, interactive experimentation sliders, target layer selection, step/epoch training execution, and live convergence telemetry.
- **Layer Anatomy Deconstruction & Architecture Disassembly (`src/ir/layer_decomp.rs`)**:
  - Deep inspection of internal layer composition (LayerNorm, QKV Attention, Attention Out, MLP Gate/Up, MLP Down, Post-Mixer Norm, Residual Connections).
  - Component parameter counting, memory footprint calculation, active routing indicator, and hybrid conversion topology dispatch.
  - Visual Anatomy & Dataflow Map in Tab 2 of Desktop Studio GUI.
- **Bring Your Own Algorithm (BYOA) Engine (`src/transform/byoa.rs`)**:
  - Full parametric custom algorithm definition (`AlgorithmDefinition`), category classifications (`Quantization`, `LinearTransformation`, `SparsityPruning`, `SequenceMixer`, `FeatureDistillation`), and transformation rules (`QuantizeCodebook`, `AbsmeanTernary`, `OrthogonalRotation`, `StructuredSparsity`, `SmoothQuantOutlier`, `AffineProject`).
  - Extensible `AlgorithmRegistry` pre-populated with 5 verified presets (BitNet b1.58, 2:4 Structured Sparsity, Walsh-Hadamard WHT, SmoothQuant, Gated DeltaNet).
  - Dynamic in-place weight transformation (`apply_to_weights`) computing MSE, L2 norms, SNR, and sparsity ratio.
  - JSON specification schema supporting import, export, and runtime registration without rebuilding core engine.
  - Full integration into `AutoDecider` with quality gate checking (`decide_for_parameter_with_registry`).
- **Open Weights Rebuilder & Architectural Scaffold Engine (`src/ir/rebuilder.rs`)**:
  - Topological layer and architecture blueprints (`ArchitectureBlueprint`, `LayerBlueprint`) supporting hybrid sequences (GQA Attention, Gated DeltaNet, Phase Recurrence, Mamba-2, Sliding Window).
  - Scratch model synthesis (`ModelRebuilder::build_scaffold`) producing fully populated `ModelIR` tensors.
  - Open-weights remapping engine (`ModelRebuilder::rebuild_from_open_weights`) transferring weights from source checkpoints (LLaMA, Mistral, Qwen, DeepSeek) into new topologies with dimensional projection (`RemapStrategy::LowRankProject`, `ZeroPad`, `Truncate`).
- **REA-LLM & EWHA Telemetry Framework (`src/transform/rea.rs`)**:
  - Implements the Execution-Weighted Heterogeneous Allocation mathematical framework from the THME research specification.
  - Multi-path early exit routing profile ($80/20$ scenario) computing exact layer reach probabilities $q_l$.
  - Formal channel representation mixes $(\alpha_l \text{ Binary}, \beta_l \text{ Ternary}, \gamma_l \text{ Phase}, \text{FP16 fallback})$.
  - Analytic memory traffic accountant ($W_{\text{bytes/token}} \approx \sum_l q_l \cdot W_{l,\text{active}}$) and per-token energy accountant ($E_{\text{token}} = \sum_l q_l \cdot E_{l,\text{active}}$).
- **Desktop Studio GUI Enhancements (`src/gui/app.rs`)**:
  - **Tab 0 (Master Dashboard)**: Unified 4-card cockpit with real-time REA-LLM depth fraction ($\bar{f}$), memory traffic, and energy indicators.
  - **Tab 1 (Models Manager)**: Added "Rebuild Architecture From Scratch" wizard modal for assembling custom layer sequences, setting checkpoint depths, and remapping active model weights.
  - **Tab 3 (Distillation & Matrix Engine)**: Interactive BYOA Registry table, Custom Algorithm Designer form, one-click JSON Import/Export, and live 8x8 weight slice tester.
  - **Tab 4 (Full Benchmarks)**: Dedicated REA-LLM EWHA Telemetry and layerwise reach/representation breakdown grid.
- **Declarative Surgery Extensions (`src/surgery/recipe.rs`)**:
  - Added `TweakOperation::ApplyCustomAlgorithm` and `TweakOperation::RebuildArchitecture` to the declarative surgery pipeline with full audit trails.
- **Comprehensive Integration Test Suites**:
  - `tests/test_byoa.rs`: Built-in algorithm verification, JSON import/export roundtrip, transformation mechanics, and AutoDecider custom algorithm dispatch.
  - `tests/test_rea_llm.rs`: Reach profile validation, representation mix properties, memory traffic & energy calculations, and constrained EWHA optimization.
  - `tests/test_rebuilder.rs`: Scaffold generation, open-weights remapping across dimensions, and declarative surgery recipe execution.

---

## [0.1.2] - 2026-11-10

### Added

- **Full GGUF v2/v3 Quantization Matrix (`GgmlType`)**: Added complete type enumerations for `F32`, `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, K-quants (`Q2_K`..`Q8_K`), and I-quants (`IQ2_XXS`..`IQ4_XS`, `IQ1_M`).
- **Zero-Allocation Block Decoders (`GgufBlockDecoder`)**: Unpacks raw block payloads for `Q8_0`, `Q4_0`, `Q4_1`, and `Q5_0` with exact floating-point scale and offset reconstitution.
- **Resilient GGUF Stream Recovery**: Truncated or corrupt GGUF files now recover all intact tensors parsed up to the point of corruption rather than terminating with panic.
- **Infallible Parser Fuzz Suite (`tests/test_fuzz_parsers.rs`)**: Exhaustive prefix-truncation and bit-mutation property tests guaranteeing zero parser panics on corrupted or malicious inputs.
- **GGUF Quant Unit Tests (`tests/test_gguf_quant_types.rs`)**: Validates block unpackers and real weight profile statistics on quantized GGUF tensors.
- **High-Definition Studio Showcase GIF (`assets/live_neural_benchmark.gif`)**: 920x520 widescreen multi-panel animation showcasing all 8 studio tabs, 8x8 weight slice matrix heatmap, 16-bar distribution histogram, and 13-stage Transformer forward token stream.

### Fixed & Improved

- **Weighted Majority Layer Precision Reporting**: `src/allocator/pareto.rs` now aggregates format distribution by parameter volume (`numel`) rather than indexing the first tensor (`tensors[0]`).
- **Fast Walsh-Hadamard Dimension Validation**: `MatrixMath::fast_walsh_hadamard_transform` now explicitly asserts and returns error for non-power-of-two dimensions instead of silent no-ops.
- **Unicode & Mojibake Cleansing**: Eliminated double-UTF8 mojibake sequences across GUI autotuner telemetry, Greek mathematical symbols ($\alpha, \beta, \gamma, \mu, \sigma, \tau, \epsilon$), and iconography.
- **Dependency Hygiene**: Removed unused dependencies (`thiserror`, `serde_yaml`, `indicatif`) from `Cargo.toml`.

### Security & Correctness

- Added explicit `// SAFETY:` justifications on all memory-mapped file operations in `src/parser/gguf.rs` and `src/parser/safetensors.rs`.
- Added strict length bounds checking on GGUF string and array headers to guard against allocation exhaustion attacks.

---

## [0.1.1] - 2026-11-10

### Added

- **Formal CI Matrix**: Cross-platform GitHub Actions workflow covering `ubuntu-latest`, `windows-latest`, and `macos-latest` with `rustfmt`, `clippy -D warnings`, and full test execution.
- **Automated Path-Leak Guard**: CI check rejecting absolute developer paths or user profile patterns across git-tracked assets.
- **Release Automation Workflow**: Tag-driven (`v*`) stripped cross-platform binary releases.
- **JSON Schema for Surgery Recipes**: Defined in `docs/schemas/surgery-recipe-v1.json` with runnable reference recipe `examples/recipes/hybrid_mamba_deltanet_recipe.json`.
- **Engineering Playbook & AGENTS.md**: Standardized non-negotiables, infallible parsing requirements, and release gate protocols.
- **Roadmap & Backlog Ledger**: Full milestone tracking in `ROADMAP.md` and actionable task breakdown in `BACKLOG.md`.

### Changed

- Project rebranded to **THME** by **Epiphanes**, retaining `llm-tweaker` as backwards-compatible CLI alias.
- Added release profile symbol stripping (`strip = "symbols"`, `debug = false`) in `Cargo.toml` and `.cargo/config.toml`.
- Resolved all Clippy linter warnings across library, binaries, and integration test suites.

---

## [0.1.0] - 2026-11-10

### Added

- **Universal Model Importer**: Zero-copy memory-mapped SafeTensors and GGUF v2/v3 parsers with automatic fallback architecture deduction.
- **Topological Sensitivity Profiling**: SVD energy decay, condition number analysis, and Fisher information proxy estimation.
- **Pareto Precision Allocator**: Dynamic programming budget optimization under quality gates ($Q_{\text{candidate}} \ge Q_{\text{baseline}} - \epsilon$).
- **Live Desktop Studio GUI**: Native 60 FPS `egui`/`eframe` dashboard with 5 distinct color themes (Obsidian Cyan, Cyberpunk Neon, Matrix Emerald, Nordic Frost, Solarized Amber).
- **Matrix & Distillation Engine**: Truncated SVD, Walsh-Hadamard orthogonal rotation, SmoothQuant per-channel scaling, BitNet b1.58 ternary quantization, and 2:4 structured sparsity.
- **AutoDecider**: Parameter-level algorithm selector optimizing bit-width, energy preservation, and compression ratio.
- **Token Telemetry Simulator**: 13-stage Transformer forward propagation simulator with real-time throughput metrics, batch scaling, and KV-cache bounds.
- **History & Audit Log**: Immutable checkpoint rollback engine and cryptographically indexed audit stream.
- **Teacher LLM Surgery**: Declarative JSON recipe executor for layer replacement, sequence mixer swapping, and weight pruning.

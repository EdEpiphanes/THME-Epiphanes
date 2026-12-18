# Engine-first plan (18 December 2026)

Status: draft for the owner's confirmation. Nothing here is built unless it says so. Numbers are
from committed reports or marked as targets.

## Direction

THME is first a personal engine: run local models fast on one 16 GB card, quantize them, tune
them, and close the loop with a self-improvement (RSI) harness. The IDE-style features are a
second track for quality of life, for the owner and for the agents that work beside them
(monitoring, live views, cloud agents helping in rooms). They never get ahead of the engine.

Success for "replace Claude Code, Hermes and the Antigravity IDE" is measured, not felt: ten
frozen tasks, a scripted pass check each, three runs per side, pass rate and time reported
separately (the 2x time limit is something to measure, not promise). Six tasks are written
fresh and kept private; only aggregates are published.

## Principles (owner decisions, 18 December 2026)

- **Borrow before building.** Prefer pre-built tools and libraries combined under THME over
  writing from scratch; derive from permissively licensed code with the register entry and the
  upstream notice (see `docs/third-party.md`). Write new code only where nothing usable exists.
- **Everything is switchable.** Every feature and technique (attention variant, LoRA, quantization
  type, calculus law, speculative decoding, the agent brain) has a switch; the default is the
  measured best.
- **One standalone program**, like Claude Code: one download, one window, models not bundled.
- **The Lab tab is where the model itself is swapped**: attention variant, LoRA adapters, layer
  and precision changes, tried on a copy and measured before they are kept.
- **The brain is the owner's choice and easy to change.** A single "Brain" selector (in the chat
  header and on the Models page) picks what drives the agent loop: a local model on THME's engine,
  llama.cpp, PolyStrata, or any OpenAI-compatible or Anthropic endpoint the owner has set up.
  Switching is one click per session; the choice is shown on every turn. Sending project content
  to a cloud brain follows the per-session switch and the never-upstream denylist below.

## One shared base: the event record

Every consumer below needs the same per-turn record, so it comes first.

- One versioned JSON line per turn, appended to the room JSONL as event kind `turn`.
- Required: session, turn, monotonic start and duration, model (name, hash, quant), tokens
  (prompt, cached, completion), timings (prefill, decode, think), outcome (`ok`, `error`,
  `cancelled`, `max_rounds`).
- Optional and absent when not measured: VRAM (with its source: engine counter, NVML or
  estimate), tool calls (name, args hash, redacted preview, ok, ms), `bad_tool_calls`,
  `upstream`, checkpoint ref, project id, lane, room.
- Receipts, the audit log, the timeline, the model race and the RSI harness all read this record.

## Track A: the engine (main focus)

| Step | What | Done when (measured) |
|---|---|---|
| A0 | Fix the silent stop on a malformed tool call: send the parse error back as a tool message, retry once, then show a visible `bad_tool_call` event. Small standalone fix. | Unit test replaces `broken_tool_call_stays_visible`; a live Bonsai run recovers from a bad call. |
| A1 | Event record (above). | Records written for chat and room turns; replay test. |
| A2 | Run models faster and more predictably: "will it fit" planner (weights, KV cache, cached experts) before Load; header-only GGUF read so a load does not read the whole file in the parent first; PolyStrata expert-cache stats in the status bar; committed benchmark report per model with device and driver. | Planner prediction within 10% of measured VRAM on three models; load-time report before and after. |
| A3 | Quantize: per-tensor allocation on measured costs, Q4_K/Q5_K/Q6_K, calibration (activation statistics), CPU and GPU kernel for every type, `.epiph` output, a Quantize page that runs plan, export, measure and compare. | Every type matches the reference (llama.cpp) within a stated KL or perplexity tolerance on a committed corpus. |
| A4 | Tune: `thme tune` measures decode and prefill for the knobs that exist (MTP depth, split-K, KV quantization, batch size, calculus laws on or off), stores the best profile per model and GPU, and the defaults come from it. One GPU job at a time. | A tuned profile beats the shipped default on the same prompt set, repeated runs, report committed. |
| A5 | RSI harness (below). | A full loop completes on a small model with a rollback exercised. |

### A5: the RSI harness

A closed loop that improves the engine's own settings and recipes, never its own judge.

1. **Propose**: a change inside a declared parameter space (quantization recipe, calculus
   options, kernel parameters, prompt and tool configuration). Proposals come from search or
   from an agent.
2. **Apply** in a scratch copy or worktree, never in the owner's working tree.
3. **Measure** on a frozen evaluation set with the quality gate (hedged, three-state).
4. **Accept** only if the gate says better; otherwise roll back. Everything is written to the
   event record.
5. **Guards**: the evaluation set, the gate and the harness itself are read-only to the loop;
   a held-out split checks for overfitting; a regression watchdog rolls back drift; a budget
   cap on GPU time and tokens; no network.
6. **Code changes** (kernels, engine source) are proposed only as a branch and pull request for
   human review, after the parameter-space loop has run clean for a stretch.

Open point: which frozen benchmark set and which quality-gate thresholds. Datasets are not
bundled; the owner acquires them by legal means, and the registry records source, licence and
hash.

## Track B: quality of life for the owner and the agents

Built in this order, each with its own tests and one on-screen check on a neutral demo folder:

1. Live view of long commands: elapsed time, last lines as they arrive, and "no output for N
   seconds, the command may be buffering" instead of "No output yet".
2. Lane mission control: a card per agent lane with status, live tail, stalled flag, and its
   own stop and message box (stop cancels in-flight tool calls and shows the resulting state);
   saved chats.
3. Shadow checkpoints with rewind (hidden git refs under `refs/thme/`, respecting
   `.gitignore`, with a prune policy) and the Review extensions (stage, hunk revert, follow the
   agent's project). Rewind exists before any write grant opens. The same checkpoints give the
   RSI harness its rollback.
4. Receipts view over the event record (measured only; a cloud price comparison only from a
   price table the owner enters, off by default).
5. Model race: sequential runs with identical prompt, seed and settings; reports cold and warm
   separately; stores model hash, quant and settings; doubles as the compare view for
   quantization and RSI results.
6. Command palette.

Context handling for coding tasks: show tokens against the window in the lane header; near 80%
compact assistant and tool turns only, keep the owner's turns and the task statement verbatim,
show a "compacted N turns" event linking to the stored original, and prefer re-reading files.

Cloud agents (Claude and others) can work in rooms beside local models. An upstream model as
the brain is off by default, per session, with a visible indicator, a per-project
never-upstream denylist (for example `.env` files and any folder the owner marks), and keys in
the OS keychain, never in the project.

## Track C: safety and sharing

- Done: public share links (Funnel, Cloudflare) are chat only and never read the owner's
  memory (commit d6c2828). Tailscale-only mode is unchanged.
- Next: a scope field checked at the server (tool scope needs a second switch plus a read-only
  workdir), one active share at a time, expiry already built; run the Tailscale and tunnel
  paths live once Tailscale is on and `cloudflared` is installed.
- Tool permissions: read-only by default, per-folder write grants, an allowlist for shell
  commands, a fixed confirm list (`rm`, `git reset --hard`, `git push`, force flags, network
  calls), a JSONL audit log with secret redaction.
- Patient data never reaches agent sessions, local or upstream. Tests use synthetic data.

## Order and size (plain estimates, one person plus agents)

1. A0 and the share scope field: about half a day.
2. A1 event record and track B step 1: about a day.
3. A2 planner and header-only load: about two days.
4. A3 quantization pipeline correctness work: about a week; the longest item.
5. A4 tune command: about two days after A2.
6. A5 RSI harness, parameter space only: about three days after A1, A3 and A4.
7. Track B steps 2 to 6 interleaved, about a week in total.

Each step lands as its own small pull request (stacked on the previous one); the A0 fix goes
first as a standalone `fix/` PR. Whether to split the current large PR is the owner's call.

## Calls only the owner can make

- Whether any upstream provider or paid key is ever allowed, and which one.
- Approval of the ten benchmark tasks, and whether aggregates are published.
- Who may receive a share, and whether a tool-scope share is ever allowed.
- What counts as "replaced enough".
- Datasets: acquisition and licences.
- Visual brand and taste (palette, the manga look).
- Splitting or merging pull requests; any GitHub issue, milestone or release step.

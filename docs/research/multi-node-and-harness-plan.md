<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# More than one machine, and what to take from Goose

24 December 2026. Feasibility note for THME-3240 to THME-3243. Sizes are computed from a GGUF header; transfer times are computed, not measured. Nothing here was run across two machines.

## Verdict

- **Feasible and worth it:** a second machine as a KV store for paused chats, and as a worker for small models (summaries, embeddings, vision).
- **Not worth it:** splitting one model's decode across Ethernet, or fetching KV over the internet from a VPS.
- **Start small:** llama-server already has a RAM prompt cache (`--cache-ram`) and slot save and restore (`--slot-save-path`). Measure those before writing a KV daemon.

## Real sizes for Bonsai 27B

The proposal assumes 64 attention layers and 256 KB per token. Bonsai is a hybrid: 64 layers, of which 16 hold a KV cache (4 KV heads, head size 256). The other 48 hold a fixed recurrent state.

| Cache type | Per token | 32k tokens | 32k over 1 Gb/s (110 MB/s) | Link speed needed to beat recomputing |
| :--- | ---: | ---: | ---: | ---: |
| f16 | 64 KiB | 2.00 GiB | 19.5 s | 54 MB/s |
| q8_0 | 34 KiB | 1.06 GiB | 10.4 s | 29 MB/s |
| q4_0 | 18 KiB | 0.56 GiB | 5.5 s | 15 MB/s |

The last column is bytes per token times prefill speed, using the measured 831 tokens/s of llama.cpp (3,408 tokens in 4.1 s, `docs/benchmarks/bonsai-27b/splitk-2026-12-18.md`). At that speed 32k tokens take about 39 s to recompute.

## The rule for any device

Fetch a saved state only when `link bytes/s > KV bytes per token x prefill tokens/s`. Otherwise recompute.

| Where the other machine is | KV store | Small-model worker | Split one model |
| :--- | :--- | :--- | :--- |
| Same LAN, 1 Gb/s or more | Yes | Yes | Only for a model that fits nowhere else |
| Same LAN, good Wi-Fi | Borderline at q8_0 | Yes | No |
| VPS or rented server | No on a typical home uplink | Yes, or run the whole model there | No |
| Several servers in one rack, 10 Gb/s or more | Yes | Yes | Yes |

## What must change in the proposal

1. **Fixed 64-token pages do not work for hybrid models.** The recurrent state is about 144 MiB at f32 (48 layers of 48 x 128 x 128 values) at every resume point, whatever the page size. Save whole snapshots at turn boundaries.
2. **Dropping low-score blocks breaks the prefix.** A block is only valid with every block before it. Evict whole branches, least recently used first.
3. **The daemon has no authentication** and allocates whatever length the peer sends. It needs a key, size limits and a hash check on read. Overwriting a block also counts its size twice.
4. **The block key needs more than the model id:** the weights hash, cache type, RoPE settings and engine build. KV from one engine is not valid in another.
5. **Disabling swap and setting jumbo frames** are optional tuning, not requirements.

llama.cpp's own RPC mode can split a model across machines, but its README calls it a proof of concept and says never to run it on an open network. Reach other machines through a private overlay network such as Tailscale, plus a key.

## Goose

Goose is Apache-2.0 and mostly Rust, so its code can be reused with a notice. The claim that it tops the harness leaderboard did not hold on the pages checked: its best Terminal-Bench 1.0 entry is 45.25 percent with Claude Opus 4 (rank 15), against 64.5 percent for the first entry. Benchmark scores mix harness and model, so choose features on their own merits.

| Goose feature | THME today | Action |
| :--- | :--- | :--- |
| Recipes with shell success checks, retry and an on-failure step | `thme room recipe` runs Goose recipe files in JSON form; a failed check is also fed back to the model | Done; one small task passed on Bonsai (THME-3242) |
| MCP servers as extensions | THME is an MCP server; its agents cannot call other MCP servers | THME-3243 |
| Turn limit as a setting (default 1000) | Per recipe (`settings.max_turns`); 12 for a plain room reply | Done for recipes (THME-3242) |
| Approval modes (auto, approve, smart) | `--allow` prefixes and `--allow-write` | THME-3243 |
| Up to 5 parallel sub-agents | One at a time on one engine | Waits for THME-3233 |
| Compaction at 80 percent | Compaction at 75 percent | None |
| Custom OpenAI-compatible provider | Goose 1.64.0 on top of `thme serve` with Bonsai solved one small task ([run](../benchmarks/bonsai-27b/recipe-2026-12-24.md)) | Done (THME-3242) |

## Order of work

1. Measure `--slot-save-path` on one machine: save, restart, restore, compare greedy output, and time it against prefill.
2. Repeat with the save folder on the second machine.
3. Write a KV daemon only if step 2 is limited by the file share and not by the link.

## Sources

- [llama.cpp RPC README](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/rpc/README.md)
- [Goose repository](https://github.com/aaif-goose/goose), [recipe reference](https://goose-docs.ai/docs/guides/recipes/recipe-reference), [sub-agents](https://goose-docs.ai/docs/guides/context-engineering/subagents), [context management](https://goose-docs.ai/docs/guides/sessions/smart-context-management), [permission modes](https://goose-docs.ai/docs/guides/managing-tools/goose-permissions), [providers](https://goose-docs.ai/docs/getting-started/providers)
- [Benchmark Almanac, Terminal-Bench](https://www.benchmarkalmanac.com/benchmarks/terminal-bench/)

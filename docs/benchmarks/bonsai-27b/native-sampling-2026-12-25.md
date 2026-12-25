<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Native engine: sampled replies and drafts while thinking (25 December 2026)

Medians of three runs on one machine, with the desktop as the only other GPU load. A speed and sameness check, not a quality benchmark.

| Item | Value |
| :--- | :--- |
| Model | Ternary-Bonsai-2.5-27B Q2_0 GGUF with an MTP block; weights not committed |
| Device | NVIDIA GeForce RTX 4060 Ti 16 GB |
| Method | `thme serve --engine native --ctx 16384 --no-memory`, MTP depth 3; tokens of a whole reply divided by its wall time, prompt included |
| Before | the weight-tile change ([native-tiles-2026-12-25.md](native-tiles-2026-12-25.md)) |
| After | this change; both built with the release profile without link-time optimization |

## Whole replies

Thinking on with a budget of 300 tokens (a short word problem), or thinking off with 200 tokens of prose. Sampled means temperature 1 with a fixed seed and the filters the model file asks for.

| | Before | After | After, no drafts |
| :--- | ---: | ---: | ---: |
| Thinking, greedy | 46.3 tok/s | 71.7 tok/s | 36.8 tok/s |
| Answer only, greedy | 52.4 tok/s | 55.6 tok/s | 37.1 tok/s |
| Thinking, sampled | not possible | 74.5 tok/s | 37.1 tok/s |
| Answer only, sampled | not possible | 52.3 tok/s | 37.5 tok/s |

Before this change the engine ignored `temperature`, `top_k`, `top_p`, `min_p` and `seed`: every reply was greedy, at the greedy speed.

The column without drafts was measured a second time, because something else on the machine slowed two of its first runs.

## Reading, and writing without thinking

The usual speed run (temperature 0, thinking off). Nothing here was meant to change, and nothing did beyond the spread of the runs.

| | Before | After |
| :--- | ---: | ---: |
| VRAM, peak over idle | 6,683 MB | 6,744 MB |
| Reading 4,444 tokens | 985 tok/s | 983 tok/s |
| Reading 10,977 tokens | 923 tok/s | 932 tok/s |
| Prose, 200 tokens | 53.5 tok/s | 55.3 tok/s |
| Code, 200 tokens | 87.4 tok/s | 88.1 tok/s |
| Writing after 10,977 tokens | 69.4 tok/s | 70.5 tok/s |

An earlier pair of runs gave 6,696 and 6,695 MB, so the VRAM did not change either. All reply texts are byte-identical.

## What changed

**Drafts also run while the model thinks.** The server only drafted after `</think>`, because a thinking budget has to stop at an exact token. Now a draft cycle is told how many tokens may still come, so budgets and `max_tokens` end where they did without drafts.

**Sampling on the device.** One kernel picks the token for every row of logits: the greedy maximum, or a draw after top-k, top-p, min-p and temperature, in the order llama.cpp applies them. Filters a request leaves out come from the model file (`general.sampling.*`), then from 40 / 0.95 / 0.05. It takes 34 us greedy and 71 to 133 us sampled per row, against 26 ms for a one-token step.

**The same tokens with and without drafts.** A draw is the maximum of `logit / temperature + noise`, and the noise depends only on the seed, the position in the text and the token, not on how many tokens were computed together. A draft is kept if it equals the token the model draws at that position. Speculative decoding usually needs a rejection step to keep the distribution right; here a seed gives the same text byte for byte with and without drafts.

Limit: with top-p on and top-k off (or above 1,024), top-p looks at the 1,024 likeliest tokens. Not handled by the native engine yet: stop strings, repetition and frequency penalties, log-probabilities and JSON schemas.

## Replies

- With and without drafts: identical in all four cases.
- Greedy replies against the previous build: identical.
- Three runs with one seed: one text each.

## Checks

- `pick_matches_the_host_sampler` (GPU): the kernel's filters and choices against the host sampler, over greedy and filter settings.
- `pick_draws_the_softmax` (GPU): draw frequencies against the softmax.
- `mtp_depths_match_plain_decode` on Bonsai: depths 1 to 3 give the tokens of plain decoding, greedy and with three sampler settings.
- `limits_and_drafts_only_change_where_a_reply_ends` on Bonsai: replies cut by a thinking budget or `max_tokens` are prefixes of the uncut reply, with and without drafts. It caught a doubled `</think>` when the budget ended exactly on the model's own.
- `the_mtp_cache_has_no_holes` on Bonsai: every fed token has an entry in the draft block's cache.

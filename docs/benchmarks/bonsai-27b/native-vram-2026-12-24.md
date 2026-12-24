<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Native engine memory (24 December 2026)

Measured once per row on one machine, with the desktop as the only other GPU load. A smoke check, not a quality benchmark.

| Item | Value |
| :--- | :--- |
| Model | Ternary-Bonsai-2.5-27B Q2_0 GGUF with an MTP block; weights not committed |
| Device | NVIDIA GeForce RTX 4060 Ti 16 GB |
| Method | `thme serve --engine native --ctx 16k --no-memory`, temperature 0, thinking off, MTP depth 3; VRAM is the peak over the idle reading |
| Before | release build of the shared-cache-read change (THME-3216) |
| After | this change, release profile without link-time optimization |

| | VRAM | Prompt, about 3,000 tokens | Prose, 200 tokens | Code, 200 tokens |
| :--- | ---: | ---: | ---: | ---: |
| Before | 10,657 MB | 419 tok/s | 42.4 tok/s | 68.5 tok/s |
| After, `--layout repacked` | 8,483 MB | 421 tok/s | 44.6 tok/s | 73.2 tok/s |
| After, `--layout ternary` (default) | 6,624 MB | 418 tok/s | 50.4 tok/s | 76.4 tok/s |

At 10,973 prompt tokens: prompt 335 to 355 tok/s, reply of 160 tokens 38.7 to 50.5 tok/s, VRAM 10,657 to 6,626 MB, reply identical.

Replies against the old build: the prose reply is identical; the code reply is identical for its first 423 characters, then takes another wording. The integer sums are the same in both layouts, but they are added up in another order and the cache is rounded to 8 bits, so near ties can go the other way. No quality benchmark was run.

## Where the memory went (16k context)

| Buffer | Before | After |
| :--- | :--- | :--- |
| `Q2_0` weights | 2.25 bits per weight | 1.75 bits, lossless |
| Token table | in VRAM | packed in page-locked RAM; the GPU reads about 1 KB per token |
| KV cache, 16 attention layers and the MTP block | f32, 2,176 MiB | int8 with one f16 scale per 32 values, 578 MiB |
| Recurrent state | 5 copies, about 750 MiB | 1 copy, a replay log of about 14 MiB; the chat snapshot is in RAM |

**Weights.** Every `Q2_0` tensor of this file uses three of the four codes, and both 64-value blocks of each 128-value group share their scale. Five values fit in a byte (3^5 = 243), so 128 values and their scale take 28 bytes instead of 36. The loader checks each tensor and falls back to the repacked layout if a single value would change.

**Verify pass.** It used to write the recurrent state after every token and copy it for each draft. It now reads the state once, leaves it alone and logs the update inputs; the accepted tokens are replayed afterwards.

## Kernel alone

Four matrices of 17,408 x 5,120 (more than the L2 cache holds), best of 5 x 25 runs, activation quantization included (`ternary_speed`):

| Tokens | Repacked | Ternary |
| ---: | ---: | ---: |
| 1 | 381 us | 300 us |
| 2 | 384 us | 302 us |
| 3 | 387 us | 305 us |
| 4 | 390 us | 307 us |
| 64 | 808 us | 892 us |

The first version took 605 us at 4 tokens: every lane read its activations from its own cache line. Eight lanes now share a row and a line. The prompt width stays about 10 percent slower alone; the whole prompt pass is level.

## Checks

- `ternary_mm_matches_repacked`: within 1e-5 of the repacked kernels for 1 to 64 tokens; token rows bit-identical, from VRAM and from RAM.
- `attn_prep_stores_the_rows_it_should`, `split_k_attention_matches_single_pass`, `attn_split_n_matches_attn_split`: the 8-bit cache against a host reference.
- `delta_commit_replays_the_kept_tokens`: replayed state within 1e-6 of the state those tokens lead to.
- `mtp_depths_match_plain_greedy_decode` on Bonsai: depths 1 to 3 give the same 120 tokens as plain decoding.
- A second chat turn resumed from the RAM snapshot gave the same text as the same chat from scratch.

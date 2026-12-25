<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Native engine weight tiles and shared-read attention (25 December 2026)

Medians of three runs on one machine, with the desktop as the only other GPU load. A smoke check, not a quality benchmark.

| Item | Value |
| :--- | :--- |
| Model | Ternary-Bonsai-2.5-27B Q2_0 GGUF with an MTP block; weights not committed |
| Device | NVIDIA GeForce RTX 4060 Ti 16 GB |
| Method | `thme serve --engine native --ctx 16k --no-memory`, temperature 0, thinking off, MTP depth 3; VRAM is the peak over the idle reading |
| Before | the prompt-reading change ([native-prefill-2026-12-24.md](native-prefill-2026-12-24.md)) |
| After | this change; both built with the release profile without link-time optimization |

| | Before | After | After, no drafts |
| :--- | ---: | ---: | ---: |
| VRAM | 6,695 MB | 6,695 MB | 6,685 MB |
| Reading 4,444 tokens | 788 tok/s | 986 tok/s | 1,052 tok/s |
| Reading 10,977 tokens | 759 tok/s | 939 tok/s | 997 tok/s |
| Prose, 200 tokens | 50.4 tok/s | 54.1 tok/s | 37.5 tok/s |
| Code, 200 tokens | 82.5 tok/s | 88.0 tok/s | 37.6 tok/s |
| Writing after 10,977 tokens | 54.1 tok/s | 71.7 tok/s | 35.4 tok/s |

The before build was measured again at the end: 787, 759, 50.4, 82.6 and 53.6 tok/s, so the machine did not drift.

llama.cpp was not measured again. On 24 December it read a prompt of about 3,000 tokens at 941 tok/s and wrote at 48.1 (prose) and 75.6 (code) in the same server with three drafts.

## Long contexts

One run each at `--ctx 64k` (8,459 MB before and after). Writing speed depends on how many drafts a text lets through, so the time of one draft cycle is the fair comparison: three drafts and one check of four tokens, averaged over 120 to 160 cycles.

| Tokens in context | Reading, before | Reading, after | Draft cycle, before | Draft cycle, after |
| ---: | ---: | ---: | ---: | ---: |
| 950 | 742 tok/s | 938 tok/s | 44.6 ms | 40.9 ms |
| 3,857 | 786 tok/s | 986 tok/s | | |
| 15,681 | 735 tok/s | 904 tok/s | 59.5 ms | 43.0 ms |
| 32,047 | 662 tok/s | 798 tok/s | | |
| 64,146 | 553 tok/s | 648 tok/s | 112.5 ms | 50.1 ms |

## What changed

**Attention reads the cache once.** While writing, every query head read all keys and values of its group for itself: 24 heads times four tokens for four stored heads. One block now takes 32 (token, head) pairs that share a stored head and reads the cache once for all of them, on the tensor cores. Microseconds per attention layer:

| Keys in the cache | 1 token, before | 1 token, after | 4 tokens, before | 4 tokens, after | One read of the cache at 282 GB/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 50 | 17 | 53 | 19 | 8 |
| 4,096 | 208 | 41 | 180 | 30 | 32 |
| 11,000 | 597 | 109 | 679 | 112 | 85 |
| 16,384 | 890 | 162 | 1,002 | 162 | 126 |
| 65,536 | 5,291 | 611 | 4,036 | 608 | 506 |

The test runs one layer again and again, so up to about 14,000 keys the cache fits into the 32 MB L2 cache and can beat a DRAM read. In a real step the weights push it out.

**Weights lie in the order the tensor cores want.** `Q2_0` weights that use three values are stored in tiles of 16 rows, so the prompt kernel no longer rearranges them for every product, and running sums replace the per-block conversions. Kernel times alone:

| Kernel | Matrix | Before | After |
| :--- | :--- | ---: | ---: |
| Prompt chunk, 128 tokens | 69,632 x 5,120 | 1,284 to 1,303 us | 864 to 885 us |
| One token | 5,120 x 17,408 | 88 to 102 us | 76 to 78 us |
| One token | 17,408 x 5,120 | 76 to 80 us | 76 to 78 us |
| One token | 6,144 x 5,120 | 29 to 33 us | 28 to 29 us |

The one-token kernels now read weights at 250 to 256 GB/s, about 90 percent of what the card delivers. The prompt kernel reaches 52 of the 95 TMAC/s measured for the bare int8 tensor-core loop.

## Exact drafts

A draft is kept only if it equals the token the model would have chosen, so replies must not depend on drafts. Two things broke that and are fixed:

- One-token and four-token passes added the same numbers in different orders. A near tie flipped at token 18. One attention kernel now serves both, and its sums for a token do not depend on the other tokens.
- With `--layout native` the one-token pass used float activations and the four-token pass int8. Both use int8 now. This was wrong before this change too.

Checked in the server: the three replies are byte-identical with and without drafts.

## Replies

Against the previous build the code reply and the long reply are byte-identical; the prose reply has the same first 960 of 1,016 characters, then takes another wording at a near tie. Queries and keys are now rounded to half precision while writing, as they already were while reading. No quality benchmark was run.

## Checks

- `attention_matches_the_host_and_ignores_other_tokens`: the kernel against a host computation, and equal bits for a token whatever else is in the pass.
- `verify_passes_have_the_bits_of_single_steps` on Bonsai: logits of two to four tokens in one pass have the bits of single steps.
- `mtp_depths_match_plain_greedy_decode` on Bonsai: depths 1 to 3 give the tokens of plain decoding.
- `ternary_mm_matches_repacked`, `q2r_mmq_matches_q2r_imma`, `quant_mm_matches_cpu_decode_for_every_type`, `delta_commit_replays_the_kept_tokens`, `attn_prep_stores_the_rows_it_should`.

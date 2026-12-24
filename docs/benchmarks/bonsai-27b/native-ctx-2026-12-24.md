<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Native engine past 4,096 tokens (24 December 2026)

Measured once per row on one machine, with other light GPU use running. A smoke check, not a quality benchmark.

| Item | Value |
| :--- | :--- |
| Model | Ternary-Bonsai-2.5-27B Q2_0 GGUF with an MTP block; weights not committed |
| Device | NVIDIA GeForce RTX 4060 Ti 16 GB |
| Build | release `thme` at commit ad1c4be |
| Method | `thme serve --engine native --ctx 16k --no-memory`, temperature 0, thinking off, MTP depth 3; repository documentation as the prompt with three codes placed at 3, 50 and 95 percent |

| Prompt tokens | Prefill | Prefill tokens/s | Reply tokens | Decode tokens/s | Codes recalled |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 28 | 0.34 s | not meaningful | 120 | 66.4 | no codes |
| 5,757 | 21.4 s | 270 | 140 | 35.9 | 3 of 3 |
| 10,911 | 56.5 s | 193 | 138 | 31.4 | 3 of 3 |

Peak VRAM rose by 10.8 GB over the idle reading. The attention kernel also matches a host f64 reference within 1e-4 at lengths up to 65,536 (`split_k_attention_matches_single_pass`).

## Shared cache reads in prefill attention (same day, THME-3216)

Prefill attention ran one block per prompt token, so each token read the whole key/value cache again. `attn_split_n` lets 8 tokens share each read and runs the softmax online over tiles of 64 keys. In this step it served prompt chunks of more than 4 tokens only.

Same method as above, old build (ad1c4be) then new build (8bac99c), one run each, no other heavy GPU load seen:

| Prompt tokens | Prefill before | Prefill after | Decode before, after | Reply |
| ---: | ---: | ---: | ---: | :--- |
| 5,757 | 19.9 s (289 tok/s) | 14.1 s (408 tok/s) | 3.72 s, 3.63 s for 140 tokens | identical |
| 10,912 | 54.2 s (201 tok/s) | 30.5 s (357 tok/s) | 4.36 s, 4.30 s for 138 tokens | identical |

Kernel alone, random data, 64 tokens ending at position 16,384 with 24 heads: 32.9 ms before, 6.4 ms after (mean of 10). The outputs agree within 1.2e-7 in all six tested chunk shapes (`attn_split_n_matches_attn_split`). The 28-token prompt took 187 ms before and 352 ms after, but the old build took 340 ms in the earlier run, so that single reading says nothing either way.

### Drafting and the verify pass

The kernel alone at position 16,384 (random data, mean of 10): 1 token 0.51 ms before and 0.83 ms after, 2 tokens 0.97 and 0.83, 3 tokens 1.44 and 0.83, 4 tokens 2.00 and 0.84. So the verify pass of speculative decoding (2 to 4 tokens) and multi-token passes of the MTP block now use it too; single tokens keep the old kernel.

Build with the prefill change only, then with this change, one run each in one session:

| Prompt tokens | Decode before | Decode after | Prefill before, after | Reply |
| ---: | ---: | ---: | ---: | :--- |
| 28 | 1.83 s (65 tok/s) | 1.71 s (70 tok/s) | 0.40 s, 0.38 s | identical |
| 5,757 | 3.68 s (38.0 tok/s) | 3.17 s (44.1 tok/s) | 15.1 s, 13.8 s | identical |
| 10,912 | 4.34 s (31.8 tok/s) | 3.61 s (38.3 tok/s) | 31.0 s, 29.0 s | identical |

The 28-token row is within the spread seen between runs.

## Limits

- Prefill slows as the context grows; llama.cpp took 4.1 s for 3,408 tokens on this machine (`splitk-2026-12-18.md`).
- The prompts differ, so part of the decode drop may come from fewer accepted drafts and not only from length.
- Output was not compared with llama.cpp, and nothing past 11,049 tokens was run on the model.

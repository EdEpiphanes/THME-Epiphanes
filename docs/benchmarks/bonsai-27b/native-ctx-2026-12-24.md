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

## Limits

- Prefill slows as the context grows; llama.cpp took 4.1 s for 3,408 tokens on this machine (`splitk-2026-12-18.md`).
- The prompts differ, so part of the decode drop may come from fewer accepted drafts and not only from length.
- Output was not compared with llama.cpp, and nothing past 11,049 tokens was run on the model.

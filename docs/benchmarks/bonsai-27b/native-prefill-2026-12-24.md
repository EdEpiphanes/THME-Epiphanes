<!-- SPDX-License-Identifier: AGPL-3.0-only -->
# Native engine prompt reading (24 December 2026)

Measured once per row on one machine, with the desktop as the only other GPU load. A smoke check, not a quality benchmark.

| Item | Value |
| :--- | :--- |
| Model | Ternary-Bonsai-2.5-27B Q2_0 GGUF with an MTP block; weights not committed |
| Device | NVIDIA GeForce RTX 4060 Ti 16 GB |
| Method | `thme serve --engine native --ctx 16k --no-memory`, temperature 0, thinking off, MTP depth 3; VRAM is the peak over the idle reading |
| Before | the memory change of the same day ([native-vram-2026-12-24.md](native-vram-2026-12-24.md)), ternary layout |
| After | this change, release profile without link-time optimization |

| | VRAM | Prompt, about 3,000 tokens | Prose, 200 tokens | Code, 200 tokens |
| :--- | ---: | ---: | ---: | ---: |
| Before | 6,624 MB | 418 tok/s | 50.4 tok/s | 76.4 tok/s |
| After | 6,697 MB | 793 tok/s | 50.5 tok/s | 82.7 tok/s |
| llama.cpp in `thme serve`, 3 drafts, same script | 8,397 MB | 941 tok/s | 48.1 tok/s | 75.6 tok/s |

At 10,973 prompt tokens: prompt 355 to 765 tok/s, reply of 160 tokens 50.5 to 54.9 tok/s.

llama.cpp still reads this prompt about 19 percent faster. Chunks of 256 tokens instead of 128 gave 799 against 781 tok/s in one run each for 168 MB more, so the chunk stays at 128.

## What changed

GPU time per 64 prompt tokens on a 4,440-token prompt, from an Nsight Systems trace. The first trace ran the repacked weight layout; the last one was taken before the final 4 percent of the weight kernel.

| Work | Before | After |
| :--- | ---: | ---: |
| Weight matmul, main layers | 76.9 ms (`q2r_imma`) | 48.8 ms (`tern_mmq`) |
| Draft (MTP) block | 22.0 ms | 3.4 ms |
| Attention | 13.8 ms | 3.1 ms (`attn_mma_n`) |
| Recurrent state | 9.9 ms | 6.3 ms |
| Small f32 matrices | 7.3 ms | 2.2 ms |
| Everything else | 12.9 ms | 14.5 ms |
| Sum | 142.8 ms | 78.3 ms |

- **Chunks of 128 tokens.** Weights are read and unpacked once per 128 tokens instead of 64.
- **Weight kernel.** The tile holds the weights -1, 0 and 1, so the activation sums are not needed; tiles are loaded in the register order of the tensor-core product; the integer to float step is a bit trick. A matrix with few rows is split by columns so the last round of blocks is not mostly empty.
- **Draft block.** While a prompt is read, only its key and value rows are needed, so it stops after writing them. The output layer runs for the last chunk only.
- **Attention.** Prompt chunks run both products on the tensor cores in half precision with f32 sums, 32 tokens per cache read. The first version was hardly faster than before: it wrote the values transposed, which sent all 32 lanes of a warp to one shared-memory bank. Loading them with a transposing `ldmatrix` brought 9.6 ms down to 2.6 ms for 128 tokens at 16,384 positions.
- **Recurrent state.** Row sums by recursive halving, inputs read one token ahead, one barrier per token.

## Replies

The prose reply is the same as before. The code reply is the same for its first 423 characters, then takes another wording, at the same near tie as in the memory report. Attention over a prompt chunk is now rounded to half precision (within 4.3e-4 of the f32 kernel on random data with outputs of unit scale). No quality benchmark was run.

## Checks

- `ternary_mm_matches_repacked`: 1, 2, 4, 5, 33, 64, 65 and 128 tokens, within 1e-5.
- `attn_split_n_matches_attn_split`: full, ragged and single-token chunks on both sides of the split threshold.
- `delta_commit_replays_the_kept_tokens`: now also asks `delta_chunk` and `delta_step` for equal bits.
- `mtp_depths_match_plain_greedy_decode` on Bonsai: depths 1 to 3 give the same 120 tokens as plain decoding. It failed first: `delta_chunk` added its squares in another order than `delta_step`, and one near tie flipped. Both now use one order, and the bit test above guards it.
- A second chat turn resumed from the RAM snapshot gave the same text as the same chat from scratch.

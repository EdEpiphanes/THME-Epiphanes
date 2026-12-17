# Third-party code register

This register lists every outside source used by this repository, so the origin, licence,
files involved and the notice that must stay with them can be checked in one place.
Licences are read from each source's own licence text — see `LICENSING.md` for the
project-wide model and `LICENSES/anatomy-MIT.txt` for the anatomy figure kit's full MIT
text. Code under GPL, non-commercial or "do not copy" terms is never copied: the idea is
rewritten from the paper. Tracked files whose header names a non-AGPL licence must have a
row here (enforced by `scripts/third_party.py --check`).

`THIRD_PARTY_LICENSES.html` in release archives is generated from `about.hbs` and
`cargo about generate`, and covers the crates below. The crate licences below were checked
against `cargo metadata` on 19 November 2026.

| Name | URL | Licence | What was reused | Notice kept | Files |
| :--- | :--- | :--- | :--- | :--- | :--- |
| minisign | https://crates.io/crates/minisign | MIT | linked as a dependency, no source copied | `THIRD_PARTY_LICENSES.html` in release archives (`about.hbs`) | `Cargo.toml` |
| flate2 | https://crates.io/crates/flate2 | MIT OR Apache-2.0 | linked as a dependency, no source copied | `THIRD_PARTY_LICENSES.html` in release archives (`about.hbs`) | `Cargo.toml` |
| resvg | https://crates.io/crates/resvg | Apache-2.0 OR MIT | linked as a dependency, no source copied | `THIRD_PARTY_LICENSES.html` in release archives (`about.hbs`) | `Cargo.toml` |
| gif | https://crates.io/crates/gif | MIT OR Apache-2.0 | linked as a dependency, no source copied | `THIRD_PARTY_LICENSES.html` in release archives (`about.hbs`) | `Cargo.toml` |
| wgpu | https://crates.io/crates/wgpu | MIT OR Apache-2.0 | linked as a dependency, no source copied | `THIRD_PARTY_LICENSES.html` in release archives (`about.hbs`) | `Cargo.toml` |
| eframe (egui) | https://crates.io/crates/egui | MIT OR Apache-2.0 | linked as a dependency, no source copied | `THIRD_PARTY_LICENSES.html` in release archives (`about.hbs`) | `Cargo.toml` |
| safetensors | https://crates.io/crates/safetensors | Apache-2.0 | linked as a dependency, no source copied | `THIRD_PARTY_LICENSES.html` in release archives (`about.hbs`) | `Cargo.toml` |
| memmap2 | https://crates.io/crates/memmap2 | MIT OR Apache-2.0 | linked as a dependency, no source copied | `THIRD_PARTY_LICENSES.html` in release archives (`about.hbs`) | `Cargo.toml` |
| tokenizers | https://crates.io/crates/tokenizers | Apache-2.0 | linked as a dependency, no source copied | `THIRD_PARTY_LICENSES.html` in release archives (`about.hbs`) | `Cargo.toml` |
| minijinja | https://crates.io/crates/minijinja | Apache-2.0 | linked as a dependency, no source copied | `THIRD_PARTY_LICENSES.html` in release archives (`about.hbs`) | `Cargo.toml` |
| minijinja-contrib | https://crates.io/crates/minijinja-contrib | Apache-2.0 | linked as a dependency, no source copied | `THIRD_PARTY_LICENSES.html` in release archives (`about.hbs`) | `Cargo.toml` |
| ureq | https://crates.io/crates/ureq | MIT OR Apache-2.0 | linked as a dependency (HTTPS client for `thme download`), no source copied | `THIRD_PARTY_LICENSES.html` in release archives (`about.hbs`) | `Cargo.toml` |
| sha2 | https://crates.io/crates/sha2 | MIT OR Apache-2.0 | linked as a dependency (SHA-256 of downloaded files), no source copied | `THIRD_PARTY_LICENSES.html` in release archives (`about.hbs`) | `Cargo.toml` |
| rustls | https://crates.io/crates/rustls | Apache-2.0 OR ISC OR MIT | linked as a dependency of ureq (TLS), no source copied | `THIRD_PARTY_LICENSES.html` in release archives (`about.hbs`) | `Cargo.toml` |
| ring | https://crates.io/crates/ring | Apache-2.0 AND ISC | linked as a dependency of rustls (TLS crypto); its build script compiles C and assembly, no source copied | `THIRD_PARTY_LICENSES.html` in release archives (`about.hbs`) | `Cargo.toml` |
| Chakra Petch font | https://github.com/m4rc1e/Chakra-Petch.git | SIL Open Font License 1.1 | Bundled font for the GUI; no source copied | `assets/fonts/OFL.txt` | `assets/fonts/ChakraPetch-Bold.ttf`, `assets/fonts/ChakraPetch-Medium.ttf` |
| anatomy figure kit | https://github.com/wheresryan22/anatomy | MIT | `src/engine/iso.rs` ported from the kit's core (TypeScript) to Rust; `assets/iso.css` copied | File headers plus `LICENSES/anatomy-MIT.txt` (see `LICENSING.md`) | `src/engine/iso.rs`, `assets/iso.css` |
| llama.cpp | https://github.com/ggml-org/llama.cpp | MIT | sampler chain logic (temperature, top-k, top-p, min-p, Mirostat v1/v2) translated from src/llama-sampler.cpp to Rust | file header plus `LICENSES/llama.cpp-MIT.txt` | `src/inference/sampler.rs` |
| llama.cpp GGML block layouts (quants) | https://github.com/ggml-org/llama.cpp | MIT | derived: byte layouts and dequantization formulas of Q8_0, Q4_1, Q5_0, Q5_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, F16 and BF16 transcribed from ggml-common.h and ggml-quants.c into the GPU dequant-matvec kernels and the CPU oracle decoders; derived, not clean-room | file header plus `LICENSES/llama.cpp-MIT.txt` | `src/inference/gpu/kernels/quants.cu`, `src/inference/gpu/quants.rs`, `src/parser/gguf.rs` (`unpack_q5_1`, `unpack_q2_k`, `unpack_q3_k`) |
| nvdriver | https://github.com/nvdriver/nvdriver | MIT | bridge only: `src/driver_bridge.rs` reads the module's public sysfs/hwmon files; no source copied, module never bundled, loaded or configured by THME | upstream LICENSE | `src/driver_bridge.rs` |
| PrismML llama.cpp fork | https://github.com/PrismML-Eng/llama.cpp | MIT | Qwen3.5 layer recipe (gated delta-net, gated attention), Q2_0 block layout and Hadamard-folded weight handling translated from src/models/qwen35.cpp, delta-net-base.cpp, ggml-quants.c and llama-model.cpp to Rust; derived, not clean-room | file header plus upstream LICENSE | `src/inference/qwen35.rs`, `src/parser/gguf.rs` (Q2_0) |
| llama.cpp (MTP graph) | https://github.com/ggml-org/llama.cpp | MIT | Qwen3.5 multi-token-prediction block (nextn: embedding and hidden norms, concat, eh_proj, one gated-attention + FFN layer, shared head) translated from src/models/qwen35.cpp to Rust and CUDA; derived, not clean-room | file header plus `LICENSES/llama.cpp-MIT.txt` | `src/inference/qwen35/gpu.rs`, `src/inference/gpu/kernels/qwen35.cu` |
| llama.cpp (runtime bridge) | https://github.com/ggml-org/llama.cpp | MIT | bridge only: `thme serve` spawns the user's `llama-server` and talks OpenAI HTTP to it; no source copied, binary not shipped by the repo | upstream LICENSE | `src/serve/openai.rs` |
| tiny_http | https://crates.io/crates/tiny_http | MIT OR Apache-2.0 | linked as a dependency (OpenAI-compatible server), no source copied | `THIRD_PARTY_LICENSES.html` in release archives (`about.hbs`) | `Cargo.toml` |
| portable-pty | https://crates.io/crates/portable-pty | MIT | linked as a dependency, no source copied | `THIRD_PARTY_LICENSES.html` in release archives (`about.hbs`) | `Cargo.toml`, `src/panes/pty.rs` |
| vt100 | https://crates.io/crates/vt100 | MIT | linked as a dependency, no source copied | `THIRD_PARTY_LICENSES.html` in release archives (`about.hbs`) | `Cargo.toml`, `src/panes/pty.rs` |

# Product

<!-- impeccable:product-schema 1 -->

## Platform

adaptive

## Stack

Rust, native desktop with egui/eframe (owner decision, 2026-12-17: keep egui, rebuild the design). One binary runs the engine in-process.

## Users

The owner, a power user running local models on one consumer GPU (16 GB), who switches between models (Bonsai on THME's own CUDA engine, MedGemma 2 E4B through llama.cpp, any GGUF, upstream OpenAI-compatible servers), chats with them, serves them to other tools (Hermes, coding agents), and sometimes shares a model with a friend for a limited time.

## Product Purpose

THME is a unified local AI engine workspace: the fastest inference path per model, one OpenAI-compatible server in front of every backend, harness features (coding sessions, terminal panes, agent channels) and research tooling (profiling, surgery, benchmarks). The GUI is the front door to all of it. Success: load a model and get a reply in under a minute, see speed and memory honestly, and flip server or share on and off without a terminal.

## Positioning

One engine and one front end for any model type. GGUF loads for compatibility; `.epiph` is the native, universal format meant to run faster and with broader compatibility on the Rust engine (claim to be published only once measured). Controls other runtimes lack: thinking off by default with a token budget, thinking time reported apart from answer time, prompt-prefix reuse, and every performance option switchable with the measured fastest as the default.

## Operating Context

Windows desktop, one NVIDIA GPU shared by one model at a time (smaller models may run alongside if VRAM fits). Long sessions, dark environments. Models live in `hermes/models`, `D:\models` and similar folders.

## Capabilities and Constraints

- Model formats: GGUF, SafeTensors and `.epiph` (Epiphanes format) all load through the same Engine.
- Backends: native Qwen3.5 CUDA, llama.cpp `llama-server` (spawned), any OpenAI-compatible upstream.
- Server: OpenAI chat API, thinking off unless a request opts in, budgeted thinking, `reasoning_content`, `tool_calls`, hard token cap, API key, streaming as one chunk.
- Measurements shown in the GUI come from real runs; anything simulated is labelled.
- Sharing (tunnel link with expiry) is planned and must not start without the owner's switch.
- Existing Studio tabs (dashboard, layer tweaker, matrix engine, benchmarks, history, audit log, surgery, dev lab, co-surgery, live 3D) stay, regrouped under a Lab section.

## Brand Commitments

Name THME (Epiphanes). Manga look, ink and screentone: black-and-white ink panels, halftone dots, speech-bubble chat, one accent colour. Owner finds the previous GUI design poor.

## Evidence on Hand

Measured: Bonsai decode about 30 tok/s, prefill about 121 tok/s, prefix reuse cuts repeat prefill from 758 ms to 94 ms; MedGemma 2 E4B Q8_0 about 31 to 46 tok/s on the 4060 Ti. No user research, no analytics.

## Product Principles

1. Defaults are the measured fastest path; every alternative is one switch away.
2. Show real numbers (tok/s, think time, VRAM, cached tokens); label anything simulated.
3. The model never overthinks by default; thinking is a visible, budgeted opt-in.
4. One roof: every tool the owner uses lives behind the same window and the same server.
5. Dense but calm: a power user's cockpit, readable for hours.

## Accessibility & Inclusion

Dark first with a light variant; text contrast at least WCAG AA; no meaning carried by colour alone; keyboard operable (Enter to send, Esc to cancel); respect reduced motion.

// SPDX-License-Identifier: AGPL-3.0-only
//! Terminal panes: a split layout of PTY-backed terminals with per-pane agent-state detection.
//!
//! Behaviour follows the public description of terminal multiplexers (split panes, a focused
//! pane, a per-pane status); no third-party source was read. PTYs come from `portable-pty` and
//! terminal emulation from `vt100`.

pub mod layout;
pub mod pty;
pub mod state;

pub use layout::{Dir, PaneId, PaneSet, Rect};
pub use pty::{default_shell, Pty, Snapshot, SnapshotCell};
pub use state::{detect_state, needs_input, AgentState};

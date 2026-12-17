# THME shell: hand test, 17 December 2026

Tested by driving the real window (release build of the merged branch, 1380x880 default and maximised, RTX 4060 Ti, Bonsai Q2_0 loaded with the Repacked layout). Every rail section and every option was clicked at least once. This list is input for a later GUI fix pass; nothing here is fixed yet.

## Works (confirmed on screen)

- Models: path typing, Load (about 30 s for Bonsai), "Ready" state in the status bar, recent path saved.
- Chat: live streaming of the reply, Esc stops generation and keeps the partial answer, per-reply stats line (39 tok/s on a story, 30 tok/s with thinking on), Thinking toggle with a reasoning block, Clear.
- Server: ON starts a real endpoint (health and chat answered from `curl`), the log shows the request line.
- Terminals: default shell pane starts, split right works, typing and `dir` work, state chip changes (idle / working), keeps running when switching sections.
- Options and Share render and toggle. Window maximises and the layout follows.

## Defects (ranked)

### Blocking

1. **Lab hides the rail.** The old app is painted over the whole window in its light theme, so the rail looks gone (it is still clickable underneath, which makes it worse). No way back is visible. The old header buttons also overlap the old title, the right side is clipped, and the Welcome window opens on every entry. Lab needs its own frame inside the shell (dark rail kept, content area clipped to its rect), or the old tabs need to be rebuilt in the new look.
2. **Agent command field cannot take focus.** After a click in the field the red focus ring shows, but keystrokes still go to the focused terminal pane. A typed command line ended up in the shell and the field stayed empty. The pane view must only capture keys while the pane itself has focus (and release them when another widget is clicked).

### Wrong or misleading

3. **Option defaults disagree with the engine.** Options shows Native layout selected, while `thme serve` now defaults to Repacked (the faster one). The GUI default should be Repacked.
4. **Option labels hidden by low contrast.** Group titles inside panels ("Q2 weight layout", "Speculative decoding", "Motion", and the Models panel titles "Recent" and "Engine") are dark grey on black and nearly invisible. They fail the AA rule the design brief sets.
5. **Models: Recent panel.** Its title is invisible and the long path button overflows the panel frame.
6. **No progress while loading.** "Loading the model..." is static for about 30 s: no elapsed time, no spinner, no stage (read, upload). Load stays enabled-looking only after it finishes.
7. **Server panel says "applies on the next start" beside the port, but the toggle is a button that reads "Server is ON" in the accent red.** Red reads as an error. Use a clear on/off switch and keep the accent for primary actions.
8. **Share heading "Not connected yet" is in the alarm red** and looks like a failure. It is an unbuilt feature; show it as a muted note.
9. **Cancelled replies look finished.** After Esc the partial answer sits in the transcript with no "stopped" marker, so it reads like a truncated model answer.
10. **Hint under the title is stale.** "Thinking is off unless you switch it on for this chat." stays on screen when Thinking is on.
11. **Status bar live speed is a guess.** While generating it shows "about N tok so far" from characters divided by four. Fine as a placeholder; the engine could report real token counts per piece.

### Visual weak spots

12. **Sliders are nearly invisible.** Think budget and max tokens render as a tiny ring on a hairline; no filled track, no value tick. The value boxes next to them look like disabled buttons.
13. **Chat bubbles are small and sit far apart.** Body text is about 11 px, bubbles are narrow with a lot of dead space, user bubbles hug the right edge, the transcript does not fill a maximised window well, and the pointer tails are barely visible.
14. **Rail wastes space.** Seven buttons then a large halftone block; the halftone is too faint to read as a design element. Rail item y positions shift by 4 px after visiting Lab (the brand block changes height).
15. **Terminals have no scrollback** (the parser keeps 0 lines), so `dir` output scrolls away for good. No mouse selection or copy. The "idle / working" chip is tiny and pale.
16. **Server and Share panels are small boxes in a big empty page.** Content is top-left and the page looks unfinished at 1380x880.
17. **Window opens small and floats.** The default size leaves the desktop visible around it; there is no remembered size or position.
18. **Models: the Browse button was not exercised** (native file dialog, not driven in this test). Drag-and-drop of a file onto the window also untested.

### Not tested

- Minimum window size, high DPI, keyboard-only navigation and tab order, screen reader names.
- Engine choice "llama.cpp" with a `llama-server` path, the Upstream URL field, an API key on the server, a port that is already taken.
- Ctrl+Shift chords (R, D, W, N) and Close / Next pane buttons in Terminals, bracketed paste, running a real coding agent in a pane.
- Reduced motion, settings file round-trip across restarts, loading a `.epiph` or a non-Qwen3.5 model.

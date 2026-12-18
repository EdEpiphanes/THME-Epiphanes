// SPDX-License-Identifier: AGPL-3.0-only
//! Shared rooms for `thme serve`: one master chat that people, Claude, other AIs and Bonsai all
//! join, with every participant's live output visible to every watcher.
//!
//! A room is an append-only event log. Each event belongs to a *lane* (a participant or a
//! sub-agent) and has a kind: `message` (a finished turn), `delta` (a piece of live output),
//! `status` (`working`, `idle`, `blocked`, `done`, or an error) or `tool` (a tool call or result).
//! Watchers follow the log as it grows, so a swarm of sub-agents is visible as it works instead of
//! only through its final report. Finished messages and status changes are kept on disk (one JSON
//! object per line); live deltas stay in memory.

use anyhow::{bail, Result};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

/// Event kinds a client may post.
pub const KINDS: [&str; 4] = ["message", "delta", "status", "tool"];

#[derive(Debug, Clone, PartialEq)]
pub struct Event {
    pub seq: u64,
    /// Seconds since the Unix epoch.
    pub at: u64,
    pub lane: String,
    pub kind: String,
    pub text: String,
}

impl Event {
    pub fn to_json(&self) -> Value {
        json!({"seq": self.seq, "at": self.at, "lane": self.lane, "kind": self.kind, "text": self.text})
    }
}

#[derive(Default)]
struct Log {
    events: Vec<Event>,
    path: Option<PathBuf>,
}

/// One room: the log and a signal that wakes watchers when it grows.
pub struct Room {
    log: Mutex<Log>,
    grew: Condvar,
}

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

impl Room {
    fn open(path: Option<PathBuf>) -> Self {
        let mut events = Vec::new();
        if let Some(text) = path.as_ref().and_then(|p| std::fs::read_to_string(p).ok()) {
            for line in text.lines() {
                if let Ok(v) = serde_json::from_str::<Value>(line) {
                    if let (Some(lane), Some(kind), Some(text)) =
                        (v["lane"].as_str(), v["kind"].as_str(), v["text"].as_str())
                    {
                        events.push(Event {
                            seq: events.len() as u64 + 1,
                            at: v["at"].as_u64().unwrap_or(0),
                            lane: lane.into(),
                            kind: kind.into(),
                            text: text.into(),
                        });
                    }
                }
            }
        }
        Self {
            log: Mutex::new(Log { events, path }),
            grew: Condvar::new(),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Log> {
        self.log.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Adds an event and returns its number (1, 2, 3, ...).
    pub fn push(&self, lane: &str, kind: &str, text: &str) -> Result<u64> {
        if !KINDS.contains(&kind) {
            bail!("kind must be one of {KINDS:?}, not '{kind}'");
        }
        if lane.is_empty() || lane.len() > 64 {
            bail!("lane must be 1 to 64 characters");
        }
        let mut log = self.lock();
        let ev = Event {
            seq: log.events.len() as u64 + 1,
            at: now(),
            lane: lane.into(),
            kind: kind.into(),
            text: text.into(),
        };
        if let (Some(path), true) = (&log.path, kind != "delta") {
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)?;
            writeln!(f, "{}", ev.to_json())?;
        }
        let seq = ev.seq;
        log.events.push(ev);
        drop(log);
        self.grew.notify_all();
        Ok(seq)
    }

    /// Events after number `seq`.
    pub fn since(&self, seq: u64) -> Vec<Event> {
        let log = self.lock();
        log.events.iter().skip(seq as usize).cloned().collect()
    }

    /// Like [`Self::since`], waiting up to `wait` for something new first.
    pub fn wait_since(&self, seq: u64, wait: Duration) -> Vec<Event> {
        let log = self.lock();
        let (log, _) = self
            .grew
            .wait_timeout_while(log, wait, |l| l.events.len() as u64 <= seq)
            .unwrap_or_else(|p| p.into_inner());
        log.events.iter().skip(seq as usize).cloned().collect()
    }

    /// Each lane with its latest status, in order of first appearance.
    pub fn roster(&self) -> Vec<(String, String)> {
        let log = self.lock();
        let mut lanes: Vec<(String, String)> = Vec::new();
        for e in &log.events {
            let status = (e.kind == "status").then(|| e.text.clone());
            match lanes.iter_mut().find(|(l, _)| *l == e.lane) {
                Some((_, s)) => {
                    if let Some(st) = status {
                        *s = st;
                    }
                }
                None => lanes.push((e.lane.clone(), status.unwrap_or_else(|| "idle".into()))),
            }
        }
        lanes
    }

    /// The finished messages as chat turns for `assistant_lane`: its own are `assistant`, all
    /// others are `user` turns prefixed with the speaker's name.
    pub fn transcript(&self, assistant_lane: &str) -> Vec<(String, String)> {
        let log = self.lock();
        log.events
            .iter()
            .filter(|e| e.kind == "message")
            .map(|e| {
                if e.lane == assistant_lane {
                    ("assistant".to_string(), e.text.clone())
                } else {
                    ("user".to_string(), format!("[{}] {}", e.lane, e.text))
                }
            })
            .collect()
    }
}

/// All rooms, created on first use and kept under `dir` when there is one.
pub struct Rooms {
    dir: Option<PathBuf>,
    rooms: Mutex<HashMap<String, Arc<Room>>>,
}

/// Room names are file names: letters, digits, `-` and `_` only.
pub fn valid_id(id: &str) -> bool {
    (1..=64).contains(&id.len())
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
}

impl Rooms {
    pub fn new(dir: Option<PathBuf>) -> Self {
        Self {
            dir,
            rooms: Mutex::new(HashMap::new()),
        }
    }

    pub fn get(&self, id: &str) -> Result<Arc<Room>> {
        if !valid_id(id) {
            bail!("room name must be 1 to 64 letters, digits, '-' or '_'");
        }
        let mut map = self.rooms.lock().unwrap_or_else(|p| p.into_inner());
        Ok(map
            .entry(id.to_string())
            .or_insert_with(|| {
                Arc::new(Room::open(
                    self.dir.as_ref().map(|d| d.join(format!("{id}.jsonl"))),
                ))
            })
            .clone())
    }

    /// Names of the rooms kept on disk plus those opened in this run.
    pub fn names(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .rooms
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .keys()
            .cloned()
            .collect();
        if let Some(rd) = self.dir.as_ref().and_then(|d| std::fs::read_dir(d).ok()) {
            for e in rd.filter_map(Result::ok) {
                if let Some(n) = e.file_name().to_string_lossy().strip_suffix(".jsonl") {
                    if valid_id(n) && !out.iter().any(|o| o == n) {
                        out.push(n.to_string());
                    }
                }
            }
        }
        out.sort();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn events_are_numbered_and_followable() {
        let rooms = Rooms::new(None);
        let r = rooms.get("master").unwrap();
        assert_eq!(r.push("claude", "message", "hello").unwrap(), 1);
        assert_eq!(r.push("bonsai", "delta", "he").unwrap(), 2);
        assert_eq!(r.since(1).len(), 1);
        assert!(r.since(2).is_empty());
        assert_eq!(r.wait_since(2, Duration::from_millis(20)).len(), 0);
        let r2 = Arc::clone(&r);
        let t = std::thread::spawn(move || r2.wait_since(2, Duration::from_secs(5)));
        std::thread::sleep(Duration::from_millis(50));
        r.push("sub-1", "status", "working").unwrap();
        assert_eq!(t.join().unwrap()[0].lane, "sub-1");
    }

    #[test]
    fn roster_tracks_the_latest_status_per_lane() {
        let r = Rooms::new(None).get("r").unwrap();
        r.push("a", "status", "working").unwrap();
        r.push("b", "message", "hi").unwrap();
        r.push("a", "status", "done").unwrap();
        assert_eq!(
            r.roster(),
            vec![("a".into(), "done".into()), ("b".into(), "idle".into())]
        );
    }

    #[test]
    fn transcript_names_each_speaker() {
        let r = Rooms::new(None).get("r").unwrap();
        r.push("claude", "message", "design the level").unwrap();
        r.push("bonsai", "delta", "ok").unwrap();
        r.push("bonsai", "message", "done").unwrap();
        assert_eq!(
            r.transcript("bonsai"),
            vec![
                ("user".into(), "[claude] design the level".into()),
                ("assistant".into(), "done".into())
            ]
        );
    }

    #[test]
    fn rejects_bad_names_and_kinds() {
        let rooms = Rooms::new(None);
        assert!(rooms.get("../x").is_err());
        assert!(rooms.get("a b").is_err());
        let r = rooms.get("ok").unwrap();
        assert!(r.push("a", "weird", "x").is_err());
        assert!(r.push("", "message", "x").is_err());
    }

    #[test]
    fn messages_and_status_survive_a_restart_but_deltas_do_not() {
        let dir = std::env::temp_dir().join(format!("thme-rooms-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        {
            let r = Rooms::new(Some(dir.clone())).get("keep").unwrap();
            r.push("claude", "message", "plan").unwrap();
            r.push("bonsai", "delta", "wip").unwrap();
            r.push("bonsai", "status", "idle").unwrap();
        }
        let again = Rooms::new(Some(dir.clone()));
        assert_eq!(again.names(), vec!["keep".to_string()]);
        let r = again.get("keep").unwrap();
        let kinds: Vec<String> = r.since(0).into_iter().map(|e| e.kind).collect();
        assert_eq!(kinds, vec!["message", "status"]);
        let _ = std::fs::remove_dir_all(dir);
    }
}

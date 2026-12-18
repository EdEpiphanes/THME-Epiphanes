// SPDX-License-Identifier: AGPL-3.0-only
//! Built-in memory for `thme serve`: automatic context compaction and retrieval (RAG).
//!
//! When a conversation no longer fits the model's context, the oldest turns are summarised by the
//! model itself and the full text is kept in a small on-disk store. Before every request the store
//! is searched with the user's last message and the best chunks are added to that message, so a
//! fact that was compacted away comes back when it is asked about. Retrieval is BM25 over words
//! (pure Rust, no model or download); an embedding model can replace it later.
//!
//! The store is one JSON object per line (`{"source":…,"text":…}`), appended as it grows.

use super::vault::Vault;
use super::{ChatRequest, Message};
use anyhow::Result;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;

/// Longest piece stored as one chunk; longer text is cut at paragraph or sentence ends.
const CHUNK_CHARS: usize = 800;

/// One remembered piece of text and where it came from.
#[derive(Debug, Clone, PartialEq)]
pub struct Chunk {
    pub source: String,
    pub text: String,
}

#[derive(Debug, Default)]
pub struct Memory {
    path: Option<PathBuf>,
    chunks: Vec<Chunk>,
    /// Summaries of already compacted blocks, by hash of the block (kept for this run only).
    summaries: HashMap<u64, String>,
    vault: Option<Vault>,
    vault_chunks: Vec<Chunk>,
}

/// How much context the model has and when to compact.
#[derive(Debug, Clone)]
pub struct Settings {
    /// Model context in tokens; 0 means unknown, so nothing is compacted.
    pub ctx_tokens: usize,
    /// Compact once the prompt plus the answer reaches this share of the context.
    pub compact_at: f64,
    /// Chunks added to the last user message.
    pub top_k: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            ctx_tokens: 0,
            compact_at: 0.75,
            top_k: 3,
        }
    }
}

fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.chars().count() >= 2)
        .map(str::to_lowercase)
        .collect()
}

/// Rough token count (shortcut: three characters per token, upgrade to the real tokenizer).
fn tokens_of(text: &str) -> usize {
    text.len() / 3 + 8
}

/// Splits `text` into pieces of at most [`CHUNK_CHARS`], at blank lines, then lines, then spaces.
pub(crate) fn split_chunks(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for para in text.split("\n\n") {
        for piece in para.split_inclusive('\n') {
            let mut rest = piece;
            while !rest.is_empty() {
                if cur.len() + rest.len() <= CHUNK_CHARS {
                    cur.push_str(rest);
                    break;
                }
                if cur.is_empty() {
                    let mut cut = CHUNK_CHARS.min(rest.len());
                    while !rest.is_char_boundary(cut) {
                        cut -= 1;
                    }
                    let at = rest[..cut].rfind(' ').filter(|&i| i > 0).unwrap_or(cut);
                    out.push(rest[..at].to_string());
                    rest = rest[at..].trim_start_matches(' ');
                } else {
                    out.push(std::mem::take(&mut cur));
                }
            }
        }
        cur.push_str("\n\n");
    }
    out.push(cur);
    out.into_iter()
        .map(|c| c.trim().to_string())
        .filter(|c| !c.is_empty())
        .collect()
}

impl Memory {
    /// Opens the store at `path`, reading what is there (unreadable lines are skipped).
    /// `None` keeps everything in memory only.
    pub fn open(path: Option<PathBuf>) -> Self {
        let mut chunks = Vec::new();
        if let Some(text) = path.as_ref().and_then(|p| std::fs::read_to_string(p).ok()) {
            for line in text.lines() {
                if let Ok(v) = serde_json::from_str::<Value>(line) {
                    if let (Some(s), Some(t)) = (v["source"].as_str(), v["text"].as_str()) {
                        chunks.push(Chunk {
                            source: s.into(),
                            text: t.into(),
                        });
                    }
                }
            }
        }
        Self {
            path,
            chunks,
            summaries: HashMap::new(),
            vault: None,
            vault_chunks: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.chunks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.chunks.is_empty() && self.vault_chunks.is_empty()
    }

    /// Points the memory at a markdown vault folder (see [`super::vault`]).
    pub fn attach_vault(&mut self, dir: PathBuf) {
        self.vault = Some(Vault::open(dir));
        self.sync_vault();
    }

    /// Picks up notes added or edited since the last request.
    pub fn sync_vault(&mut self) {
        if let Some(v) = &mut self.vault {
            if v.refresh() {
                self.vault_chunks = v.chunks();
            }
        }
    }

    pub fn vault(&self) -> Option<&Vault> {
        self.vault.as_ref()
    }

    /// Writes a note into the vault and re-indexes it.
    pub fn write_note(&mut self, rel: &str, text: &str, append: bool) -> Result<()> {
        let Some(v) = &mut self.vault else {
            anyhow::bail!("no vault: start the server with --vault FOLDER");
        };
        v.write(rel, text, append)?;
        self.vault_chunks = v.chunks();
        Ok(())
    }

    /// Stores `text` (cut into chunks, repeats skipped) and returns how many chunks were new.
    pub fn add(&mut self, source: &str, text: &str) -> Result<usize> {
        let mut added = Vec::new();
        for piece in split_chunks(text) {
            if !self.chunks.iter().any(|c| c.text == piece) {
                let chunk = Chunk {
                    source: source.into(),
                    text: piece,
                };
                self.chunks.push(chunk.clone());
                added.push(chunk);
            }
        }
        if let (Some(path), false) = (&self.path, added.is_empty()) {
            if let Some(dir) = path.parent() {
                std::fs::create_dir_all(dir)?;
            }
            let mut f = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)?;
            for c in &added {
                writeln!(f, "{}", json!({"source": c.source, "text": c.text}))?;
            }
        }
        Ok(added.len())
    }

    /// The `k` chunks that best match `query` (BM25), best first; chunks sharing no word are left out.
    pub fn search(&self, query: &str, k: usize) -> Vec<(f64, &Chunk)> {
        let all: Vec<&Chunk> = self.chunks.iter().chain(&self.vault_chunks).collect();
        let q = words(query);
        if q.is_empty() || all.is_empty() {
            return Vec::new();
        }
        let docs: Vec<Vec<String>> = all.iter().map(|c| words(&c.text)).collect();
        let n = docs.len() as f64;
        let avg = docs.iter().map(Vec::len).sum::<usize>() as f64 / n;
        let mut df: HashMap<&str, f64> = HashMap::new();
        for d in &docs {
            let mut seen: Vec<&str> = d.iter().map(String::as_str).collect();
            seen.sort_unstable();
            seen.dedup();
            for w in seen {
                *df.entry(w).or_default() += 1.0;
            }
        }
        let mut scored: Vec<(f64, &Chunk)> = docs
            .iter()
            .zip(&all)
            .filter_map(|(d, chunk)| {
                let mut score = 0.0;
                for w in &q {
                    let tf = d.iter().filter(|x| *x == w).count() as f64;
                    if tf > 0.0 {
                        let f = df.get(w.as_str()).copied().unwrap_or(0.0);
                        let idf = ((n - f + 0.5) / (f + 0.5) + 1.0).ln();
                        let len = d.len() as f64;
                        score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * len / avg.max(1.0)));
                    }
                }
                (score > 0.0).then_some((score, *chunk))
            })
            .collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored.truncate(k);
        scored
    }
}

fn last_user(req: &ChatRequest) -> Option<usize> {
    req.messages.iter().rposition(|m| m.role == "user")
}

/// Appends `extra` to the text of message `i`, in the parsed list and in the raw body.
fn append_to(req: &mut ChatRequest, i: usize, extra: &str) {
    req.messages[i].content.push_str(extra);
    if let Some(m) = req.raw["messages"].get_mut(i) {
        match m["content"].take() {
            Value::String(s) => m["content"] = json!(format!("{s}{extra}")),
            Value::Array(mut parts) => {
                parts.push(json!({"type": "text", "text": extra}));
                m["content"] = Value::Array(parts);
            }
            _ => m["content"] = json!(extra.trim_start()),
        }
    }
}

/// Adds `text` to the first system message (creating one), so chat templates that only allow a
/// system turn at the start keep working.
fn add_to_system(req: &mut ChatRequest, text: &str) {
    if req.messages.first().is_some_and(|m| m.role == "system") {
        append_to(req, 0, &format!("\n\n{text}"));
    } else {
        req.messages.insert(
            0,
            Message {
                role: "system".into(),
                content: text.into(),
                tool_calls: Vec::new(),
            },
        );
        if let Some(raw) = req.raw["messages"].as_array_mut() {
            raw.insert(0, json!({"role": "system", "content": text}));
        }
    }
}

/// Replaces `messages[from..to]` with nothing, in the parsed list and in the raw body.
fn drop_range(req: &mut ChatRequest, from: usize, to: usize) {
    req.messages.drain(from..to);
    if let Some(raw) = req.raw["messages"].as_array_mut() {
        if to <= raw.len() {
            raw.drain(from..to);
        }
    }
}

/// What a compaction did, for the log.
#[derive(Debug, Default, PartialEq)]
pub struct Report {
    pub compacted: usize,
    pub recalled: usize,
}

/// Compacts `req` when it would overflow the context, then adds the best memory chunks to the
/// last user message. `summarize` turns a block of old conversation into a short summary.
pub fn prepare(
    memory: &mut Memory,
    s: &Settings,
    req: &mut ChatRequest,
    summarize: &mut dyn FnMut(&str) -> Result<String>,
) -> Report {
    let mut report = Report::default();
    memory.sync_vault();
    if let Some(text) = memory.vault().map(|v| v.instructions(None)) {
        if !text.is_empty() && !req.messages.iter().any(|m| m.content.contains(&text)) {
            add_to_system(req, &text);
        }
    }
    let aligned = req.raw["messages"]
        .as_array()
        .is_some_and(|r| r.len() == req.messages.len());
    let used = |req: &ChatRequest| -> usize {
        req.messages
            .iter()
            .map(|m| tokens_of(&m.content))
            .sum::<usize>()
            + req.max_tokens
    };
    let limit = (s.ctx_tokens as f64 * s.compact_at) as usize;
    if s.ctx_tokens > 0 && aligned && used(req) > limit {
        let head = req
            .messages
            .iter()
            .take_while(|m| m.role == "system")
            .count();
        // keep the newest turns that fit in half the limit, starting at a user turn
        let mut tail = req.messages.len();
        let mut kept = 0;
        while tail > head && kept + tokens_of(&req.messages[tail - 1].content) <= limit / 2 {
            tail -= 1;
            kept += tokens_of(&req.messages[tail].content);
        }
        while tail > head && req.messages[tail].role != "user" {
            tail -= 1;
        }
        if tail == req.messages.len() {
            tail = last_user(req).unwrap_or(tail);
        }
        if tail > head {
            let old: Vec<String> = req.messages[head..tail]
                .iter()
                .map(|m| format!("{}: {}", m.role, m.content))
                .collect();
            for line in &old {
                let _ = memory.add("chat", line);
            }
            let mut summary = String::new();
            let mut batch = String::new();
            let batch_chars = s.ctx_tokens * 3 / 2;
            for (i, line) in old.iter().enumerate() {
                batch.push_str(line);
                batch.push('\n');
                if batch.len() >= batch_chars || i + 1 == old.len() {
                    // clients resend the whole history every turn: a block that was summarised
                    // before is reused, so only new turns cost model time
                    let key = {
                        use std::hash::{Hash, Hasher};
                        let mut h = std::collections::hash_map::DefaultHasher::new();
                        batch.hash(&mut h);
                        h.finish()
                    };
                    let part = if let Some(done) = memory.summaries.get(&key) {
                        done.clone()
                    } else {
                        match summarize(&batch) {
                            Ok(p) => {
                                memory.summaries.insert(key, p.clone());
                                p
                            }
                            Err(_) => batch
                                .lines()
                                .map(|l| l.chars().take(160).collect::<String>())
                                .collect::<Vec<_>>()
                                .join("\n"),
                        }
                    };
                    summary.push_str(part.trim());
                    summary.push('\n');
                    batch.clear();
                }
            }
            // keep the summary within a quarter of the limit
            let max_chars = limit / 4 * 3;
            if summary.len() > max_chars {
                let mut cut = max_chars;
                while !summary.is_char_boundary(cut) {
                    cut -= 1;
                }
                summary.truncate(cut);
            }
            drop_range(req, head, tail);
            add_to_system(
                req,
                &format!(
                    "Summary of the earlier conversation (older turns were compacted; the details are in memory):\n{}",
                    summary.trim()
                ),
            );
            report.compacted = old.len();
        }
    }
    if let (Some(i), false) = (last_user(req), memory.is_empty()) {
        let query = req.messages[i].content.clone();
        let have: String = req.messages.iter().map(|m| m.content.as_str()).collect();
        let hits: Vec<String> = memory
            .search(&query, s.top_k)
            .into_iter()
            .filter(|(_, c)| !have.contains(&c.text))
            .map(|(_, c)| format!("- [{}] {}", c.source, c.text))
            .collect();
        if !hits.is_empty() {
            report.recalled = hits.len();
            append_to(
                req,
                i,
                &format!("\n\n[Memory: possibly relevant notes]\n{}", hits.join("\n")),
            );
        }
    }
    report
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::parse_request;

    fn request(msgs: &[(&str, &str)]) -> ChatRequest {
        let m: Vec<Value> = msgs
            .iter()
            .map(|(r, c)| json!({"role": r, "content": c}))
            .collect();
        parse_request(&json!({"messages": m, "max_tokens": 50}), 512, 4096).unwrap()
    }

    #[test]
    fn bm25_finds_the_password_chunk() {
        let mut mem = Memory::open(None);
        mem.add("t", "The weather is mild and the harbour is quiet today.")
            .unwrap();
        mem.add(
            "t",
            "user: Remember this: the vault password is TANGERINE-4471.",
        )
        .unwrap();
        mem.add("t", "Gradient descent updates parameters along the slope.")
            .unwrap();
        let hit = mem.search("what is the vault password?", 1);
        assert!(hit[0].1.text.contains("TANGERINE-4471"));
        assert!(mem.search("zzzz", 3).is_empty());
    }

    #[test]
    fn add_chunks_dedups_and_persists() {
        let dir = std::env::temp_dir().join(format!("thme-mem-{}", std::process::id()));
        let path = dir.join("m.jsonl");
        let _ = std::fs::remove_file(&path);
        let mut mem = Memory::open(Some(path.clone()));
        let long: String = (0..600).map(|i| format!("word{i} ")).collect();
        let n = mem.add("doc", &long).unwrap();
        assert!(n >= 3, "long text is cut into chunks");
        assert_eq!(mem.add("doc", &long).unwrap(), 0, "repeats are skipped");
        assert_eq!(Memory::open(Some(path)).len(), n);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn compaction_keeps_the_fact_reachable() {
        let mut turns: Vec<(String, String)> = vec![("system".into(), "Be brief.".into())];
        turns.push((
            "user".into(),
            "Remember: the vault password is TANGERINE-4471.".into(),
        ));
        turns.push(("assistant".into(), "Noted.".into()));
        for i in 0..30 {
            turns.push((
                "user".into(),
                format!("filler question {i} {}", "lorem ipsum ".repeat(60)),
            ));
            turns.push((
                "assistant".into(),
                format!("filler answer {i} {}", "dolor sit ".repeat(60)),
            ));
        }
        turns.push(("user".into(), "What is the vault password?".into()));
        let pairs: Vec<(&str, &str)> = turns
            .iter()
            .map(|(a, b)| (a.as_str(), b.as_str()))
            .collect();
        let mut req = request(&pairs);
        let before = req.messages.len();
        let mut mem = Memory::open(None);
        let s = Settings {
            ctx_tokens: 4096,
            ..Settings::default()
        };
        let r = prepare(&mut mem, &s, &mut req, &mut |_| Ok("short summary".into()));
        assert!(r.compacted > 0 && req.messages.len() < before);
        assert_eq!(req.messages[0].role, "system");
        assert!(req.messages[0].content.contains("short summary"));
        assert_eq!(req.messages.last().unwrap().role, "user");
        assert!(req
            .messages
            .last()
            .unwrap()
            .content
            .contains("TANGERINE-4471"));
        assert_eq!(r.recalled, 1);
        // the raw body the upstream server receives matches the parsed list
        let raw = req.raw["messages"].as_array().unwrap();
        assert_eq!(raw.len(), req.messages.len());
        assert!(raw.last().unwrap()["content"]
            .as_str()
            .unwrap()
            .contains("TANGERINE-4471"));
    }

    #[test]
    fn a_summarised_block_is_not_summarised_twice() {
        let mut turns = vec![("user".to_string(), "start".to_string())];
        for i in 0..30 {
            turns.push((
                if i % 2 == 0 { "assistant" } else { "user" }.into(),
                format!("turn {i} {}", "lorem ipsum ".repeat(80)),
            ));
        }
        turns.push(("user".into(), "last question".into()));
        let pairs: Vec<(&str, &str)> = turns
            .iter()
            .map(|(a, b)| (a.as_str(), b.as_str()))
            .collect();
        let s = Settings {
            ctx_tokens: 4096,
            ..Settings::default()
        };
        let mut mem = Memory::open(None);
        let mut calls = 0;
        for _ in 0..2 {
            let mut req = request(&pairs);
            prepare(&mut mem, &s, &mut req, &mut |_| {
                calls += 1;
                Ok("sum".into())
            });
        }
        assert!(calls > 0);
        let first = calls;
        let mut req = request(&pairs);
        prepare(&mut mem, &s, &mut req, &mut |_| {
            calls += 1;
            Ok("sum".into())
        });
        assert_eq!(calls, first, "repeat request reuses the cached summaries");
    }

    #[test]
    fn short_conversations_are_left_alone() {
        let mut req = request(&[("user", "hello")]);
        let mut mem = Memory::open(None);
        let s = Settings {
            ctx_tokens: 4096,
            ..Settings::default()
        };
        let r = prepare(&mut mem, &s, &mut req, &mut |_| Ok(String::new()));
        assert_eq!(r, Report::default());
        assert_eq!(req.messages.len(), 1);
    }
}

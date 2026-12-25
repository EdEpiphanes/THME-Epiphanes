// SPDX-License-Identifier: AGPL-3.0-only
//! The OpenAI-compatible HTTP front of an [`Engine`]: `/v1/chat/completions`, `/v1/models`,
//! `/health`. It polls a stop flag so a GUI switch can turn it off.

use super::recipe::Recipe;
use super::rooms::Room;
use super::{parse_request, response_json, stream_delta, stream_end, stream_view, Engine, Think};
use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct HttpConfig {
    pub listen: String,
    /// Require `Authorization: Bearer KEY` when set.
    pub api_key: Option<String>,
    /// Chat only: tools, rooms, vault notes, memory and system routes answer 403. For links
    /// shared with people outside the owner's own devices.
    pub chat_only: bool,
    /// Unix seconds after which every request gets 410 and the server stops. `None`: never.
    pub expires_at: Option<u64>,
    pub default_max_tokens: usize,
    pub max_tokens_cap: usize,
}

impl Default for HttpConfig {
    fn default() -> Self {
        Self {
            listen: "127.0.0.1:8080".into(),
            api_key: None,
            chat_only: false,
            expires_at: None,
            default_max_tokens: 512,
            max_tokens_cap: 4096,
        }
    }
}

type Reply = tiny_http::Response<std::io::Cursor<Vec<u8>>>;

fn text_response(status: u16, mime: &str, body: String) -> Reply {
    let r = tiny_http::Response::from_string(body).with_status_code(status);
    match tiny_http::Header::from_bytes(&b"Content-Type"[..], mime.as_bytes()) {
        Ok(h) => r.with_header(h),
        Err(()) => r,
    }
}

fn json_response(status: u16, body: &Value) -> Reply {
    text_response(status, "application/json", body.to_string())
}

fn log_line(log: &dyn Fn(String), n: u64, c: &super::Completion) {
    log(format!(
        "#{n}: {} prompt tok ({} cached) in {:.0} ms, {} tok ({} thinking, {:.0} ms) + {:.0} ms",
        c.prompt_tokens,
        c.cached_tokens,
        c.prefill_ms,
        c.completion_tokens,
        c.think_tokens,
        c.think_ms,
        c.decode_ms
    ));
}

/// Feeds server-sent events to the HTTP writer as they are produced.
struct EventReader {
    rx: Receiver<Vec<u8>>,
    buf: Vec<u8>,
    at: usize,
}

impl Read for EventReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        while self.at >= self.buf.len() {
            match self.rx.recv() {
                Ok(mut b) => {
                    // shortcut: tiny_http keeps a 1 KiB write buffer that it flushes only when
                    // full, so a short event would wait; a comment pads it past that size.
                    if b.len() < 1100 {
                        b.extend_from_slice(b": ");
                        b.resize(1100, b' ');
                        b.extend_from_slice(b"\n\n");
                    }
                    (self.buf, self.at) = (b, 0)
                }
                Err(_) => return Ok(0),
            }
        }
        let n = out.len().min(self.buf.len() - self.at);
        out[..n].copy_from_slice(&self.buf[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }
}

/// Answers a `stream: true` request token by token. The response is written from a helper
/// thread while this one runs the model; a client that disconnects cancels the generation.
fn stream_reply(
    request: tiny_http::Request,
    engine: &Engine,
    req: super::ChatRequest,
    id: u64,
    log: &dyn Fn(String),
) {
    let (tx, rx) = channel::<Vec<u8>>();
    let mut headers = Vec::new();
    for (k, v) in [
        ("Content-Type", "text/event-stream"),
        ("Cache-Control", "no-cache"),
    ] {
        if let Ok(h) = tiny_http::Header::from_bytes(k.as_bytes(), v.as_bytes()) {
            headers.push(h);
        }
    }
    let writer = std::thread::spawn(move || {
        let body = EventReader {
            rx,
            buf: Vec::new(),
            at: 0,
        };
        let response =
            tiny_http::Response::new(tiny_http::StatusCode(200), headers, body, None, None);
        request.respond(response)
    });
    let cancel = Arc::new(AtomicBool::new(false));
    let (model, thinking) = (engine.name().to_string(), req.think != Think::Off);
    let (mut text, mut sent_r, mut sent_c, mut first) = (String::new(), 0, 0, true);
    let send = |chunk: String| {
        if tx.send(chunk.into_bytes()).is_err() {
            cancel.store(true, Ordering::Relaxed);
        }
    };
    let result = engine.chat_stream(req, Arc::clone(&cancel), |piece| {
        text.push_str(piece);
        let (reasoning, content) = stream_view(&text, thinking);
        for (field, whole, sent) in [
            ("reasoning_content", reasoning, &mut sent_r),
            ("content", content, &mut sent_c),
        ] {
            if let Some(new) = whole.get(*sent..).filter(|n| !n.is_empty()) {
                send(stream_delta(&model, id, field, new, first));
                (*sent, first) = (whole.len(), false);
            }
        }
    });
    match &result {
        Ok(a) => {
            log_line(log, id, &a.completion);
            send(stream_end(&model, id, &a.completion, &a.parsed));
        }
        Err(e) => send(format!(
            "data: {}\n\ndata: [DONE]\n\n",
            json!({"error": {"message": format!("{e:#}")}})
        )),
    }
    drop(tx);
    if let Ok(Err(e)) = writer.join() {
        log(format!("stream ended early: {e}"));
    }
}

/// `POST /v1/memory` `{"text":…, "source":…}` stores text; `POST /v1/memory/search`
/// `{"query":…, "k":…}` returns the best matches. The same store feeds every chat request.
fn memory_reply(engine: &Engine, path: &str, body: &str) -> Reply {
    let Some(mem) = engine.memory() else {
        return json_response(404, &json!({"error": {"message": "memory is turned off"}}));
    };
    let Ok(v) = serde_json::from_str::<Value>(body) else {
        return json_response(400, &json!({"error": {"message": "body must be JSON"}}));
    };
    let mut mem = mem.lock().unwrap_or_else(|p| p.into_inner());
    if path == "/v1/memory/search" {
        let k = v["k"].as_u64().map_or(5, |k| k.min(50) as usize);
        let hits: Vec<Value> = mem
            .search(v["query"].as_str().unwrap_or_default(), k)
            .into_iter()
            .map(|(s, c)| json!({"score": s, "source": c.source, "text": c.text}))
            .collect();
        return json_response(200, &json!({"data": hits}));
    }
    match v["text"].as_str() {
        Some(text) => match mem.add(v["source"].as_str().unwrap_or("note"), text) {
            Ok(n) => json_response(200, &json!({"added": n, "total": mem.len()})),
            Err(e) => json_response(500, &json!({"error": {"message": format!("{e:#}")}})),
        },
        None => json_response(400, &json!({"error": {"message": "`text` is required"}})),
    }
}

/// Lets Bonsai answer in `room` on its own thread: its live output goes into the room as it is
/// produced, then the finished turn, so every watcher sees it work.
pub fn bonsai_reply(
    engine: Engine,
    room: Arc<Room>,
    room_id: String,
    lane: String,
    max_tokens: usize,
) {
    std::thread::spawn(move || {
        let _ = room.push(&lane, "status", "working");
        let (system, specs) = room_agent(&engine, &room_id, &lane);
        let mut msgs = vec![system];
        for (role, text) in room.transcript(&lane) {
            msgs.push(json!({"role": role, "content": text}));
        }
        // the live machine state goes last, so the cached start of the prompt stays valid
        msgs.push(status_line(&engine));
        let _ = agent_loop(
            &engine,
            &room,
            &lane,
            max_tokens,
            msgs,
            &specs,
            MAX_AGENT_ROUNDS,
            false,
        );
    });
}

fn status_line(engine: &Engine) -> Value {
    json!({"role": "user", "content": format!("[system status] {}", engine.tools().system_line())})
}

/// The system message and the tool list of an agent that works in `room_id` as `lane`.
fn room_agent(engine: &Engine, room_id: &str, lane: &str) -> (Value, Vec<Value>) {
    // the room's own instructions come from the vault note rooms/<room>.md
    let room_note = engine
        .memory()
        .map(|m| m.lock().unwrap_or_else(|p| p.into_inner()))
        .and_then(|m| {
            m.vault().map(|v| {
                v.instructions(Some(room_id))
                    .split("Instructions for room")
                    .nth(1)
                    .map(|t| format!("Instructions for room{t}"))
                    .unwrap_or_default()
            })
        })
        .unwrap_or_default();
    let tools = engine.tools().clone();
    let specs: Vec<Value> = tools
        .specs()
        .into_iter()
        .map(|f| json!({"type": "function", "function": f}))
        .collect();
    let preamble = tools.preamble(lane, engine.name());
    let system = json!({"role": "system", "content": format!(
            "{preamble}You are {lane}, one participant in a shared room with people and other AI agents. \
             Each user turn starts with the [name] of whoever wrote it. Answer as yourself, \
             briefly, without a [name] prefix.\n\n\
             Tools first: before doing anything by hand (looking for a folder, a command, the \
             machine's state), check your tool list and call the matching tool. Do not install \
             or download anything. Ask for every independent tool in the same turn, not one per turn. \
             If you repeat the same manual steps a third time, call \
             propose_tool.\n\n{room_note}")});
    (system, specs)
}

/// Runs a recipe in `room` on its own thread: the agent works on the task, then the checks decide.
/// A failed check starts a fresh chat with the same task plus what failed, until the checks pass
/// or the retries run out. The lane ends as `done`, or as an error that names the check.
fn run_recipe(
    engine: Engine,
    room: Arc<Room>,
    room_id: String,
    lane: String,
    max_tokens: usize,
    recipe: Recipe,
) {
    std::thread::spawn(move || {
        let tools = engine.tools().clone();
        let (mut system, specs) = room_agent(&engine, &room_id, &lane);
        if let Some(s) = system["content"].as_str() {
            system["content"] = json!(format!("{s}\n\n{}", recipe.instructions));
        }
        let rounds = recipe.max_rounds(MAX_AGENT_ROUNDS);
        let attempts = 1 + recipe.retry.as_ref().map_or(0, |r| r.max_retries);
        let fail = |why: String| {
            let _ = room.push(&lane, "message", &format!("Recipe failed: {why}"));
            let _ = room.push(&lane, "status", &format!("error: recipe failed: {why}"));
        };
        let mut feedback = String::new();
        for attempt in 1..=attempts {
            let _ = room.push(&lane, "status", "working");
            let msgs = vec![
                system.clone(),
                json!({"role": "user", "content": format!("{}{feedback}", recipe.prompt)}),
                status_line(&engine),
            ];
            if let Err(e) = agent_loop(
                &engine, &room, &lane, max_tokens, msgs, &specs, rounds, false,
            ) {
                return fail(e);
            }
            let Some(retry) = &recipe.retry else {
                let _ = room.push(&lane, "status", "done");
                return;
            };
            let _ = room.push(&lane, "status", "checking");
            let mut failed = None;
            for c in &retry.checks {
                match tools.check(&c.command, retry.check_limit()) {
                    Ok((ok, out)) => {
                        let head: String = out.chars().take(300).collect();
                        let _ =
                            room.push(&lane, "tool", &format!("check `{}` -> {head}", c.command));
                        if !ok {
                            failed = Some((c.command.clone(), out));
                            break;
                        }
                    }
                    Err(e) => return fail(format!("check `{}` could not run: {e}", c.command)),
                }
            }
            let Some((command, out)) = failed else {
                let text = format!("Recipe passed all checks (attempt {attempt} of {attempts}).");
                let _ = room.push(&lane, "message", &text);
                let _ = room.push(&lane, "status", "done");
                return;
            };
            if attempt == attempts {
                return fail(format!("`{command}` still fails after {attempts} attempts"));
            }
            if let Some(undo) = &retry.on_failure {
                match tools.check(undo, retry.on_failure_limit()) {
                    Ok((true, _)) => {}
                    Ok((false, out)) => return fail(format!("on_failure `{undo}`: {out}")),
                    Err(e) => return fail(format!("on_failure `{undo}` could not run: {e}")),
                }
                let _ = room.push(&lane, "tool", &format!("on_failure `{undo}` -> ok"));
            }
            feedback = format!(
                "\n\nAn earlier attempt did not pass the check `{command}`. Look at the current \
                 state of the files first, then fix it. The check printed:\n{out}"
            );
        }
    });
}

/// One agent's turn loop, shared by a room reply and its sub-agents: ask the model, run the
/// tools it calls, repeat until it answers or `max_rounds` run out. Output goes to `lane`; the
/// final text is also returned, or the error. A sub-agent (`sub`) runs read-only tools only
/// and cannot spawn.
#[allow(clippy::too_many_arguments)]
fn agent_loop(
    engine: &Engine,
    room: &Room,
    lane: &str,
    max_tokens: usize,
    mut msgs: Vec<Value>,
    specs: &[Value],
    max_rounds: usize,
    sub: bool,
) -> Result<String, String> {
    let tools = engine.tools().clone();
    let cancel = Arc::new(AtomicBool::new(false));
    let mut outcome = Err(anyhow::anyhow!("no answer"));
    let mut seen: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut retried_bad_call = false;
    let mut subs = 0;
    for round in 0..max_rounds {
        let body = json!({"messages": msgs, "tools": specs});
        // a room event per token floods the log: send about a line at a time, and keep a
        // tool call's markup out of the stream (it shows up as a tool event)
        let mut pending = String::new();
        let mut whole = String::new();
        let answer = parse_request(&body, max_tokens, max_tokens).and_then(|req| {
            engine.chat_stream(req, Arc::clone(&cancel), |piece| {
                whole.push_str(piece);
                if whole.contains("<tool_call") {
                    return;
                }
                pending.push_str(piece);
                if pending.len() >= 80 || pending.contains('\n') {
                    let _ = room.push(lane, "delta", &std::mem::take(&mut pending));
                }
            })
        });
        if !pending.is_empty() && !whole.contains("<tool_call") {
            let _ = room.push(lane, "delta", &pending);
        }
        let a = match answer {
            Ok(a) => a,
            Err(e) => {
                outcome = Err(e);
                break;
            }
        };
        let said = a.parsed.content.trim().to_string();
        if a.parsed.tool_calls.is_empty() {
            if let Some(why) = super::bad_tool_call(&said) {
                // a broken call is a failed call, not an answer: say so, let the model fix it
                // once, and if it still cannot, show the failure instead of hiding it
                let _ = room.push(lane, "tool", &format!("bad tool call: {why}"));
                if !retried_bad_call && round + 1 < max_rounds {
                    retried_bad_call = true;
                    msgs.push(json!({"role": "assistant", "content": said}));
                    msgs.push(json!({"role": "user", "content": format!(
                        "Your tool call could not be run: {why}. Reply again with one valid \
                         <tool_call>{{\"name\": ..., \"arguments\": {{...}}}}</tool_call>, \
                         or answer in plain text.")}));
                    continue;
                }
                outcome = Ok(format!(
                    "{said}\n\n(the tool call above could not be run: {why})"
                ));
                break;
            }
            outcome = Ok(said);
            break;
        }
        if !said.is_empty() {
            let _ = room.push(lane, "message", &said);
        }
        let calls: Vec<Value> = a
            .parsed
            .tool_calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                json!({"id": format!("call{round}_{i}"), "type": "function",
                       "function": {"name": c.name, "arguments": c.arguments.to_string()}})
            })
            .collect();
        msgs.push(json!({"role": "assistant", "content": said, "tool_calls": calls}));
        // several calls in one turn: read-only ones run side by side, anything that changes
        // state runs in order
        let calls_in = &a.parsed.tool_calls;
        let results: Vec<String> = if calls_in.len() > 1
            && calls_in
                .iter()
                .all(|c| super::tools::Toolbox::read_only(&c.name))
        {
            std::thread::scope(|s| {
                let hs: Vec<_> = calls_in
                    .iter()
                    .map(|c| s.spawn(|| tools.call(&c.name, &c.arguments)))
                    .collect();
                hs.into_iter()
                    .map(|h| h.join().unwrap_or_else(|_| "error: tool crashed".into()))
                    .collect()
            })
        } else {
            let mut out = Vec::new();
            for c in calls_in {
                out.push(if c.name == "spawn_agent" && !sub {
                    subs += 1;
                    spawn_sub(
                        engine,
                        room,
                        lane,
                        subs,
                        max_tokens,
                        &msgs[0],
                        specs,
                        &c.arguments,
                    )
                } else if sub && !super::tools::Toolbox::read_only(&c.name) {
                    format!(
                        "error: {} is not allowed for a sub-agent (read-only)",
                        c.name
                    )
                } else {
                    tools.call(&c.name, &c.arguments)
                });
            }
            out
        };
        for (i, (c, result)) in calls_in.iter().zip(results).enumerate() {
            let _ = room.push(lane, "tool", &format!("{}({})", c.name, c.arguments));
            // the same call with the same answer again costs a few tokens, not the text again
            let key = format!("{} {}", c.name, c.arguments);
            // an error repeats in full: the model needs the reason, not a pointer to it
            let result = if seen.get(&key) == Some(&result) {
                if result.starts_with("error") {
                    format!("{result}\nYou already made this exact call and it failed the same way. Do not repeat it: change it or use another tool.")
                } else {
                    "(same result as the last identical call)".to_string()
                }
            } else {
                seen.insert(key, result.clone());
                result
            };
            let head: String = result.chars().take(300).collect();
            let _ = room.push(lane, "tool", &format!("-> {head}"));
            msgs.push(json!({"role": "tool", "tool_call_id": format!("call{round}_{i}"), "content": result}));
        }
        if round + 1 == max_rounds {
            outcome = Ok(format!("(stopped after {max_rounds} tool rounds)"));
        }
    }
    match outcome {
        Ok(text) => {
            if !text.is_empty() {
                let _ = room.push(lane, "message", &text);
            }
            let _ = room.push(lane, "status", "idle");
            Ok(text)
        }
        Err(e) => {
            let _ = room.push(lane, "status", &format!("error: {e:#}"));
            Err(format!("{e:#}"))
        }
    }
}

/// Runs `spawn_agent`: a fresh chat on the same loaded engine, starting from the parent's
/// system message (so the cached prompt start is reused) plus only the task, in lane
/// `<parent>/sub<n>`, with read-only tools. Returns its answer, cut to 2000 characters.
#[allow(clippy::too_many_arguments)]
fn spawn_sub(
    engine: &Engine,
    room: &Room,
    parent: &str,
    n: usize,
    max_tokens: usize,
    system: &Value,
    specs: &[Value],
    args: &Value,
) -> String {
    let Some((task, rounds)) = super::tools::Toolbox::spawn_args(args) else {
        return "error: spawn_agent needs a non-empty `task`".into();
    };
    let lane = format!("{parent}/sub{n}");
    let _ = room.push(&lane, "status", "working");
    let msgs = vec![system.clone(), json!({"role": "user", "content": task})];
    let sub_specs = super::tools::Toolbox::sub_specs(specs);
    let text = agent_loop(
        engine, room, &lane, max_tokens, msgs, &sub_specs, rounds, true,
    )
    .unwrap_or_else(|e| format!("error: {e}"));
    super::tools::Toolbox::clip_sub_result(&text)
}

/// Most tool rounds one room reply may take before it stops.
const MAX_AGENT_ROUNDS: usize = 12;

/// Streams a room's events to the client as server-sent events until it disconnects.
fn follow_room(request: tiny_http::Request, room: Arc<Room>, since: u64) {
    let (tx, rx) = channel::<Vec<u8>>();
    let headers: Vec<_> = [
        ("Content-Type", "text/event-stream"),
        ("Cache-Control", "no-cache"),
    ]
    .iter()
    .filter_map(|(k, v)| tiny_http::Header::from_bytes(k.as_bytes(), v.as_bytes()).ok())
    .collect();
    std::thread::spawn(move || {
        let body = EventReader {
            rx,
            buf: Vec::new(),
            at: 0,
        };
        let _ = request.respond(tiny_http::Response::new(
            tiny_http::StatusCode(200),
            headers,
            body,
            None,
            None,
        ));
    });
    std::thread::spawn(move || {
        let mut seq = since;
        loop {
            let events = room.wait_since(seq, Duration::from_secs(15));
            if events.is_empty() {
                // a heartbeat also notices a client that left
                if tx.send(b": ping\n\n".to_vec()).is_err() {
                    return;
                }
                continue;
            }
            for e in events {
                seq = e.seq;
                if tx
                    .send(format!("data: {}\n\n", e.to_json()).into_bytes())
                    .is_err()
                {
                    return;
                }
            }
        }
    });
}

fn query_param(url: &str, key: &str) -> Option<String> {
    url.split_once('?')?
        .1
        .split('&')
        .find_map(|kv| kv.strip_prefix(key)?.strip_prefix('='))
        .map(str::to_string)
}

/// Routes under `/v1/rooms`. Returns the reply, or `None` when the request was handed to a
/// follower thread that answers it itself.
fn rooms_route(
    engine: &Engine,
    mut request: tiny_http::Request,
    path: &str,
    cfg: &HttpConfig,
) -> Option<(tiny_http::Request, Reply)> {
    let err = |status: u16, msg: &str| json_response(status, &json!({"error": {"message": msg}}));
    let parts: Vec<&str> = path.trim_matches('/').split('/').collect();
    let post = *request.method() == tiny_http::Method::Post;
    let mut body = String::new();
    if post {
        let _ = request.as_reader().read_to_string(&mut body);
    }
    let reply = match (parts.as_slice(), post) {
        (["v1", "rooms"], false) => json_response(200, &json!({"data": engine.rooms().names()})),
        (["v1", "rooms", id], false) => match engine.rooms().get(id) {
            Ok(room) => {
                let lanes: Vec<Value> = room
                    .roster()
                    .into_iter()
                    .map(|(l, s)| json!({"lane": l, "status": s}))
                    .collect();
                json_response(200, &json!({"room": id, "lanes": lanes}))
            }
            Err(e) => err(400, &format!("{e:#}")),
        },
        (["v1", "rooms", id, "events"], false) => match engine.rooms().get(id) {
            Ok(room) => {
                let since = query_param(request.url(), "since")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                if query_param(request.url(), "follow").is_some_and(|f| f == "1") {
                    follow_room(request, room, since);
                    return None;
                }
                let data: Vec<Value> = room.since(since).iter().map(|e| e.to_json()).collect();
                json_response(200, &json!({"data": data}))
            }
            Err(e) => err(400, &format!("{e:#}")),
        },
        // `{"recipe": {…}, "params": {"key": "value"}, "author": …}` starts a recipe
        (["v1", "rooms", id, "recipes"], true) => {
            let (Ok(room), Ok(v)) = (engine.rooms().get(id), serde_json::from_str::<Value>(&body))
            else {
                return Some((request, err(400, "bad room name or JSON body")));
            };
            let params = match &v["params"] {
                Value::Null => Ok(Default::default()),
                p => serde_json::from_value(p.clone())
                    .map_err(|e| format!("`params` must map names to text: {e}")),
            };
            let recipe = params
                .and_then(|p| Recipe::load(&v["recipe"], &p))
                .and_then(|r| {
                    let refused = r.commands().find_map(|c| engine.tools().refuses(c));
                    match refused {
                        Some(why) => Err(format!("a check cannot run on this server: {why}")),
                        None => Ok(r),
                    }
                });
            let author = v["author"].as_str().unwrap_or("guest");
            match recipe {
                Ok(r) => {
                    let said = format!("runs the recipe \"{}\": {}", r.title, r.prompt);
                    match room.push(author, "message", &said) {
                        Ok(seq) => {
                            let max = cfg.default_max_tokens.max(512);
                            let id = (*id).to_string();
                            run_recipe(engine.clone(), room, id, "bonsai".into(), max, r);
                            json_response(200, &json!({"seq": seq}))
                        }
                        Err(e) => err(400, &format!("{e:#}")),
                    }
                }
                Err(e) => err(400, &e),
            }
        }
        (["v1", "rooms", id, tail @ ("events" | "messages")], true) => {
            let (Ok(room), Ok(v)) = (engine.rooms().get(id), serde_json::from_str::<Value>(&body))
            else {
                return Some((request, err(400, "bad room name or JSON body")));
            };
            let lane = v["lane"]
                .as_str()
                .or_else(|| v["author"].as_str())
                .unwrap_or("guest");
            let text = v["text"].as_str().unwrap_or_default();
            let kind = if *tail == "messages" {
                "message"
            } else {
                v["kind"].as_str().unwrap_or("message")
            };
            match room.push(lane, kind, text) {
                Ok(seq) => {
                    // Bonsai answers a message that names it, or one that asks for a reply
                    let bonsai = "bonsai";
                    let asked = v["respond"]
                        .as_bool()
                        .unwrap_or_else(|| text.to_lowercase().contains(&format!("@{bonsai}")));
                    if kind == "message" && lane != bonsai && asked {
                        bonsai_reply(
                            engine.clone(),
                            room,
                            (*id).to_string(),
                            bonsai.into(),
                            cfg.default_max_tokens.max(512),
                        );
                    }
                    json_response(200, &json!({"seq": seq}))
                }
                Err(e) => err(400, &format!("{e:#}")),
            }
        }
        _ => err(404, "not found"),
    };
    Some((request, reply))
}

/// `GET /v1/vault/notes` lists notes, `GET /v1/vault/notes?path=a/b.md` reads one, and
/// `POST /v1/vault/notes` `{"path":…, "text":…, "append":…}` writes one into the markdown vault.
fn vault_reply(engine: &Engine, url: &str, post: bool, body: &str) -> Reply {
    let err = |status: u16, msg: String| json_response(status, &json!({"error": {"message": msg}}));
    let Some(mem) = engine.memory() else {
        return err(404, "memory is turned off".into());
    };
    let mut mem = mem.lock().unwrap_or_else(|p| p.into_inner());
    if post {
        let Ok(v) = serde_json::from_str::<Value>(body) else {
            return err(400, "body must be JSON".into());
        };
        let (Some(path), Some(text)) = (v["path"].as_str(), v["text"].as_str()) else {
            return err(400, "`path` and `text` are required".into());
        };
        return match mem.write_note(path, text, v["append"].as_bool().unwrap_or(false)) {
            Ok(()) => json_response(200, &json!({"written": path})),
            Err(e) => err(400, format!("{e:#}")),
        };
    }
    mem.sync_vault();
    let Some(vault) = mem.vault() else {
        return err(404, "no vault: start the server with --vault FOLDER".into());
    };
    match query_param(url, "path") {
        Some(p) => match vault.read(&p.replace("%2F", "/").replace("%2f", "/")) {
            Ok(text) => json_response(200, &json!({"path": p, "text": text})),
            Err(e) => err(404, format!("{e:#}")),
        },
        None => json_response(200, &json!({"data": vault.list()})),
    }
}

/// Binds the address now, so a busy port fails here rather than inside the serving thread.
pub fn bind(cfg: &HttpConfig) -> Result<tiny_http::Server> {
    tiny_http::Server::http(&cfg.listen).map_err(|e| anyhow!("listen on {}: {e}", cfg.listen))
}

/// Answers requests until `stop` is set. `log` receives one line per chat request.
/// The routes a chat-only (shared) link may use.
pub fn chat_only_allows(path: &str) -> bool {
    matches!(path, "/health" | "/v1/models" | "/v1/chat/completions")
}

pub fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub fn expires_at(now: u64, minutes: u64) -> u64 {
    now.saturating_add(minutes.saturating_mul(60))
}

/// True once `now` has reached the expiry; no expiry never expires.
pub fn is_expired(expires_at: Option<u64>, now: u64) -> bool {
    expires_at.is_some_and(|t| now >= t)
}

pub fn serve(
    server: &tiny_http::Server,
    engine: &Engine,
    cfg: &HttpConfig,
    stop: &AtomicBool,
    log: &dyn Fn(String),
) -> Result<()> {
    let mut counter = 0_u64;
    let mut announced = false;
    while !stop.load(Ordering::Relaxed) {
        let Some(mut request) = server.recv_timeout(Duration::from_millis(250))? else {
            continue;
        };
        if is_expired(cfg.expires_at, now_secs()) {
            let reply = json_response(
                410,
                &json!({"error": {"message": "this shared link has expired"}}),
            );
            let _ = request.respond(reply);
            if !std::mem::replace(&mut announced, true) {
                log("share expired".to_string());
            }
            continue;
        }
        let authorized = cfg.api_key.as_ref().is_none_or(|key| {
            request.headers().iter().any(|h| {
                h.field.equiv("Authorization") && h.value.as_str() == format!("Bearer {key}")
            })
        });
        let path = request.url().split('?').next().unwrap_or("").to_string();
        if authorized && cfg.chat_only && !chat_only_allows(&path) {
            let reply = json_response(
                403,
                &json!({"error": {"message": "this shared link is chat only"}}),
            );
            if let Err(e) = request.respond(reply) {
                log(format!("respond failed: {e}"));
            }
            continue;
        }
        if authorized && path.starts_with("/v1/rooms") {
            // each live follower needs its own thread, so room routes never block the loop
            let Some((req, reply)) = rooms_route(engine, request, &path, cfg) else {
                continue;
            };
            if let Err(e) = req.respond(reply) {
                log(format!("respond failed: {e}"));
            }
            continue;
        }
        let reply = if !authorized {
            json_response(
                401,
                &json!({"error": {"message": "bad or missing API key"}}),
            )
        } else if path == "/health" {
            json_response(200, &json!({"status": "ok"}))
        } else if path == "/v1/models" {
            json_response(
                200,
                &json!({"object": "list", "data": [{"id": engine.name(), "object": "model"}]}),
            )
        } else if path == "/v1/system" {
            let t = engine.tools();
            json_response(
                200,
                &json!({"summary": t.system_line(), "snapshot": t.system()}),
            )
        } else if path == "/v1/services" {
            json_response(200, &json!({"services": engine.tools().services()}))
        } else if path == "/v1/tools" {
            // `?format=text` is the cheap form for cloud models: one line per tool
            if request.url().contains("format=text") {
                text_response(200, "text/plain; charset=utf-8", engine.tools().index())
            } else {
                json_response(200, &json!({"tools": engine.tools().specs()}))
            }
        } else if path == "/v1/tools/call" {
            let mut body = String::new();
            let _ = request.as_reader().read_to_string(&mut body);
            match serde_json::from_str::<Value>(&body) {
                Ok(v) if v["name"].is_string() => json_response(
                    200,
                    &json!({"result": engine.tools().call(v["name"].as_str().unwrap_or(""), &v["arguments"])}),
                ),
                _ => json_response(
                    400,
                    &json!({"error": {"message": "body must be {\"name\": ..., \"arguments\": {...}}"}}),
                ),
            }
        } else if path == "/v1/vault/notes" {
            let url = request.url().to_string();
            let post = *request.method() == tiny_http::Method::Post;
            let mut body = String::new();
            let _ = request.as_reader().read_to_string(&mut body);
            vault_reply(engine, &url, post, &body)
        } else if path == "/v1/memory" || path == "/v1/memory/search" {
            let mut body = String::new();
            let _ = request.as_reader().read_to_string(&mut body);
            memory_reply(engine, &path, &body)
        } else if path == "/v1/chat/completions" {
            counter += 1;
            let mut raw = String::new();
            let parsed = request
                .as_reader()
                .read_to_string(&mut raw)
                .map_err(anyhow::Error::from)
                .and_then(|_| Ok(serde_json::from_str::<Value>(&raw)?))
                .and_then(|b| parse_request(&b, cfg.default_max_tokens, cfg.max_tokens_cap));
            let result = match parsed {
                Ok(req) if req.stream => {
                    stream_reply(request, engine, req, counter, log);
                    continue;
                }
                Ok(req) => engine.chat(req),
                Err(e) => Err(e),
            };
            match result {
                Ok(a) => {
                    log_line(log, counter, &a.completion);
                    json_response(
                        200,
                        &response_json(engine.name(), counter, &a.completion, &a.parsed),
                    )
                }
                Err(e) => json_response(400, &json!({"error": {"message": format!("{e:#}")}})),
            }
        } else {
            json_response(404, &json!({"error": {"message": "not found"}}))
        };
        if let Err(e) = request.respond(reply) {
            log(format!("respond failed: {e}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod chat_only_tests {
    use super::chat_only_allows as ok;

    #[test]
    fn a_chat_only_link_reaches_chat_and_nothing_that_touches_the_owner() {
        assert!(ok("/v1/chat/completions") && ok("/v1/models") && ok("/health"));
        for p in [
            "/v1/tools/call",
            "/v1/tools",
            "/v1/rooms",
            "/v1/rooms/abc/messages",
            "/v1/vault/notes",
            "/v1/memory",
            "/v1/memory/search",
            "/v1/system",
            "/v1/services",
            "/v1/chat/completions/../tools/call",
        ] {
            assert!(!ok(p), "{p} must be closed on a shared link");
        }
    }
}

#[cfg(test)]
mod recipe_tests {
    use super::*;
    use crate::serve::tools::Toolbox;
    use crate::serve::{Backend, Completion, Ctl};
    use std::sync::Mutex;

    /// Says it is done without doing anything, until the prompt names the failed check; then it
    /// writes the file the check wants. Keeps the prompts it saw.
    struct Lazy(Arc<Mutex<Vec<String>>>, bool);
    impl Backend for Lazy {
        fn name(&self) -> &str {
            "lazy"
        }
        fn complete(
            &mut self,
            prompt: &str,
            _: usize,
            _: &Think,
            _: &mut Ctl<'_>,
        ) -> Result<Completion> {
            let mut seen = self.0.lock().unwrap();
            seen.push(prompt.to_string());
            let fix =
                self.1 && prompt.contains("did not pass") && !prompt.contains("<tool_response>");
            let text = if fix {
                "<tool_call>\n{\"name\": \"write_file\", \"arguments\": {\"path\": \"out.txt\", \"text\": \"x\"}}\n</tool_call>"
            } else {
                "All done."
            };
            Ok(Completion {
                text: text.into(),
                ..Completion::default()
            })
        }
    }

    /// Runs a recipe whose check needs `out.txt`; returns the lane's last status and the prompts.
    fn run(name: &str, learns: bool, retries: usize) -> (String, Vec<String>) {
        let dir = std::env::temp_dir().join(format!("thme_recipe_{name}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let log = seen.clone();
        let engine =
            Engine::start_with(move || Ok(Box::new(Lazy(log, learns)) as Box<dyn Backend>))
                .unwrap()
                .with_tools(Toolbox::new(
                    Some(dir.clone()),
                    &["git hash-object".into()],
                    true,
                ));
        let recipe = Recipe::load(
            &json!({"title": "t", "prompt": "Write out.txt", "retry": {"max_retries": retries,
                "checks": [{"type": "shell", "command": "git hash-object out.txt"}]}}),
            &Default::default(),
        )
        .unwrap();
        let room = engine.rooms().get("r").unwrap();
        run_recipe(
            engine,
            room.clone(),
            "r".into(),
            "bonsai".into(),
            64,
            recipe,
        );
        let end = std::time::Instant::now() + Duration::from_secs(30);
        let status = loop {
            let s = room.roster().into_iter().find(|(l, _)| l == "bonsai");
            match s {
                Some((_, s)) if s == "done" || s.starts_with("error") => break s,
                _ if std::time::Instant::now() > end => break "timed out".into(),
                _ => std::thread::sleep(Duration::from_millis(20)),
            }
        };
        let _ = std::fs::remove_dir_all(&dir);
        let prompts = seen.lock().unwrap().clone();
        (status, prompts)
    }

    #[test]
    fn a_failed_check_is_fed_back_and_the_retry_passes() {
        let (status, prompts) = run("learns", true, 2);
        assert_eq!(status, "done");
        assert!(!prompts[0].contains("did not pass"));
        assert!(prompts[1].contains("did not pass the check `git hash-object out.txt`"));
    }

    #[test]
    fn claiming_success_does_not_pass_when_the_check_keeps_failing() {
        let (status, prompts) = run("lies", false, 1);
        assert!(status.contains("still fails after 2 attempts"), "{status}");
        assert_eq!(prompts.len(), 2);
    }
}

#[cfg(test)]
mod expiry_tests {
    use super::*;
    use crate::serve::{Backend, Completion, Ctl};
    use std::io::{Read, Write};

    struct Mute;
    impl Backend for Mute {
        fn name(&self) -> &str {
            "mute"
        }
        fn complete(
            &mut self,
            _: &str,
            _: usize,
            _: &Think,
            _: &mut Ctl<'_>,
        ) -> Result<Completion> {
            Ok(Completion::default())
        }
    }

    #[test]
    fn expiry_check_uses_the_injected_clock() {
        assert!(!is_expired(None, u64::MAX));
        assert!(!is_expired(Some(100), 99));
        assert!(is_expired(Some(100), 100) && is_expired(Some(100), 101));
        assert_eq!(expires_at(10, 2), 130);
    }

    fn get(addr: &str, path: &str) -> String {
        let mut s = std::net::TcpStream::connect(addr).unwrap();
        let _ = write!(
            s,
            "GET {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n"
        );
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        out
    }

    #[test]
    fn an_expired_share_answers_410_and_logs_once() {
        let engine = Engine::start_with(|| Ok(Box::new(Mute) as Box<dyn Backend>)).unwrap();
        let mut cfg = HttpConfig {
            listen: "127.0.0.1:0".into(),
            expires_at: Some(0),
            ..HttpConfig::default()
        };
        let server = bind(&cfg).unwrap();
        let addr = server.server_addr().to_string();
        cfg.listen = addr.clone();
        let stop = Arc::new(AtomicBool::new(false));
        let logs = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let (flag, sink) = (stop.clone(), logs.clone());
        let t = std::thread::spawn(move || {
            serve(&server, &engine, &cfg, &flag, &|l| {
                if let Ok(mut v) = sink.lock() {
                    v.push(l);
                }
            })
        });
        for _ in 0..2 {
            assert!(get(&addr, "/health").contains(" 410 "));
        }
        stop.store(true, Ordering::Relaxed);
        assert!(t.join().is_ok());
        let v = logs.lock().map(|v| v.clone()).unwrap_or_default();
        assert_eq!(v, vec!["share expired".to_string()]);
    }
}

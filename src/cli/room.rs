// SPDX-License-Identifier: AGPL-3.0-only
//! `thme room`: join the shared master chat of a running `thme serve`. `watch` follows every
//! participant's live output, `say` posts a message (add `--ask` to have Bonsai answer), `post`
//! sends a status or a piece of live output from an agent.

use anyhow::{Context, Result};
use clap::{Args, Subcommand};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::io::{BufRead, Write};

#[derive(Args, Debug)]
pub struct RoomArgs {
    #[command(subcommand)]
    pub command: RoomCommand,
}

#[derive(Subcommand, Debug)]
pub enum RoomCommand {
    /// Follow a room live: every lane's output as it is written, with status changes
    Watch {
        room: String,
        /// Server address (`thme serve --listen`)
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        /// Start after this event number (0 = replay the whole room)
        #[arg(long, default_value_t = 0)]
        since: u64,
        /// API key, if the server needs one
        #[arg(long)]
        key: Option<String>,
    },
    /// Post a message to a room; naming @bonsai (or --ask) makes Bonsai answer
    Say {
        room: String,
        text: String,
        /// Who is speaking
        #[arg(long = "as", default_value = "guest")]
        lane: String,
        /// Ask Bonsai to answer even without naming it
        #[arg(long)]
        ask: bool,
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        #[arg(long)]
        key: Option<String>,
    },
    /// Run a task recipe (Goose recipe format, JSON): Bonsai works on it in the room, the recipe's
    /// checks decide whether it passed, and a failed check is retried. Follow it with `watch`
    Recipe {
        room: String,
        /// Recipe file
        file: std::path::PathBuf,
        /// A recipe parameter, `key=value`; repeat for more
        #[arg(long = "param", value_name = "KEY=VALUE")]
        params: Vec<String>,
        /// Who is asking
        #[arg(long = "as", default_value = "guest")]
        lane: String,
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        #[arg(long)]
        key: Option<String>,
    },
    /// Post a status (`working`, `idle`, `blocked`, `done`) or live output from an agent lane
    Post {
        room: String,
        /// `status`, `delta` or `tool`
        kind: String,
        text: String,
        #[arg(long = "as", default_value = "agent")]
        lane: String,
        #[arg(long, default_value = "http://127.0.0.1:8080")]
        url: String,
        #[arg(long)]
        key: Option<String>,
    },
}

fn send(url: &str, key: &Option<String>, path: &str, body: &Value) -> Result<Value> {
    let agent = ureq::Agent::new_with_defaults();
    let mut r = agent
        .post(format!("{}{path}", url.trim_end_matches('/')))
        .config()
        .http_status_as_error(false)
        .build()
        .header("Content-Type", "application/json");
    if let Some(k) = key {
        r = r.header("Authorization", &format!("Bearer {k}"));
    }
    let mut resp = r
        .send(body.to_string())
        .context("cannot reach thme serve")?;
    let text = resp.body_mut().read_to_string()?;
    if !resp.status().is_success() {
        let v: Value = serde_json::from_str(&text).unwrap_or_default();
        anyhow::bail!(
            "thme serve answered {}: {}",
            resp.status(),
            v["error"]["message"].as_str().unwrap_or(&text)
        );
    }
    Ok(serde_json::from_str(&text)?)
}

pub fn execute(args: RoomArgs) -> Result<()> {
    match args.command {
        RoomCommand::Say {
            room,
            text,
            lane,
            ask,
            url,
            key,
        } => {
            let mut body = json!({"author": lane, "text": text});
            if ask {
                body["respond"] = json!(true);
            }
            let v = send(&url, &key, &format!("/v1/rooms/{room}/messages"), &body)?;
            println!("{v}");
        }
        RoomCommand::Recipe {
            room,
            file,
            params,
            lane,
            url,
            key,
        } => {
            let text = std::fs::read_to_string(&file)
                .with_context(|| format!("cannot read {}", file.display()))?;
            let recipe: Value = serde_json::from_str(&text)
                .with_context(|| format!("{} is not JSON", file.display()))?;
            let mut given = serde_json::Map::new();
            for p in &params {
                let (k, v) = p
                    .split_once('=')
                    .with_context(|| format!("`{p}` is not KEY=VALUE"))?;
                given.insert(k.to_string(), json!(v));
            }
            let body = json!({"author": lane, "recipe": recipe, "params": given});
            let v = send(&url, &key, &format!("/v1/rooms/{room}/recipes"), &body)?;
            println!("{v}");
        }
        RoomCommand::Post {
            room,
            kind,
            text,
            lane,
            url,
            key,
        } => {
            let body = json!({"lane": lane, "kind": kind, "text": text});
            let v = send(&url, &key, &format!("/v1/rooms/{room}/events"), &body)?;
            println!("{v}");
        }
        RoomCommand::Watch {
            room,
            url,
            since,
            key,
        } => watch(&room, &url, since, &key)?,
    }
    Ok(())
}

/// Prints events as they arrive. Live output of a lane continues on one line; a lane that
/// streamed its reply is not printed again when the finished message arrives.
fn watch(room: &str, url: &str, since: u64, key: &Option<String>) -> Result<()> {
    let agent = ureq::Agent::new_with_defaults();
    let mut r = agent.get(format!(
        "{}/v1/rooms/{room}/events?follow=1&since={since}",
        url.trim_end_matches('/')
    ));
    if let Some(k) = key {
        r = r.header("Authorization", &format!("Bearer {k}"));
    }
    let mut resp = r.call().context("cannot reach thme serve")?;
    let mut out = std::io::stdout();
    let (mut open_lane, mut streamed) = (String::new(), HashSet::new());
    for line in std::io::BufReader::new(resp.body_mut().as_reader()).lines() {
        let line = line?;
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let Ok(e) = serde_json::from_str::<Value>(data.trim()) else {
            continue;
        };
        let (lane, kind, text) = (
            e["lane"].as_str().unwrap_or("?"),
            e["kind"].as_str().unwrap_or(""),
            e["text"].as_str().unwrap_or(""),
        );
        if kind != "delta" && !open_lane.is_empty() {
            writeln!(out)?;
            open_lane.clear();
        }
        match kind {
            "delta" => {
                if open_lane != lane {
                    if !open_lane.is_empty() {
                        writeln!(out)?;
                    }
                    write!(out, "[{lane}] ")?;
                    open_lane = lane.to_string();
                }
                streamed.insert(lane.to_string());
                write!(out, "{text}")?;
            }
            "message" if streamed.remove(lane) => {}
            "message" => writeln!(out, "[{lane}] {text}")?,
            "status" => writeln!(out, "-- {lane}: {text}")?,
            _ => writeln!(out, "[{lane}] ({kind}) {text}")?,
        }
        out.flush()?;
    }
    Ok(())
}

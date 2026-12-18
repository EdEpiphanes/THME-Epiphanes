// SPDX-License-Identifier: AGPL-3.0-only
//! Eyes for the room agents: `look(image)` asks a small local vision model to describe a picture,
//! so the main model never has to hold pixels in its context. The vision model runs as its own
//! llama-server, started on the first call and stopped with THME (see `procs`).

use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use base64::Engine as _;
use serde_json::{json, Value};

/// Largest image sent, in bytes. Bigger pictures are refused so one call cannot stall the model.
const MAX_IMAGE: u64 = 8 * 1024 * 1024;

/// The vision server stops after this long unused, so it holds no memory between calls.
const IDLE: Duration = Duration::from_secs(120);

/// The smallest vision model (a `.gguf` with "vl" in its name) under `dirs` (three levels deep),
/// with its `mmproj` projector from the same folder. Small on purpose: it runs under the main
/// model, which can ask again with a sharper question when the answer is weak.
pub fn find_vision(dirs: &[PathBuf]) -> Option<(PathBuf, PathBuf)> {
    fn walk(dir: &Path, depth: u8, out: &mut Vec<(u64, PathBuf)>) {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().to_lowercase();
            if p.is_dir() {
                if depth > 0 {
                    walk(&p, depth - 1, out);
                }
            } else if name.ends_with(".gguf") && name.contains("vl") && !name.starts_with("mmproj")
            {
                out.push((e.metadata().map_or(u64::MAX, |m| m.len()), p));
            }
        }
    }
    let mut found = Vec::new();
    for d in dirs {
        walk(d, 3, &mut found);
    }
    // smallest file first; between equals the plainer (shorter) name, not an "-Extract" variant
    found.sort_by_key(|(size, p)| (*size, p.to_string_lossy().len()));
    for (_, model) in found {
        let name = model.file_name()?.to_string_lossy().to_lowercase();
        let key = ["-q4", "-q5", "-q6", "-q8", "-f16", "-bf16", ".gguf"]
            .iter()
            .filter_map(|q| name.find(q))
            .min()
            .map(|i| &name[..i])?;
        let mut projectors: Vec<PathBuf> = std::fs::read_dir(model.parent()?)
            .ok()?
            .flatten()
            .filter(|e| {
                let n = e.file_name().to_string_lossy().to_lowercase();
                n.starts_with("mmproj") && n.contains(key)
            })
            .map(|e| e.path())
            .collect();
        projectors.sort_by_key(|p| p.to_string_lossy().len());
        if let Some(mm) = projectors.into_iter().next() {
            return Some((model, mm));
        }
    }
    None
}

/// A small vision model behind a lazily started llama-server.
pub struct Vision {
    exe: PathBuf,
    model: PathBuf,
    mmproj: PathBuf,
    port: u16,
    server: Arc<Mutex<Option<Child>>>,
    last_used: Arc<Mutex<Instant>>,
}

impl Vision {
    pub fn new(exe: PathBuf, model: PathBuf, mmproj: PathBuf, port: u16) -> Self {
        Self {
            exe,
            model,
            mmproj,
            port,
            server: Arc::new(Mutex::new(None)),
            last_used: Arc::new(Mutex::new(Instant::now())),
        }
    }

    /// What the model sees in `image`, answering `question` (a default description when empty).
    pub fn describe(&self, image: &Path, question: &str) -> Result<String, String> {
        *self.last_used.lock().unwrap_or_else(|p| p.into_inner()) = Instant::now();
        let size = std::fs::metadata(image).map_err(|e| e.to_string())?.len();
        if size > MAX_IMAGE {
            return Err(format!("image is {size} bytes; the limit is {MAX_IMAGE}"));
        }
        let mime = match image.extension().and_then(|e| e.to_str()) {
            Some("png") => "image/png",
            Some("jpg" | "jpeg") => "image/jpeg",
            Some("webp") => "image/webp",
            _ => return Err("only png, jpg and webp images".into()),
        };
        let bytes = std::fs::read(image).map_err(|e| e.to_string())?;
        let data = base64::engine::general_purpose::STANDARD.encode(bytes);
        self.ensure_running()?;
        let q = if question.trim().is_empty() {
            "Describe this image in two or three short sentences."
        } else {
            question
        };
        let body = json!({
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": q},
                {"type": "image_url", "image_url": {"url": format!("data:{mime};base64,{data}")}}
            ]}],
            "max_tokens": 300,
            "temperature": 0
        });
        let agent = ureq::Agent::new_with_defaults();
        let mut resp = agent
            .post(&format!(
                "http://127.0.0.1:{}/v1/chat/completions",
                self.port
            ))
            .header("Content-Type", "application/json")
            .send(body.to_string())
            .map_err(|e| e.to_string())?;
        let v: Value = serde_json::from_str(
            &resp
                .body_mut()
                .read_to_string()
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
        v["choices"][0]["message"]["content"]
            .as_str()
            .map(|s| s.trim().to_string())
            .ok_or_else(|| "the vision model returned no text".into())
    }

    fn ensure_running(&self) -> Result<(), String> {
        let mut server = self.server.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(c) = server.as_mut() {
            if matches!(c.try_wait(), Ok(None)) {
                return Ok(());
            }
        }
        let child = Command::new(&self.exe)
            .arg("-m")
            .arg(&self.model)
            .arg("--mmproj")
            .arg(&self.mmproj)
            .args(["--host", "127.0.0.1", "--port", &self.port.to_string()])
            .args(["-ngl", "99", "-c", "4096"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("cannot start the vision model: {e}"))?;
        super::procs::adopt(&child);
        *server = Some(child);
        // stop the server after IDLE without a call; the next call starts it again
        let (srv, last) = (Arc::clone(&self.server), Arc::clone(&self.last_used));
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_secs(10));
            let idle = last.lock().unwrap_or_else(|p| p.into_inner()).elapsed() > IDLE;
            let mut s = srv.lock().unwrap_or_else(|p| p.into_inner());
            let Some(c) = s.as_mut() else { break };
            if idle {
                let _ = c.kill();
                let _ = c.wait();
                *s = None;
                break;
            }
        });
        let agent = ureq::Agent::new_with_defaults();
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(90) {
            if agent
                .get(&format!("http://127.0.0.1:{}/health", self.port))
                .call()
                .is_ok()
            {
                return Ok(());
            }
            if let Some(c) = server.as_mut() {
                if let Ok(Some(s)) = c.try_wait() {
                    return Err(format!("the vision model exited early ({s})"));
                }
            }
            std::thread::sleep(Duration::from_millis(300));
        }
        Err("the vision model did not become ready in 90 s".into())
    }
}

impl Drop for Vision {
    fn drop(&mut self) {
        if let Some(c) = self
            .server
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_mut()
        {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_smallest_vision_model_with_its_projector() {
        let d = std::env::temp_dir().join("thme-find-vision");
        let _ = std::fs::remove_dir_all(&d);
        let sub = d.join("liquid");
        std::fs::create_dir_all(&sub).unwrap();
        let w = |n: &str, len: usize| std::fs::write(sub.join(n), vec![0_u8; len]).unwrap();
        w("LFM2.5-VL-3B-Q4_K_M.gguf", 300);
        w("LFM2.5-VL-450M-Q4_K_M.gguf", 100);
        w("LFM2.5-VL-450M-Extract-Q4_K_M.gguf", 100);
        w("mmproj-LFM2.5-VL-3B-Q8_0.gguf", 50);
        w("mmproj-LFM2.5-VL-450m-Q8_0.gguf", 20);
        w("LFM2.5-1.2B-Instruct-Q4_K_M.gguf", 10); // not a vision model
        let (m, p) = find_vision(std::slice::from_ref(&d)).unwrap();
        assert!(m.ends_with("LFM2.5-VL-450M-Q4_K_M.gguf"));
        assert!(p.ends_with("mmproj-LFM2.5-VL-450m-Q8_0.gguf"));
        assert!(find_vision(&[d.join("nothing")]).is_none());
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn refuses_unknown_types_and_missing_files() {
        let v = Vision::new("none".into(), "m".into(), "p".into(), 1);
        assert!(v.describe(Path::new("no/such.png"), "").is_err());
        let d = std::env::temp_dir().join("thme-senses-test.txt");
        std::fs::write(&d, "x").unwrap();
        assert!(v.describe(&d, "").unwrap_err().contains("png, jpg"));
        let _ = std::fs::remove_file(d);
    }
}

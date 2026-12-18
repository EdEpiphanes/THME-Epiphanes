// SPDX-License-Identifier: AGPL-3.0-only
//! ComfyUI inside THME. The portable ComfyUI the owner already has runs as a hidden local server
//! (no browser tab) that starts on the first `comfy_run` and stops after a quiet spell, so its
//! models do not sit in VRAM next to the main model. A workflow is a ComfyUI "API format" JSON
//! file; string values of the form `{name}` are filled from the call's inputs.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};

use super::lazy::LazyServer;

const PORT: u16 = 8188;
/// ComfyUI stays loaded this long after the last call (a model load is slow).
const IDLE: Duration = Duration::from_secs(300);
const BOOT: Duration = Duration::from_secs(180);
/// How long one `comfy_run` waits for its images before returning the job id.
const WAIT: Duration = Duration::from_secs(600);

/// The portable ComfyUI folder (it holds `python_embeded` and `ComfyUI/main.py`) under `dirs`,
/// three levels deep.
pub fn find_comfy(dirs: &[PathBuf]) -> Option<PathBuf> {
    fn is_comfy(d: &Path) -> bool {
        d.join("python_embeded/python.exe").is_file() && d.join("ComfyUI/main.py").is_file()
    }
    fn walk(d: &Path, depth: u8) -> Option<PathBuf> {
        if is_comfy(d) {
            return Some(d.to_path_buf());
        }
        if depth == 0 {
            return None;
        }
        std::fs::read_dir(d)
            .ok()?
            .flatten()
            .filter(|e| e.path().is_dir())
            .find_map(|e| walk(&e.path(), depth - 1))
    }
    dirs.iter().find_map(|d| walk(d, 3))
}

/// Replaces string values `{name}` by the matching input, recursively. A whole-string slot takes
/// the input's own type (a number stays a number); a slot inside longer text is spliced as text.
pub fn fill(v: &mut Value, inputs: &Map<String, Value>) {
    match v {
        Value::String(s) => {
            if let Some(name) = s.strip_prefix('{').and_then(|r| r.strip_suffix('}')) {
                if let Some(x) = inputs.get(name) {
                    *v = x.clone();
                }
            } else if s.contains('{') {
                for (k, x) in inputs {
                    let text = x.as_str().map_or_else(|| x.to_string(), str::to_string);
                    *s = s.replace(&format!("{{{k}}}"), &text);
                }
            }
        }
        Value::Array(a) => a.iter_mut().for_each(|x| fill(x, inputs)),
        Value::Object(o) => o.values_mut().for_each(|x| fill(x, inputs)),
        _ => {}
    }
}

pub struct Comfy {
    dir: PathBuf,
    server: LazyServer,
}

impl Comfy {
    pub fn new(dir: PathBuf) -> Self {
        let args = [
            "-s".into(),
            "ComfyUI/main.py".into(),
            "--windows-standalone-build".into(),
            "--listen".into(),
            "127.0.0.1".into(),
            "--port".into(),
            "{port}".into(),
            "--disable-auto-launch".into(),
        ];
        let server = LazyServer::new(
            "comfyui",
            dir.join("python_embeded/python.exe"),
            args.into(),
            Some(dir.clone()),
            PORT,
            "/system_stats",
            IDLE,
            BOOT,
        );
        Self { dir, server }
    }

    pub fn status(&self) -> String {
        self.server.status()
    }

    /// Frees ComfyUI's VRAM now.
    pub fn stop(&self) {
        self.server.stop();
    }

    /// Queues `workflow`, waits for it and copies the images it made into `out_dir`. Returns the
    /// file names, or the job id when it is still running after [`WAIT`].
    pub fn run(&self, workflow: Value, out_dir: &Path) -> Result<String, String> {
        self.server.ensure()?;
        let agent = ureq::Agent::new_with_defaults();
        let mut resp = agent
            .post(&self.server.url("/prompt"))
            .header("Content-Type", "application/json")
            .send(json!({"prompt": workflow}).to_string())
            .map_err(|e| format!("ComfyUI refused the workflow: {e}"))?;
        let queued: Value = read_json(&mut resp)?;
        let id = queued["prompt_id"]
            .as_str()
            .ok_or("ComfyUI returned no prompt_id")?
            .to_string();
        let start = Instant::now();
        while start.elapsed() < WAIT {
            self.server.touch();
            std::thread::sleep(Duration::from_secs(1));
            let Ok(mut r) = agent
                .get(&self.server.url(&format!("/history/{id}")))
                .call()
            else {
                continue;
            };
            let hist = read_json(&mut r)?;
            let Some(entry) = hist.get(&id) else { continue };
            let status = entry["status"]["status_str"].as_str().unwrap_or("");
            if status == "error" {
                return Err(format!("ComfyUI failed: {}", entry["status"]["messages"]));
            }
            if entry["status"]["completed"].as_bool() == Some(true) {
                return self.collect(entry, out_dir);
            }
        }
        Ok(format!("still running, prompt_id {id}"))
    }

    fn collect(&self, entry: &Value, out_dir: &Path) -> Result<String, String> {
        std::fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
        let mut names = Vec::new();
        for node in entry["outputs"]
            .as_object()
            .into_iter()
            .flat_map(Map::values)
        {
            for img in node["images"].as_array().into_iter().flatten() {
                let (Some(file), sub) = (img["filename"].as_str(), img["subfolder"].as_str())
                else {
                    continue;
                };
                // a name from the server must stay a plain file name
                if file.contains(['/', '\\']) || file.starts_with('.') {
                    continue;
                }
                let kind = if img["type"].as_str() == Some("temp") {
                    "temp"
                } else {
                    "output"
                };
                let from = self
                    .dir
                    .join("ComfyUI")
                    .join(kind)
                    .join(sub.unwrap_or("").trim_matches(['/', '\\']))
                    .join(file);
                std::fs::copy(&from, out_dir.join(file))
                    .map_err(|e| format!("{}: {e}", from.display()))?;
                names.push(file.to_string());
            }
        }
        Ok(if names.is_empty() {
            "finished with no images".into()
        } else {
            format!("images: {}", names.join(", "))
        })
    }
}

fn read_json(resp: &mut ureq::http::Response<ureq::Body>) -> Result<Value, String> {
    serde_json::from_str(
        &resp
            .body_mut()
            .read_to_string()
            .map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_keep_their_type_or_splice_into_text() {
        let mut wf =
            json!({"3": {"inputs": {"seed": "{seed}", "text": "a {thing} at {time}", "n": 4}}});
        let inputs = json!({"seed": 42, "thing": "tower", "time": "dusk"});
        fill(&mut wf, inputs.as_object().unwrap());
        assert_eq!(wf["3"]["inputs"]["seed"], json!(42));
        assert_eq!(wf["3"]["inputs"]["text"], json!("a tower at dusk"));
        assert_eq!(wf["3"]["inputs"]["n"], json!(4));
    }

    #[test]
    fn finds_a_portable_install_and_nothing_else() {
        let d = std::env::temp_dir().join("thme-find-comfy");
        let _ = std::fs::remove_dir_all(&d);
        let c = d.join("apps/comfy/ComfyUI_windows_portable");
        std::fs::create_dir_all(c.join("python_embeded")).unwrap();
        std::fs::create_dir_all(c.join("ComfyUI")).unwrap();
        std::fs::write(c.join("python_embeded/python.exe"), "").unwrap();
        std::fs::write(c.join("ComfyUI/main.py"), "").unwrap();
        assert_eq!(find_comfy(std::slice::from_ref(&d)), Some(c));
        assert_eq!(find_comfy(&[d.join("missing")]), None);
        let _ = std::fs::remove_dir_all(d);
    }
}

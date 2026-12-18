// SPDX-License-Identifier: MIT OR Apache-2.0
//! Finding PolyStrata run configs, so a model can be chosen by name instead of a long path.
//!
//! PolyStrata keeps one `strata-<model>.json` run config per model in its `terminal` folder.

use std::path::{Path, PathBuf};

/// The run configs in a PolyStrata checkout, sorted by name.
pub fn run_configs(dir: &Path) -> Vec<PathBuf> {
    let mut found = Vec::new();
    for folder in [dir.join("terminal"), dir.to_path_buf()] {
        let Ok(entries) = std::fs::read_dir(&folder) else {
            continue;
        };
        for entry in entries.filter_map(Result::ok) {
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_lowercase();
            if name.starts_with("strata-") && name.ends_with(".json") {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

/// A run config from a file path, or from a name that matches one config under `dir`
/// (case-insensitive part of the file name, for example `medgemma-2-26b`).
pub fn resolve(dir: Option<&Path>, name: &str) -> Result<PathBuf, String> {
    let as_path = Path::new(name);
    if as_path.is_file() {
        return Ok(as_path.to_path_buf());
    }
    let dir = dir.ok_or_else(|| {
        format!("'{name}' is not a file: pass --strata-dir (or set THME_POLYSTRATA_DIR) to pick a model by name")
    })?;
    let want = name.to_lowercase();
    let all = run_configs(dir);
    let hits: Vec<&PathBuf> = all
        .iter()
        .filter(|p| {
            p.file_name()
                .is_some_and(|n| n.to_string_lossy().to_lowercase().contains(&want))
        })
        .collect();
    let names = |v: &[&PathBuf]| {
        v.iter()
            .filter_map(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned()))
            .collect::<Vec<_>>()
            .join(", ")
    };
    match hits.as_slice() {
        [one] => Ok((*one).clone()),
        [] => Err(format!(
            "no PolyStrata run config matches '{name}' in {} (found: {})",
            dir.display(),
            names(&all.iter().collect::<Vec<_>>())
        )),
        many => Err(format!("'{name}' matches several: {}", names(many))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_resolve_to_one_config_or_say_why_not() {
        let dir = std::env::temp_dir().join(format!("thme-strata-cfg-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("terminal")).unwrap();
        for f in [
            "strata-gemma-a.json",
            "strata-gemma-b.json",
            "strata-qwen.json",
            "other.json",
        ] {
            std::fs::write(dir.join("terminal").join(f), "{}").unwrap();
        }
        assert_eq!(run_configs(&dir).len(), 3);
        assert!(resolve(Some(&dir), "QWEN")
            .unwrap()
            .ends_with("strata-qwen.json"));
        assert!(resolve(Some(&dir), "gemma")
            .unwrap_err()
            .contains("several"));
        assert!(resolve(Some(&dir), "llama").unwrap_err().contains("found:"));
        assert!(resolve(None, "x").unwrap_err().contains("--strata-dir"));
        let _ = std::fs::remove_dir_all(dir);
    }
}

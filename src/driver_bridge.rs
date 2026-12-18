// SPDX-License-Identifier: AGPL-3.0-only
//! Read-only bridge to the open-source `nvdriver` Linux kernel module (MIT,
//! github.com/nvdriver/nvdriver). No code is copied from it and THME never loads, patches or
//! configures the module: it only reads what the module already publishes under `/sys`.
//! Attribute names come from the project's README and are unverified on hardware.

use std::fs;
use std::path::Path;

#[derive(Debug, Default, PartialEq)]
pub struct HwmonGpu {
    pub temp_c: Option<f32>,
    pub power_w: Option<f32>,
    pub gpc_mhz: Option<u32>,
    pub mem_mhz: Option<u32>,
    pub gpu_util_pct: Option<u32>,
}

#[derive(Debug, Default, PartialEq)]
pub struct DriverStatus {
    /// `nvidia_rs` is loaded.
    pub loaded: bool,
    pub gpus: Vec<HwmonGpu>,
}

fn num<T: std::str::FromStr>(dir: &Path, file: &str) -> Option<T> {
    fs::read_to_string(dir.join(file)).ok()?.trim().parse().ok()
}

/// Probes `sys_root` (normally `/sys`). A missing module or directory is a normal "not
/// present" answer, never an error.
pub fn probe(sys_root: &Path) -> DriverStatus {
    let loaded = sys_root.join("module/nvidia_rs").is_dir();
    let mut gpus = Vec::new();
    if let Ok(dirs) = fs::read_dir(sys_root.join("class/hwmon")) {
        let mut dirs: Vec<_> = dirs.flatten().map(|e| e.path()).collect();
        dirs.sort();
        for d in dirs {
            let name = fs::read_to_string(d.join("name")).unwrap_or_default();
            if !name.trim().to_lowercase().contains("nvidia") {
                continue;
            }
            gpus.push(HwmonGpu {
                temp_c: num::<f32>(&d, "temp1_input").map(|m| m / 1000.0),
                power_w: num::<f32>(&d, "power1_average").map(|u| u / 1e6),
                gpc_mhz: num(&d, "gpc_clock_mhz"),
                mem_mhz: num(&d, "mem_clock_mhz"),
                gpu_util_pct: num(&d, "gpu_util_pct"),
            });
        }
    }
    DriverStatus { loaded, gpus }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_tree_means_not_present() {
        assert_eq!(probe(Path::new("no/such/dir")), DriverStatus::default());
    }

    #[test]
    fn reads_fake_sysfs_and_skips_other_sensors() {
        let root = std::env::temp_dir().join(format!("thme-bridge-{}", std::process::id()));
        let w = |p: &str, v: &str| {
            let f = root.join(p);
            fs::create_dir_all(f.parent().unwrap()).unwrap();
            fs::write(f, v).unwrap();
        };
        w("module/nvidia_rs/x", "");
        w("class/hwmon/hwmon0/name", "nvidia_rs\n");
        w("class/hwmon/hwmon0/temp1_input", "65500\n");
        w("class/hwmon/hwmon0/power1_average", "250000000\n");
        w("class/hwmon/hwmon0/gpc_clock_mhz", "1410\n");
        w("class/hwmon/hwmon1/name", "coretemp\n");
        w("class/hwmon/hwmon1/temp1_input", "40000\n");
        let s = probe(&root);
        fs::remove_dir_all(&root).unwrap();
        assert!(s.loaded);
        assert_eq!(s.gpus.len(), 1);
        assert_eq!(s.gpus[0].temp_c, Some(65.5));
        assert_eq!(s.gpus[0].power_w, Some(250.0));
        assert_eq!(s.gpus[0].gpc_mhz, Some(1410));
        assert_eq!(s.gpus[0].mem_mhz, None);
    }
}

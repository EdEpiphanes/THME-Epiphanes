// SPDX-License-Identifier: AGPL-3.0-only
#![cfg(any(target_os = "windows", target_os = "linux"))]
//! Packed P4 matrix-vector kernel against the f32 product of the dequantised weights. Needs a CUDA GPU:
//! `cargo test --release --test test_p4_gemv_gpu -- --ignored`
use thme::exporter::p4::{pack_p4, unpack_p4};
use thme::inference::gpu::cuda::CudaContext;

fn lcg(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 33) as f32 / 2_147_483_648.0) - 1.0
}

/// A matrix on the P4 grid: per 1,024-weight group four radii, 16 angles.
fn on_grid(n: usize, seed: &mut u64) -> Vec<f32> {
    let mut w = vec![0f32; n];
    for g in 0..n / 1024 {
        let radii = [
            0.01 + 0.02 * lcg(seed).abs(),
            0.03,
            0.05,
            0.08 + 0.02 * lcg(seed).abs(),
        ];
        for p in 0..512 {
            let r = radii[((lcg(seed) * 0.5 + 0.5) * 4.0) as usize % 4];
            let t = ((lcg(seed) * 0.5 + 0.5) * 16.0).floor().min(15.0) / 16.0
                * std::f32::consts::TAU
                - std::f32::consts::PI;
            w[g * 1024 + 2 * p] = r * t.cos();
            w[g * 1024 + 2 * p + 1] = r * t.sin();
        }
    }
    w
}

#[test]
#[ignore = "needs a CUDA GPU"]
fn gemv_p4_matches_dequantised_reference() {
    let ctx = CudaContext::init().expect("CUDA");
    let mut seed = 5;
    for (rows, k) in [(576usize, 1536usize), (1536, 576), (2048, 8192)] {
        let packed = pack_p4(&on_grid(rows * k, &mut seed)).unwrap();
        let mut w = vec![0f32; rows * k];
        unpack_p4(&packed, &mut w);
        let x: Vec<f32> = (0..k).map(|_| lcg(&mut seed)).collect();
        let reference: Vec<f32> = (0..rows)
            .map(|r| (0..k).map(|c| w[r * k + c] * x[c]).sum())
            .collect();
        let y = ctx.gemv_p4(&packed, rows, k, &x).unwrap();
        let top = reference.iter().fold(0f32, |m, v| m.max(v.abs()));
        let err = y
            .iter()
            .zip(&reference)
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()))
            / top;
        assert!(err <= 2e-3, "{rows}x{k}: relative error {err}");
    }
}

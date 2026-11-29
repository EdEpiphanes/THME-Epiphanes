// SPDX-License-Identifier: AGPL-3.0-only
//! P4 codec against the golden fixture made by `scripts/gen_p4_fixture.py` (the Python phase P4 fake-quantiser).
use thme::exporter::p4::{pack_p4, unpack_p4};

fn fixture() -> (Vec<f32>, Vec<u32>, Vec<u16>, Vec<u16>) {
    let v: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/p4_roundtrip.json")).unwrap();
    let nums = |k: &str| {
        v[k].as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect::<Vec<_>>()
    };
    (
        nums("weights").into_iter().map(|x| x as f32).collect(),
        nums("angles").into_iter().map(|x| x as u32).collect(),
        nums("radius_codes").into_iter().map(|x| x as u16).collect(),
        nums("codebook").into_iter().map(|x| x as u16).collect(),
    )
}

#[test]
fn packed_fields_match_the_python_fixture() {
    let (w, angles, codes, codebook) = fixture();
    let p = pack_p4(&w).unwrap();
    assert_eq!(p.angles, angles);
    assert_eq!(p.radius_codes, codes);
    assert_eq!(p.codebook, codebook);
}

#[test]
fn unpack_reproduces_the_grid_within_f16_radius_rounding() {
    let (w, ..) = fixture();
    let mut out = vec![0f32; w.len()];
    unpack_p4(&pack_p4(&w).unwrap(), &mut out);
    for pair in 0..w.len() / 2 {
        let r = w[2 * pair].hypot(w[2 * pair + 1]);
        for k in 0..2 {
            let d = (out[2 * pair + k] - w[2 * pair + k]).abs();
            assert!(d <= r * 2f32.powi(-10) + 1e-7, "pair {pair}: {d}");
        }
    }
}

#[test]
fn raw_unhealed_weights_are_refused() {
    let raw: Vec<f32> = (0..2048)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.001)
        .collect();
    assert!(pack_p4(&raw).is_err());
}

#[test]
fn length_not_a_multiple_of_16_is_refused() {
    assert!(pack_p4(&[0.0; 18]).is_err());
}

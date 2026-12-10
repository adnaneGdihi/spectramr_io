//! The folded read of `bart_kspace` against the former path, kept here as the definition: the file
//! permuted into canonical role order, then reordered coil-first for `input`, and channel-stacked
//! for `kspace`. Bitwise per role map, plan and thread count. Then the angle: `DoubleAngleB1` is
//! the one place that reads and checks `b1_nominal_flip_deg`.

use super::super::core::cfl::Cfl;
use super::super::kernels::math::permute::permute_threads;
use super::super::sample::Meta;
use super::super::sample::layout::complex_to_channel_stacked;
use super::steps::read_file;
use super::tests_bart::{bart, full, options};
use num_complex::Complex;
use std::fs;

/// Writes a pair of `dims` whose element at linear index `i` is distinct; returns the basename.
fn pair(tag: &str, dims: &[usize]) -> String {
    let dir = std::env::temp_dir().join(format!("spectramr_bfold_{tag}_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let base = dir.join("scan");
    let text: Vec<String> = dims.iter().map(usize::to_string).collect();
    let hdr = format!("# Dimensions\n{}\n", text.join(" "));
    fs::write(base.with_extension("hdr"), hdr).unwrap();
    let n: usize = dims.iter().product();
    let mut out = Vec::with_capacity(n * 8);
    for i in 0..n {
        let (re, im) = ((i as f32 * 0.731).sin(), (i as f32).sqrt() - 3.5);
        out.extend_from_slice(&re.to_le_bytes());
        out.extend_from_slice(&im.to_le_bytes());
    }
    fs::write(base.with_extension("cfl"), out).unwrap();
    base.to_string_lossy().into_owned()
}

fn le<T: Copy>(v: &[T], f: impl Fn(T) -> Vec<u8>) -> Vec<u8> {
    v.iter().flat_map(|&x| f(x)).collect()
}

/// The former `canonical` then `serve` reorder and split, as (input bytes, kspace bytes) in f32.
fn former(map: &[(&str, i64)], path: &str) -> (Vec<u8>, Vec<u8>) {
    let a = read_file::<Cfl>(path).unwrap();
    let dims = a.shape().to_vec();
    let roles: Vec<(&str, usize)> = super::bart::ROLES
        .iter()
        .filter_map(|r| {
            map.iter()
                .find(|(n, _)| n == r)
                .map(|&(n, d)| (n, d as usize))
        })
        .collect();
    let mut perm: Vec<usize> = roles.iter().map(|&(_, d)| d).collect();
    perm.extend((0..dims.len()).filter(|d| roles.iter().all(|&(_, e)| e != *d)));
    let src = a.view::<Complex<f32>>().unwrap();
    let mut k = vec![Complex::new(0.0f32, 0.0); src.len()];
    permute_threads(src, &dims, &perm, &mut k, 1).unwrap();
    let shape: Vec<usize> = roles.iter().map(|&(_, d)| dims[d]).collect();
    let at = |role: &str| roles.iter().position(|&(r, _)| r == role);
    let (r, p, coil) = (at("readout").unwrap(), at("phase").unwrap(), at("coil"));
    let n = shape.len();
    let mut cf: Vec<usize> = coil.into_iter().collect();
    cf.extend([r, p]);
    cf.extend((0..n).filter(|&x| x != r && x != p && Some(x) != coil));
    let mut coils = vec![Complex::new(0.0f32, 0.0); k.len()];
    permute_threads(&k, &shape, &cf, &mut coils, 1).unwrap();
    let (kh, kw) = (shape[n - 2], shape[n - 1]);
    let mut ks = vec![0.0f32; 2 * k.len()];
    complex_to_channel_stacked(&k, &[k.len() / (kh * kw), kh, kw], 0, &mut ks).unwrap();
    let c = le(&coils, |z| {
        [z.re.to_le_bytes(), z.im.to_le_bytes()].concat()
    });
    (c, le(&ks, |x| x.to_le_bytes().to_vec()))
}

/// Widens f32 little-endian bytes to f64 ones, as the double plan's single read pass does.
fn widen(b: &[u8]) -> Vec<u8> {
    let v: Vec<f64> = b
        .chunks(4)
        .map(|c| f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
        .collect();
    le(&v, |x| x.to_le_bytes().to_vec())
}

/// `(tag, file dims, role map)`.
type Case = (
    &'static str,
    &'static [usize],
    &'static [(&'static str, i64)],
);

#[rustfmt::skip]
const CASES: [Case; 5] = [
    ("coilflip", &[8, 6, 1, 3, 1, 1, 1, 1, 1, 1, 1, 2], &[("readout", 0), ("phase", 1), ("coil", 3), ("flip", 11)]),
    ("nocoil", &[7, 5, 3, 1, 2], &[("readout", 0), ("phase", 1), ("echo", 2), ("frame", 4)]),
    ("scrambled", &[5, 4, 9, 3, 2], &[("phase", 0), ("coil", 1), ("readout", 2), ("slice", 3), ("frame", 4)]),
    ("phase2", &[6, 4, 3, 2], &[("readout", 0), ("phase", 1), ("phase2", 2), ("coil", 3)]),
    ("bare", &[33, 40], &[("readout", 0), ("phase", 1)]),
];

#[test]
fn the_folded_read_matches_the_former_reorder_and_split_bitwise() {
    for (tag, dims, map) in CASES {
        let path = pair(tag, dims);
        let (input, kspace) = former(map, &path);
        for (mode, wide) in [("single", false), ("double", true)] {
            let b = bart(&options(map, None, mode)).unwrap();
            for t in [1, 3] {
                let it = b.item_threads(&path, t).unwrap();
                let got = |k: &str| it.subject.image(k).unwrap().data().bytes().to_vec();
                let want = |v: &Vec<u8>| if wide { widen(v) } else { v.clone() };
                assert_eq!(got("input"), want(&input), "{tag} {mode} t={t} input");
                assert_eq!(got("kspace"), want(&kspace), "{tag} {mode} t={t} kspace");
            }
        }
    }
}

/// A planted near miss: the canonical buffer served as `input` without the coil-first reorder.
#[test]
fn the_comparison_sees_a_missing_reorder() {
    let (_, dims, map) = CASES[2];
    let path = pair("nearmiss", dims);
    let a = read_file::<Cfl>(&path).unwrap();
    let raw = le(a.view::<Complex<f32>>().unwrap(), |z| {
        [z.re.to_le_bytes(), z.im.to_le_bytes()].concat()
    });
    let (input, _) = former(map, &path);
    assert_ne!(raw, input, "the scrambled map must move bytes");
}

const FLIP: [(&str, i64); 4] = [("readout", 0), ("phase", 1), ("coil", 3), ("flip", 11)];

fn with_angle(v: Meta) -> Vec<(String, Meta)> {
    let mut o = options(&FLIP, None, "single");
    o.push(("b1_nominal_flip_deg".into(), v));
    o
}

#[test]
fn the_stage_alone_refuses_a_missing_or_bad_angle() {
    let path = pair("angle", &[8, 6, 1, 3, 1, 1, 1, 1, 1, 1, 1, 2]);
    // Given as None: the family stamps the layout and the stage refuses it, once.
    assert!(bart(&with_angle(Meta::None)).is_ok());
    let e = full(&with_angle(Meta::None), &path, 1)
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("no flip_deg was given"), "{e}");
    for bad in [-5.0, 0.0, f64::NAN, f64::INFINITY] {
        assert!(
            bart(&with_angle(Meta::Float(bad))).is_ok(),
            "family read {bad}"
        );
        let e = full(&with_angle(Meta::Float(bad)), &path, 1)
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("DoubleAngleB1 option flip_deg"), "{bad}: {e}");
    }
    let ok = full(&with_angle(Meta::Float(60.0)), &path, 1).unwrap();
    assert!(ok.subject.contains("b1_map"));
}

/// The owner's schema (`float | None`, lax) coerces an int angle, so 60 and 60.0 serve one item.
#[test]
fn an_int_angle_serves_the_float_angles_item_bitwise() {
    let path = pair("intangle", &[8, 6, 1, 3, 1, 1, 1, 1, 1, 1, 1, 2]);
    let int = full(&with_angle(Meta::Int(60)), &path, 1).unwrap();
    let float = full(&with_angle(Meta::Float(60.0)), &path, 1).unwrap();
    for key in ["input", "target", "kspace", "b1_map"] {
        let bytes = |it: &super::item::Item| it.subject.image(key).unwrap().data().bytes().to_vec();
        assert_eq!(bytes(&int), bytes(&float), "{key}");
    }
    // A near miss the comparison must see: another angle moves `b1_map`.
    let other = full(&with_angle(Meta::Int(45)), &path, 1).unwrap();
    let map = |it: &super::item::Item| it.subject.image("b1_map").unwrap().data().bytes().to_vec();
    assert_ne!(map(&int), map(&other));
}

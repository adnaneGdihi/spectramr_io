//! `bart_kspace` on its head stages. The recon of a pair with a coil role is byte for byte a
//! step-by-step reference (`fft2c` per slab, the coil RSS, the double-angle map from the stride
//! the family stamps) in single and double precision, with frames after `flip`, which neither the
//! `datasets[bart]` golden nor `tests_bart` covers; without a coil role the one-coil RSS stays
//! within two ulps of `hypot`.
//! Planted: the row declares the three heads in order, the family alone serves no recon, an arm
//! cannot give a head option, a bad angle is the stage's refusal alone, and a layout value past
//! int64 is refused by name.

use super::super::coils::kspace::coil_rss;
use super::super::kernels::fft::{Dir, FftReal, fft2c};
use super::super::kernels::math::Real;
use super::super::kernels::math::acos::{acos_f32, acos_f64};
use super::super::sample::Meta;
use super::bart::layout_int;
use super::family::{self, head};
use super::item::Item;
use super::tests_bart::{bart, full, options};
use num_complex::Complex;
use std::fs;

/// Writes `dims` in column-major order with `f(index)`; returns the basename.
fn write(tag: &str, dims: &[usize], f: &dyn Fn(&[usize]) -> (f32, f32)) -> String {
    let dir = std::env::temp_dir().join(format!("spectramr_barth_{tag}_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let base = dir.join("scan");
    let text: Vec<String> = dims.iter().map(usize::to_string).collect();
    fs::write(
        base.with_extension("hdr"),
        format!("# Dimensions\n{}\n", text.join(" ")),
    )
    .unwrap();
    let mut out = Vec::new();
    for lin in 0..dims.iter().product::<usize>() {
        let (mut rest, mut idx) = (lin, vec![0; dims.len()]);
        for (i, &d) in dims.iter().enumerate() {
            idx[i] = rest % d;
            rest /= d;
        }
        let (re, im) = f(&idx);
        out.extend_from_slice(&re.to_le_bytes());
        out.extend_from_slice(&im.to_le_bytes());
    }
    fs::write(base.with_extension("cfl"), out).unwrap();
    base.to_string_lossy().into_owned()
}

fn value(idx: &[usize]) -> (f32, f32) {
    let t = idx
        .iter()
        .enumerate()
        .map(|(i, &v)| (i * 5 + 3) * v)
        .sum::<usize>() as f32;
    (
        (t * 0.37).sin() * (1.0 + idx[3] as f32),
        (t * 0.11).cos() * 0.5,
    )
}

/// Readout 6 (dim 0), phase 4 (dim 1), coil 2 (dim 2), flip 2 (dim 3), frame 3 (dim 4).
const DIMS: [usize; 5] = [6, 4, 2, 2, 3];
const MAP: [(&str, i64); 5] = [
    ("readout", 0),
    ("phase", 1),
    ("coil", 2),
    ("flip", 3),
    ("frame", 4),
];

/// The canonical k-space `(coil, flip, frame, readout, phase)` in C order.
fn canonical<T: Real>() -> Vec<Complex<T>> {
    let mut k = Vec::new();
    for c in 0..2 {
        for f in 0..2 {
            for fr in 0..3 {
                for r in 0..6 {
                    for p in 0..4 {
                        let (re, im) = value(&[r, p, c, f, fr]);
                        k.push(Complex::new(T::from_f64(re.into()), T::from_f64(im.into())));
                    }
                }
            }
        }
    }
    k
}

/// The recon and B1 map, step for step.
fn reference<T: FftReal + Real>(acos: fn(T) -> T) -> (Vec<T>, Vec<T>)
where
    Complex<T>: super::super::kernels::math::elem::Elem<R = T>,
{
    let mut img = canonical::<T>();
    fft2c(&mut img, (6, 4, 1), Dir::Inverse, 1).unwrap();
    let mag = coil_rss(&img, 2, T::ZERO, 1).unwrap();
    let hw = 24;
    let stride = 3 * hw;
    let f = <T as Real>::from_f64;
    let alpha = f(45f64.to_radians());
    let (two, eps, one) = (f(2.0), f(1e-8), f(1.0));
    let b1 = mag[..hw]
        .iter()
        .zip(&mag[stride..stride + hw])
        .map(|(&a, &b)| {
            let q = b / (two * a + eps);
            let q = if q < T::ZERO - one {
                T::ZERO - one
            } else if q > one {
                one
            } else {
                q
            };
            acos(q) / alpha
        })
        .collect();
    (mag, b1)
}

fn bytes(item: &Item, key: &str) -> Vec<u8> {
    item.subject.image(key).unwrap().data().bytes().to_vec()
}

fn le<T: Copy>(v: &[T], f: fn(T) -> Vec<u8>) -> Vec<u8> {
    v.iter().flat_map(|&x| f(x)).collect()
}

#[test]
fn a_coil_recon_on_the_heads_is_the_reference_byte_for_byte() {
    let path = write("coil", &DIMS, &value);
    let single = full(&options(&MAP, Some(45.0), "single"), &path, 3).unwrap();
    let (mag, b1) = reference::<f32>(acos_f32);
    assert_eq!(
        single.subject.image("input").unwrap().data().shape(),
        [6, 6, 4, 1]
    );
    assert_eq!(
        bytes(&single, "input"),
        le(&mag, |x| x.to_le_bytes().to_vec())
    );
    assert_eq!(bytes(&single, "target"), bytes(&single, "input"));
    assert_eq!(
        bytes(&single, "b1_map"),
        le(&b1, |x| x.to_le_bytes().to_vec())
    );
    let double = full(&options(&MAP, Some(45.0), "double"), &path, 1).unwrap();
    let (mag, b1) = reference::<f64>(acos_f64);
    assert_eq!(
        bytes(&double, "input"),
        le(&mag, |x| x.to_le_bytes().to_vec())
    );
    assert_eq!(
        bytes(&double, "b1_map"),
        le(&b1, |x| x.to_le_bytes().to_vec())
    );
}

#[test]
fn without_a_coil_role_the_recon_is_within_two_ulps_of_hypot() {
    let dims = [6, 4, 1, 2, 3];
    let path = write("nocoil", &dims, &value);
    let map = [("readout", 0), ("phase", 1), ("flip", 3), ("frame", 4)];
    let item = full(&options(&map, None, "single"), &path, 1).unwrap();
    let got = item
        .subject
        .image("input")
        .unwrap()
        .data()
        .view::<f32>()
        .unwrap()
        .to_vec();
    let mut img: Vec<Complex<f32>> = canonical::<f32>()[..144].to_vec();
    fft2c(&mut img, (6, 4, 1), Dir::Inverse, 1).unwrap();
    let mut moved = 0;
    for (g, z) in got.iter().zip(&img) {
        let want = crate::kernels::math::Real::hypot(z.re, z.im);
        assert!(
            (g - want).abs() <= 2.0 * f32::EPSILON * want,
            "{g} vs {want}"
        );
        moved += usize::from(*g != want);
    }
    eprintln!(
        "bart no-coil: {moved} of {} values moved from hypot",
        got.len()
    );
}

#[test]
fn the_row_declares_the_recon_heads_and_the_family_alone_serves_no_recon() {
    let names: Vec<&str> = head("bart_kspace")
        .unwrap()
        .iter()
        .map(|h| h.stage)
        .collect();
    assert_eq!(
        names,
        ["CoilCombineTransform", "SlabToChannel", "DoubleAngleB1"]
    );
    let path = write("bare", &DIMS, &value);
    let bare = bart(&options(&MAP, Some(45.0), "single"))
        .unwrap()
        .item_threads(&path, 1)
        .unwrap();
    let input = bare.subject.image("input").unwrap().data();
    assert!(input.dtype().is_complex() && input.shape() == [2, 6, 4, 6]);
    assert!(!bare.subject.contains("target") && !bare.subject.contains("b1_map"));
}

/// One owner for the angle: the family takes any float, the `DoubleAngleB1` head refuses a bad one.
#[test]
fn a_bad_angle_is_refused_by_the_stage_alone() {
    let path = write("angle", &DIMS, &value);
    for bad in [0.0, -30.0, f64::NAN, f64::INFINITY] {
        let o = options(&MAP, Some(bad), "single");
        assert!(bart(&o).is_ok(), "{bad}");
        let e = full(&o, &path, 1).err().unwrap().to_string();
        assert!(e.contains("DoubleAngleB1 option flip_deg"), "{bad}: {e}");
    }
}

#[test]
fn a_layout_value_past_int64_is_refused_by_name() {
    assert!(matches!(layout_int(7), Ok(Meta::Int(7))));
    let e = layout_int(usize::MAX).unwrap_err().to_string();
    assert!(
        e.contains("flip layout value 18446744073709551615 exceeds int64"),
        "{e}"
    );
}

#[test]
fn an_arm_cannot_give_a_head_option() {
    let mut o = options(&MAP, Some(45.0), "single");
    o.push(("head.DoubleAngleB1.flip_deg".into(), Meta::Float(30.0)));
    let e = family::parse("bart_kspace", &o).err().unwrap().to_string();
    assert!(e.contains("takes no per-arm option \"flip_deg\""), "{e}");
}

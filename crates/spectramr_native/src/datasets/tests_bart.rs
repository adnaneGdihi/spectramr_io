//! `bart_kspace` with its head stages against a scalar reference (a direct centred inverse DFT,
//! RSS and the double-angle inversion in float64), the same bytes on 1 and 4 threads, the owner's
//! dtypes per precision mode, and the refusals: a missing or corrupt pair, an undeclared or
//! out-of-rank dim, bad options and the planned radial recon.

use super::super::core::dtype::DType;
use super::super::core::error::Result;
use super::super::plan::heads::Heads;
use super::super::sample::Meta;
use super::bart::{Bart, ROLES};
use super::family::{self, Family, Missing};
use super::index::Entry;
use super::item::Item;
use super::options::Options;
use super::sources::parse_with_heads;
use std::f64::consts::PI;
use std::fs;

/// Readout 8, phase 6, coil 3 (dim 3), flip 2 (dim 11).
const DIMS: [usize; 12] = [8, 6, 1, 3, 1, 1, 1, 1, 1, 1, 1, 2];

fn value(r: usize, p: usize, c: usize, f: usize) -> (f32, f32) {
    let t = (r * 7 + p * 3 + c * 11 + f * 5) as f32;
    ((t * 0.37).sin() * (1.0 + f as f32), (t * 0.11).cos() * 0.5)
}

/// Writes `DIMS` (or `dims`) with `value` in column-major order; returns the basename.
fn pair(tag: &str, dims: &[usize], short: bool) -> String {
    let dir = std::env::temp_dir().join(format!("spectramr_bart_{tag}_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let base = dir.join("scan");
    let text: Vec<String> = dims.iter().map(usize::to_string).collect();
    fs::write(
        base.with_extension("hdr"),
        format!("# Dimensions\n{}\n", text.join(" ")),
    )
    .unwrap();
    let n: usize = dims.iter().product();
    let mut out = Vec::with_capacity(n * 8);
    for lin in 0..n - usize::from(short) {
        let (mut rest, mut idx) = (lin, vec![0; dims.len()]);
        for (i, &d) in dims.iter().enumerate() {
            idx[i] = rest % d;
            rest /= d;
        }
        let (re, im) = value(idx[0], idx[1], idx[3], *idx.get(11).unwrap_or(&0));
        out.extend_from_slice(&re.to_le_bytes());
        out.extend_from_slice(&im.to_le_bytes());
    }
    fs::write(base.with_extension("cfl"), out).unwrap();
    base.to_string_lossy().into_owned()
}

pub(super) fn options(map: &[(&str, i64)], flip: Option<f64>, mode: &str) -> Vec<(String, Meta)> {
    let dims = ROLES
        .iter()
        .map(|r| Meta::Int(map.iter().find(|(n, _)| n == r).map_or(-1, |&(_, d)| d)))
        .collect();
    let mut o = vec![("role_dims".to_owned(), Meta::List(dims))];
    if let Some(f) = flip {
        o.push(("b1_nominal_flip_deg".into(), Meta::Float(f)));
    }
    o.push(("precision".into(), Meta::Str(mode.into())));
    o.push(("compute".into(), Meta::None));
    o
}

const MAP: [(&str, i64); 4] = [("readout", 0), ("phase", 1), ("coil", 3), ("flip", 11)];

pub(super) fn bart(o: &[(String, Meta)]) -> Result<Bart> {
    let opts = Options::new(family::spec("bart_kspace")?, o)?;
    let b = Bart::parse(&opts)?;
    opts.finish()?;
    Ok(b)
}

/// The item at `path` on `t` threads as the item path serves it: the family, its heads, then
/// `after_heads`.
pub(super) fn full(o: &[(String, Meta)], path: &str, t: usize) -> Result<Item> {
    let (_, given) = parse_with_heads("bart_kspace", o)?;
    let heads = Heads::build("bart_kspace", &given)?;
    let b = bart(o)?;
    let mut it = b.item_threads(path, t)?;
    heads.apply(&mut it, &Err(Missing::Scope))?;
    b.after_heads(&Entry::new(path.into(), None), &mut it)?;
    Ok(it)
}

fn f32s(item: &Item, key: &str) -> Vec<f32> {
    let a = item.subject.image(key).unwrap().data();
    a.view::<f32>().unwrap().to_vec()
}

/// `|ifft2c|` of coil `c`, flip `f` at pixel `(x, y)`, as the closed form of `kernels/fft`.
fn pixel(c: usize, f: usize, x: usize, y: usize) -> (f64, f64) {
    let (h, w) = (DIMS[0], DIMS[1]);
    let (mut re, mut im) = (0.0, 0.0);
    for u in 0..h {
        for v in 0..w {
            let (a, b) = value(u, v, c, f);
            let ph = 2.0 * PI * (x as f64 - (h / 2) as f64) * (u as f64 - (h / 2) as f64)
                / h as f64
                + 2.0 * PI * (y as f64 - (w / 2) as f64) * (v as f64 - (w / 2) as f64) / w as f64;
            re += f64::from(a) * ph.cos() - f64::from(b) * ph.sin();
            im += f64::from(a) * ph.sin() + f64::from(b) * ph.cos();
        }
    }
    let s = ((h * w) as f64).sqrt();
    (re / s, im / s)
}

fn rss(f: usize, x: usize, y: usize) -> f64 {
    (0..DIMS[3])
        .map(|c| {
            let (a, b) = pixel(c, f, x, y);
            a * a + b * b
        })
        .sum::<f64>()
        .sqrt()
}

#[test]
fn every_key_matches_the_scalar_reference() {
    let path = pair("ref", &DIMS, false);
    let item = full(&options(&MAP, Some(60.0), "single"), &path, 1).unwrap();
    assert_eq!(item.order, ["input", "target", "kspace", "b1_map"]);
    assert_eq!(
        item.subject.keys().count(),
        4,
        "the flip layout must not reach the item"
    );
    let (h, w) = (DIMS[0], DIMS[1]);
    let recon = f32s(&item, "input");
    assert_eq!(
        item.subject.image("input").unwrap().data().shape(),
        [2, h, w, 1]
    );
    let (mut worst, mut top) = (0.0f64, 0.0f64);
    for f in 0..2 {
        for x in 0..h {
            for y in 0..w {
                let want = rss(f, x, y);
                worst = worst.max((f64::from(recon[(f * h + x) * w + y]) - want).abs());
                top = top.max(want);
            }
        }
    }
    eprintln!("bart recon worst {worst:e} of max {top:e}");
    assert!(
        worst <= 16.0 * f64::from(f32::EPSILON) * top,
        "recon {worst} of {top}"
    );
    assert_eq!(recon, f32s(&item, "target"));
    let ks = f32s(&item, "kspace");
    assert_eq!(
        item.subject.image("kspace").unwrap().data().shape(),
        [12, h, w, 1]
    );
    for c in 0..3 {
        for f in 0..2 {
            let l = c * 2 + f;
            for (u, v) in [(0, 0), (3, 5), (7, 2)] {
                let (a, b) = value(u, v, c, f);
                assert_eq!(ks[(2 * l * h + u) * w + v], a);
                assert_eq!(ks[((2 * l + 1) * h + u) * w + v], b);
            }
        }
    }
    let b1 = f32s(&item, "b1_map");
    let alpha = 60f64.to_radians();
    for (x, y) in [(0, 0), (4, 3), (7, 5)] {
        let q = (rss(1, x, y) / (2.0 * rss(0, x, y) + 1e-8)).clamp(-1.0, 1.0);
        let want = q.acos() / alpha;
        assert!((f64::from(b1[x * w + y]) - want).abs() <= 1e-4 * want.abs().max(1.0));
    }
}

#[test]
fn the_bytes_do_not_depend_on_the_thread_count() {
    let path = pair("threads", &DIMS, false);
    let o = options(&MAP, Some(45.0), "double");
    let (one, four) = (full(&o, &path, 1).unwrap(), full(&o, &path, 4).unwrap());
    for key in ["input", "target", "kspace", "b1_map"] {
        let a = one.subject.image(key).unwrap().data();
        assert_eq!(a.dtype(), DType::F64, "{key}");
        assert_eq!(
            a.bytes(),
            four.subject.image(key).unwrap().data().bytes(),
            "{key}"
        );
    }
}

#[test]
fn each_precision_mode_holds_the_owners_dtype() {
    let path = pair("modes", &DIMS, false);
    for (mode, want) in [
        ("single", DType::F32),
        ("half", DType::F16),
        ("header", DType::F32),
    ] {
        let item = full(&options(&MAP, None, mode), &path, 2).unwrap();
        assert_eq!(item.order, ["input", "target", "kspace"]);
        for key in ["input", "kspace"] {
            assert_eq!(
                item.subject.image(key).unwrap().data().dtype(),
                want,
                "{mode} {key}"
            );
        }
    }
}

#[test]
fn a_missing_or_corrupt_pair_and_an_unmapped_dim_raise() {
    let b = bart(&options(&MAP, None, "single")).unwrap();
    let gone = b.item(
        0,
        &Entry::new("/nonexistent/scan".into(), None),
        &Err(Missing::Scope),
    );
    assert!(gone.err().unwrap().to_string().contains("BART header"));
    let short = pair("short", &DIMS, true);
    let e = b.item_threads(&short, 1).err().unwrap().to_string();
    assert!(e.contains("dim/payload mismatch"), "{e}");
    let wide = pair("wide", &[8, 6, 2, 3, 1, 1, 1, 1, 1, 1, 1, 2], false);
    let e = b.item_threads(&wide, 1).err().unwrap().to_string();
    assert!(
        e.starts_with("BART dim 2 has size 2 but no role in bart_dim_map={'coil': 3"),
        "{e}"
    );
    let low = pair("low", &[8, 6, 1, 3], false);
    let e = b.item_threads(&low, 1).err().unwrap().to_string();
    assert!(e.contains("bart_dim_map['flip']=11 exceeds BART array rank 4 (shape (8, 6, 1, 3))"));
}

#[test]
fn bad_options_and_the_radial_recon_are_refused_by_name() {
    let mut o = options(&MAP, None, "single");
    o[0].1 = Meta::List(vec![Meta::Int(0); 3]);
    assert!(
        bart(&o)
            .err()
            .unwrap()
            .to_string()
            .contains("role_dims holds 3")
    );
    let e = bart(&options(&[("readout", 0), ("phase", 16)], None, "single"))
        .err()
        .unwrap();
    assert!(e.to_string().contains("outside the BART dim range"));
    let e = bart(&options(&[("readout", 0), ("phase", 0)], None, "single"))
        .err()
        .unwrap();
    assert!(e.to_string().contains("same BART dim"));
    let e = bart(&options(&[("readout", 0), ("coil", 3)], None, "single"))
        .err()
        .unwrap();
    assert!(e.to_string().contains("'readout' and 'phase'"));
    let e = bart(&options(&MAP[..3], Some(60.0), "single"))
        .err()
        .unwrap();
    assert!(e.to_string().contains("'flip' role"));
    let flip = Some(1.0);
    let mut o = options(&MAP, flip, "single");
    o.push(("sampling".into(), Meta::Str("radial".into())));
    let e = family::parse("bart_kspace", &o).err().unwrap().to_string();
    assert!(
        e.contains("sampling='radial' (its recon is a non-uniform FFT adjoint"),
        "{e}"
    );
    let one = [("sampling".to_owned(), Meta::Str("radial".into()))];
    assert!(family::refuse("bart_kspace", &one).is_err());
}

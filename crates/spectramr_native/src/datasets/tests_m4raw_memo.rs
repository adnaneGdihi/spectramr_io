//! The M4Raw shift memo: items served from one dataset (forward, reversed, by four threads at
//! once) equal items from a fresh dataset per item, bit for bit, and the estimate runs once per
//! group and route; a rewritten file is estimated again.

use super::super::core::dtype::DType;
use super::super::core::dtype::as_bytes;
use super::super::core::hdf5_writer::{Dataset, Storage, write};
use super::super::core::strided::View;
use super::super::sample::{Entry as Slot, Meta};
use super::family::{Family, Key, Missing, spec};
use super::index::Entry;
use super::m4raw::M4Raw;
use super::options::Options;
use num_complex::Complex;
use std::path::{Path, PathBuf};

const SHAPE: [usize; 4] = [6, 2, 16, 12];

fn dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("spectramr_m4memo_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Repetition `r`: one random volume, phase-ramped by `0.7 r` px along W, plus noise.
fn write_rep(path: &Path, r: usize, seed: u64) {
    let [s, c, h, w] = SHAPE;
    let mut st = 99u64;
    let noise = |st: &mut u64| {
        *st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*st >> 11) as f32) / ((1u64 << 53) as f32) - 0.5
    };
    let mut ns = seed;
    let k: Vec<Complex<f32>> = (0..s * c * h * w)
        .map(|i| {
            let x = (i % w) as f32 - (w / 2) as f32;
            let phi = -2.0 * std::f32::consts::PI * x / w as f32 * 0.7 * r as f32;
            let base = Complex::new(noise(&mut st), noise(&mut st));
            base * Complex::from_polar(1.0, phi)
                + Complex::new(noise(&mut ns), noise(&mut ns)) * 0.1
        })
        .collect();
    let v = View::contiguous(as_bytes(&k), SHAPE.to_vec(), 8).unwrap();
    let d = Dataset {
        name: "kspace",
        view: &v,
        dtype: DType::C64,
        big: false,
        storage: Storage::Contiguous,
    };
    let f = std::fs::File::create(path).unwrap();
    write(f, &[d], &[], 1).unwrap();
}

pub(super) fn files(tag: &str) -> Vec<String> {
    let d = dir(tag);
    (0..3)
        .map(|r| {
            let p = d.join(format!("1001_T1{:02}.h5", r + 1));
            write_rep(&p, r, 7 + r as u64);
            p.to_string_lossy().into_owned()
        })
        .collect()
}

fn family() -> M4Raw {
    let s = |v: &str| Meta::Str(v.into());
    let all: Vec<(String, Meta)> = [
        ("group", s("repetitions")),
        ("use_repetitions", Meta::Bool(true)),
        ("target_mode", s("complex_mean")),
        ("nex_target_exclude_input", Meta::Bool(false)),
        ("nex_fallback", s("error")),
        ("coil_processing_mode", s("none")),
        ("emit_alternate_input", Meta::Bool(false)),
        ("emit_heldout_repetitions", Meta::Bool(false)),
        ("emit_target_alt", Meta::Bool(false)),
        ("repetition_stack", Meta::Bool(false)),
        ("nex_registration", s("translation")),
        ("nex_shifts", s("estimate")),
        ("precision", s("single")),
        ("compute", Meta::None),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v))
    .collect();
    let o = Options::new(spec("m4raw_repetition").unwrap(), &all).unwrap();
    let f = M4Raw::parse(&o).unwrap();
    o.text("group").unwrap();
    o.finish().unwrap();
    f
}

pub(super) fn entries(paths: &[String], slices: &[Option<i64>]) -> Vec<Entry> {
    slices
        .iter()
        .map(|&s| {
            let mut e = Entry::new(paths[0].clone(), s);
            e.group = "1001_T1".into();
            e.links = paths.iter().map(|p| ("rep".into(), p.clone())).collect();
            e
        })
        .collect()
}

/// Every served value's bytes, in key order.
fn bytes(f: &M4Raw, i: usize, e: &Entry) -> Vec<u8> {
    let key: Key = Err(Missing::Scope);
    let item = f.item(i, e, &key).unwrap();
    let mut out = Vec::new();
    for k in item.subject.keys() {
        out.extend(k.as_bytes());
        match item.subject.get(k).unwrap() {
            Slot::Image(im) => out.extend(im.data().bytes()),
            Slot::Array { data, .. } => out.extend(data.bytes()),
            Slot::Meta(m) => out.extend(format!("{m:?}").as_bytes()),
        }
    }
    out
}

fn check_route(tag: &str, slices: &[Option<i64>]) {
    let paths = files(tag);
    let es = entries(&paths, slices);
    let cold: Vec<Vec<u8>> = (es.iter().enumerate())
        .map(|(i, e)| bytes(&family(), i, e))
        .collect();
    let fwd = family();
    for (i, e) in es.iter().enumerate() {
        assert_eq!(bytes(&fwd, i, e), cold[i], "forward item {i}");
    }
    assert_eq!(
        fwd.shifts.estimates(),
        1,
        "one estimate per group, not per item"
    );
    let rev = family();
    for (i, e) in es.iter().enumerate().rev() {
        assert_eq!(bytes(&rev, i, e), cold[i], "reversed item {i}");
    }
    assert_eq!(rev.shifts.estimates(), 1);
    let raced = family();
    std::thread::scope(|sc| {
        for t in 0..4 {
            let (raced, es, cold) = (&raced, &es, &cold);
            sc.spawn(move || {
                for (i, e) in es.iter().enumerate().skip(t % es.len()) {
                    assert_eq!(bytes(raced, i, e), cold[i], "thread {t} item {i}");
                }
            });
        }
    });
    let n = raced.shifts.estimates();
    assert!(
        (1..=4).contains(&n),
        "{n} estimates under four racing threads"
    );
    // A new inode under the same path, so the file identity changes whatever the clock's grain.
    let tmp = format!("{}.new", paths[1]);
    write_rep(Path::new(&tmp), 2, 31);
    std::fs::rename(&tmp, &paths[1]).unwrap();
    let before = rev.shifts.estimates();
    assert_eq!(bytes(&rev, 0, &es[0]), bytes(&family(), 0, &es[0]));
    assert_eq!(
        rev.shifts.estimates(),
        before + 1,
        "a rewritten file is estimated again"
    );
    std::fs::remove_dir_all(Path::new(&paths[0]).parent().unwrap()).unwrap();
}

#[test]
fn slice_items_estimate_once_per_group_and_match_a_fresh_dataset() {
    let slices: Vec<Option<i64>> = (0..SHAPE[0] as i64).map(Some).collect();
    check_route("slice", &slices);
}

#[test]
fn volume_items_estimate_once_per_group_and_match_a_fresh_dataset() {
    check_route("volume", &[None, None]);
}

//! The cross-contrast route of `m4raw_group` through its heads (M8d-3a). Its sides are the single
//! route's groups, so `target_only` serves exactly the single route's `input` and `target` on the
//! target files, and `separate` serves the single route's `input` on the source files as
//! `kspace_source`: under the store and the estimate, group and slice entries, `rss` and none,
//! three target modes. The declared head order is pinned (registering after the target raises),
//! one head set serves every slice of a group as fresh heads do (reading the window only on its
//! first, `KnownShifts`), no private key survives, the
//! reserved order holds, and the source's notes come in the owner's order.

use super::super::core::dtype::{DType, as_bytes};
use super::super::core::hdf5_writer::{Dataset, Storage, write};
use super::super::core::strided::View;
use super::super::datasets::family::{Key, Missing};
use super::super::datasets::index::Entry as IndexEntry;
use super::super::datasets::item::Item;
use super::super::datasets::sources::parse_with_heads;
use super::super::sample::Meta;
use super::super::sample::subject::Entry;
use super::heads::Heads;
use num_complex::Complex;
use std::path::Path;

pub(super) const SHAPE: [usize; 4] = [6, 2, 16, 12];
pub(super) const SHIFTS_T: [f64; 6] = [0.0, 0.0, 0.5, -1.25, 1.0, 0.75];
const SHIFTS_S: [f64; 6] = [0.25, 0.0, -0.5, 1.5, 0.0, 2.0];

pub(super) fn write_rep(path: &Path, r: usize, seed: u64) {
    let [s, c, h, w] = SHAPE;
    let mut st = seed * 31 + 5;
    let mut noise = || {
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((st >> 11) as f32) / ((1u64 << 53) as f32) - 0.5
    };
    let k: Vec<Complex<f32>> = (0..s * c * h * w)
        .map(|i| {
            let x = (i % w) as f32 - (w / 2) as f32;
            let phi = -2.0 * std::f32::consts::PI * x / w as f32 * 0.7 * r as f32;
            Complex::new(noise(), noise()) * Complex::from_polar(1.0, phi)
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
    write(std::fs::File::create(path).unwrap(), &[d], &[], 1).unwrap();
}

/// Three repetitions of one group, `side` naming its files and seeding its data.
pub(super) fn files(tag: &str, side: &str, seed: u64) -> Vec<String> {
    let d = std::env::temp_dir().join(format!("spectramr_m8d3_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    (0..3)
        .map(|r| {
            let p = d.join(format!("1001_{side}{:02}.h5", r + 1));
            write_rep(&p, r, seed + r as u64);
            p.to_string_lossy().into_owned()
        })
        .collect()
}

fn floats(v: &[f64]) -> Meta {
    Meta::Floats {
        shape: vec![v.len() / 2, 2],
        values: v.to_vec(),
        f32: false,
    }
}

fn stamps(e: &mut IndexEntry, slice: Option<i64>) {
    e.meta = vec![("subject_index".into(), Meta::Int(0))];
    if let Some(s) = slice {
        e.meta.push(("slice_index".into(), Meta::Int(s)));
    }
}

pub(super) fn single(paths: &[String], shifts: &[f64], slice: Option<i64>) -> IndexEntry {
    let mut e = IndexEntry::new(paths[0].clone(), slice);
    e.links = paths.iter().map(|p| ("rep".into(), p.clone())).collect();
    e.derived = vec![("nex_shifts".into(), floats(shifts))];
    stamps(&mut e, slice);
    e
}

pub(super) fn cross(src: &[String], tgt: &[String], slice: Option<i64>) -> IndexEntry {
    let mut e = IndexEntry::new(tgt[0].clone(), slice);
    let role = |r: &str, ps: &[String]| {
        ps.iter()
            .map(|p| (r.to_owned(), p.clone()))
            .collect::<Vec<_>>()
    };
    e.links = [role("source", src), role("target", tgt)].concat();
    e.derived = vec![
        ("group_source".into(), Meta::Str("1001_T1".into())),
        ("group_target".into(), Meta::Str("1001_T2".into())),
        ("nex_shifts_source".into(), floats(&SHIFTS_S)),
        ("nex_shifts_target".into(), floats(&SHIFTS_T)),
    ];
    stamps(&mut e, slice);
    e
}

/// The arm's options: `(target_mode, leave-one-out, coil mode, estimate)` and the layout, if any.
pub(super) fn options(case: (&str, bool, &str, bool), layout: Option<&str>) -> Vec<(String, Meta)> {
    let s = |v: &str| Meta::Str(v.into());
    let (mode, loo, cpm, estimate) = case;
    let mut o = vec![
        ("use_repetitions", Meta::Bool(true)),
        ("target_mode", s(mode)),
        ("nex_target_exclude_input", Meta::Bool(loo)),
        ("nex_fallback", s("error")),
        ("coil_processing_mode", s(cpm)),
        ("emit_alternate_input", Meta::Bool(false)),
        ("emit_heldout_repetitions", Meta::Bool(false)),
        ("emit_target_alt", Meta::Bool(false)),
        ("repetition_stack", Meta::Bool(false)),
        ("nex_registration", s("translation")),
        ("precision", s("single")),
        ("compute", Meta::None),
    ];
    if estimate {
        o.push(("nex_shifts", s("estimate")));
    }
    if let Some(l) = layout {
        o.push(("source_layout", s(l)));
    }
    o.push(("group", s("repetitions")));
    o.into_iter().map(|(k, v)| (k.to_owned(), v)).collect()
}

pub(super) struct Arm {
    pub(super) family: Box<dyn super::super::datasets::family::Family>,
    pub(super) heads: Heads,
}

pub(super) fn arm(opts: &[(String, Meta)], perm: Option<[usize; 2]>) -> Arm {
    let (family, mut given) = parse_with_heads("m4raw_group", opts).unwrap();
    if let Some([a, b]) = perm {
        given.swap(a, b);
    }
    let heads = Heads::build("m4raw_group", &given).unwrap();
    super::heads::bind(family.as_ref(), &heads);
    Arm { family, heads }
}

/// What the source served as the source side's window for `e`, before the heads.
pub(super) fn window(a: &Arm, e: &IndexEntry) -> &'static str {
    let item = a.family.item(0, e, &Err(Missing::Scope)).unwrap();
    match item.subject.get("_source_window") {
        Some(Entry::Image(_)) => "read",
        Some(Entry::Meta(Meta::None)) => "known",
        _ => "absent",
    }
}

pub(super) fn served(a: &Arm, e: &IndexEntry) -> Result<Item, String> {
    let key: Key = Err(Missing::Scope);
    let mut item = a.family.item(0, e, &key).map_err(|x| x.to_string())?;
    a.heads.apply(&mut item, &key).map_err(|x| x.to_string())?;
    Ok(item)
}

pub(super) fn bytes(item: &Item, k: &str) -> Vec<u8> {
    match item.subject.get(k) {
        Some(Entry::Image(im)) => im.data().bytes().to_vec(),
        other => panic!("{k} is {other:?}"),
    }
}

const MODES: [(&str, bool); 3] = [
    ("complex_mean", false),
    ("phase_aligned_mean", true),
    ("rep_pair", true),
];

#[test]
fn target_only_and_separate_serve_the_single_routes_bytes() {
    let (src, tgt) = (files("same", "T1", 11), files("same", "T2", 41));
    for (mode, loo) in MODES {
        for cpm in ["none", "rss"] {
            for estimate in [false, true] {
                let case = (mode, loo, cpm, estimate);
                let one = arm(&options(case, None), None);
                let only = arm(&options(case, Some("target_only")), None);
                let sep = arm(&options(case, Some("separate")), None);
                for slice in [None, Some(2)] {
                    let tag = format!("{case:?} slice={slice:?}");
                    let want_t = served(&one, &single(&tgt, &SHIFTS_T, slice)).unwrap();
                    let want_s = served(&one, &single(&src, &SHIFTS_S, slice)).unwrap();
                    let got = served(&only, &cross(&src, &tgt, slice)).unwrap();
                    assert_eq!(bytes(&got, "input"), bytes(&want_t, "input"), "{tag}");
                    assert_eq!(bytes(&got, "target"), bytes(&want_t, "target"), "{tag}");
                    assert_ne!(bytes(&got, "input"), bytes(&got, "target"), "{tag}");
                    let got = served(&sep, &cross(&src, &tgt, slice)).unwrap();
                    assert_eq!(
                        bytes(&got, "kspace_source"),
                        bytes(&want_s, "input"),
                        "{tag}"
                    );
                    assert_eq!(bytes(&got, "target"), bytes(&want_t, "target"), "{tag}");
                    let left: Vec<&str> =
                        got.subject.keys().filter(|k| k.starts_with('_')).collect();
                    assert!(left.is_empty(), "{tag}: private keys left: {left:?}");
                }
            }
        }
    }
}

#[test]
fn the_declared_order_is_reserved_and_swapping_register_and_target_fails() {
    let (src, tgt) = (files("order", "T1", 3), files("order", "T2", 9));
    let case = ("phase_aligned_mean", true, "none", false);
    let stacked = arm(&options(case, Some("stacked")), None);
    let item = served(&stacked, &cross(&src, &tgt, Some(1))).unwrap();
    let order: Vec<&str> = item.order.iter().map(String::as_str).collect();
    let owner = [
        "input",
        "target",
        "kspace",
        "measured_kspace",
        "subject_index",
        "federated_target_channel_start",
        "slice_index",
    ];
    assert_eq!(order, owner);
    let start = item.subject.get("federated_target_channel_start");
    assert!(
        matches!(start, Some(Entry::Meta(Meta::Int(4)))),
        "{start:?}"
    );
    // `given` holds the coil head after the four new heads; 0 and 1 are the register and target.
    let swapped = arm(&options(case, Some("stacked")), Some([0, 1]));
    let err = served(&swapped, &cross(&src, &tgt, Some(1))).unwrap_err();
    assert!(err.contains("was served without its group"), "{err}");
}

#[test]
fn one_head_set_serves_every_slice_as_fresh_heads_do() {
    let (src, tgt) = (files("memo", "T1", 5), files("memo", "T2", 6));
    let opts = options(("phase_aligned_mean", false, "none", true), Some("stacked"));
    let kept = arm(&opts, None);
    assert_eq!(window(&kept, &cross(&src, &tgt, Some(0))), "read");
    for round in 0..2 {
        for s in 0..SHAPE[0] as i64 {
            let e = cross(&src, &tgt, Some(s));
            let fresh = arm(&opts, None);
            assert_eq!(window(&fresh, &e), "read", "a fresh head holds nothing");
            let fresh = served(&fresh, &e).unwrap();
            if round + s > 0 {
                assert_eq!(window(&kept, &e), "known", "round {round} slice {s}");
            }
            let got = served(&kept, &e).unwrap();
            assert_eq!(
                bytes(&got, "input"),
                bytes(&fresh, "input"),
                "round {round} slice {s}"
            );
            assert_eq!(
                bytes(&got, "target"),
                bytes(&fresh, "target"),
                "round {round} slice {s}"
            );
        }
    }
}

/// A side read apart (double precision converts, so no file is read into the stack) or partly
/// loaded (the stack is cut to its loaded rows) serves the single route's bytes.
#[test]
fn a_side_read_apart_or_partly_loaded_serves_the_single_routes_bytes() {
    let (src, tgt) = (files("apart", "T1", 31), files("apart", "T2", 32));
    std::fs::remove_file(&tgt[1]).unwrap();
    let dropped = ["nex_registration", "nex_fallback", "precision"];
    for precision in ["single", "double"] {
        let opts = |layout: Option<&str>| {
            let mut o = options(("complex_mean", false, "none", false), layout);
            o.retain(|(k, _)| !dropped.contains(&k.as_str()));
            o.push(("nex_fallback".into(), Meta::Str("all_reps".into())));
            o.push(("precision".into(), Meta::Str(precision.into())));
            o
        };
        for slice in [None, Some(3)] {
            let e = single(&tgt, &SHIFTS_T, slice);
            let want = served(&arm(&opts(None), None), &e).unwrap();
            let e = cross(&src, &tgt, slice);
            let got = served(&arm(&opts(Some("target_only")), None), &e).unwrap();
            for k in ["input", "target"] {
                assert_eq!(bytes(&got, k), bytes(&want, k), "{precision} {slice:?} {k}");
            }
        }
    }
}

#[test]
fn the_partial_load_note_comes_before_the_declined_leave_one_out() {
    let (src, tgt) = (files("notes", "T1", 21), files("notes", "T2", 22));
    std::fs::remove_file(&src[2]).unwrap();
    let mut opts = options(
        ("phase_aligned_mean", true, "none", false),
        Some("target_only"),
    );
    opts.retain(|(k, _)| k != "nex_registration" && k != "nex_fallback");
    opts.push(("nex_fallback".into(), Meta::Str("all_reps".into())));
    let item = served(&arm(&opts, None), &cross(&src, &tgt, None)).unwrap();
    let at = |want: &str| item.notes.iter().position(|n| n.contains(want));
    let (partial, declined) = (at("1 of 3 repetitions unreadable"), at("loo_declined:2"));
    assert!(partial.is_some() && declined.is_some(), "{:?}", item.notes);
    assert!(partial < declined, "{:?}", item.notes);
    assert_eq!(
        item.notes.last().map(String::as_str),
        Some("loo_declined:2"),
        "{:?}",
        item.notes
    );
}

//! One family for the kind (M9c-2): each old name builds its member of `M4RawGroup` and derives and
//! serves what the kind with that member given derives and serves; a member reads only its own
//! options; only `repetitions` substitutes an unreadable group, and whether the family draws
//! follows the member and its options.

use super::super::super::core::dtype::{DType, as_bytes};
use super::super::super::core::error::Error;
use super::super::super::core::hdf5_writer::{Dataset, Storage, write};
use super::super::super::core::strided::View;
use super::super::super::sample::Meta;
use super::super::family;
use super::super::index::{Entry, Index};
use super::super::item::Item;
use super::super::tests_files::{index, item, no_scope, scratch};
use num_complex::Complex;
use std::path::Path;

/// `(S, C, H, W)` k-space, distinct per `seed`.
pub(super) fn h5(path: &Path, shape: [usize; 4], seed: usize) -> String {
    let n: usize = shape.iter().product();
    let k: Vec<Complex<f32>> = (0..n)
        .map(|i| {
            Complex::new(
                ((i * 7 + seed * 3) % 11) as f32 - 5.0,
                ((i + seed) % 5) as f32,
            )
        })
        .collect();
    let v = View::contiguous(as_bytes(&k), shape.to_vec(), 8).unwrap();
    let d = Dataset {
        name: "kspace",
        view: &v,
        dtype: DType::C64,
        big: false,
        storage: Storage::Contiguous,
    };
    write(std::fs::File::create(path).unwrap(), &[d], &[], 1).unwrap();
    path.to_string_lossy().into_owned()
}

pub(super) fn given(items: &[(&str, Meta)]) -> Vec<(String, Meta)> {
    let mut o: Vec<(String, Meta)> = items
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect();
    o.push(("precision".into(), Meta::Str("single".into())));
    o.push(("compute".into(), Meta::None));
    o
}

pub(super) fn s(v: &str) -> Meta {
    Meta::Str(v.into())
}

fn floats(shape: Vec<usize>, values: Vec<f64>) -> Meta {
    Meta::Floats {
        shape,
        values,
        f32: false,
    }
}

pub(super) fn repetitions(extra: &[(&str, Meta)]) -> Vec<(String, Meta)> {
    let mut o = vec![
        ("use_repetitions", Meta::Bool(true)),
        ("target_mode", s("phase_aligned_mean")),
        ("nex_target_exclude_input", Meta::Bool(false)),
        ("nex_fallback", s("error")),
        ("coil_processing_mode", s("none")),
        ("emit_alternate_input", Meta::Bool(false)),
        ("emit_heldout_repetitions", Meta::Bool(false)),
        ("emit_target_alt", Meta::Bool(false)),
        ("repetition_stack", Meta::Bool(false)),
    ];
    o.extend(extra.iter().cloned());
    given(&o)
}

pub(super) fn linked(path: &str, slice: Option<i64>, links: Vec<(&str, String)>) -> Entry {
    let mut e = Entry::new(path.to_owned(), slice);
    e.links = links.into_iter().map(|(r, p)| (r.to_owned(), p)).collect();
    e.meta = vec![("subject_index".into(), Meta::Int(0))];
    if let Some(s) = slice {
        e.meta.push(("slice_index".into(), Meta::Int(s)));
    }
    e
}

/// An alias, its member, its options and one entry.
type Case = (&'static str, &'static str, Vec<(String, Meta)>, Entry);

/// Per alias: its member, its options and one entry over files written under `tag`.
fn cases(tag: &str) -> Vec<Case> {
    let d = scratch(tag);
    let shape = [2, 2, 4, 3];
    let reps: Vec<String> = (0..3)
        .map(|r| h5(&d.join(format!("1001_T1{:02}.h5", r + 1)), shape, r))
        .collect();
    let rep_links = || reps.iter().map(|p| ("rep", p.clone())).collect::<Vec<_>>();
    let series: Vec<(&str, String)> = (0..3)
        .map(|j| ("series", h5(&d.join(format!("c{j}.h5")), shape, 10 + j)))
        .collect();
    let first = series[0].1.clone();
    let mut contrasts = linked(&first, Some(1), series);
    contrasts.derived = vec![
        ("sigma_root".into(), floats(vec![3], vec![1.0, 2.0, 0.5])),
        ("nex_root".into(), floats(vec![3], vec![1.0, 1.5, 2.0])),
    ];
    let mut pairs = Vec::new();
    for (j, role) in ["T1", "T2", "FLAIR"].iter().enumerate() {
        for r in 0..2 {
            pairs.push((
                *role,
                h5(&d.join(format!("{role}_{r}.h5")), shape, 20 + 2 * j + r),
            ));
        }
    }
    let first = pairs[0].1.clone();
    let mut rep_x = linked(&first, Some(1), pairs);
    rep_x.derived = vec![
        ("fits".into(), floats(vec![3, 3], vec![0.0; 9])),
        ("sigma_root".into(), floats(vec![6], vec![1.0; 6])),
    ];
    vec![
        (
            "m4raw_repetition",
            "repetitions",
            repetitions(&[]),
            linked(&reps[0], None, rep_links()),
        ),
        (
            "m4raw_triplet",
            "contrasts",
            given(&[
                ("views", s("fixed")),
                (
                    "contrast_ids",
                    Meta::List(vec![Meta::Int(0), Meta::Int(1), Meta::Int(2)]),
                ),
            ]),
            contrasts,
        ),
        (
            "m4raw_repetition_triplet",
            "repetitions_x_contrasts",
            given(&[("pairs", s("first"))]),
            rep_x,
        ),
        (
            "kspace_volume",
            "merged",
            given(&[]),
            linked(&reps[0], None, rep_links()),
        ),
    ]
}

/// Every image and array of `it` in served order, with its keys, links and notes.
pub(super) fn bytes(it: &Item) -> Vec<(String, Vec<u8>)> {
    let mut out = vec![(
        format!("{:?}|{:?}|{:?}", it.order, it.links, it.notes),
        Vec::new(),
    )];
    for k in &it.order {
        let b = match (it.subject.image(k), it.subject.array(k)) {
            (Ok(im), _) => im.data().bytes().to_vec(),
            (_, Some((a, _))) => a.bytes().to_vec(),
            _ => format!("{:?}", it.subject.get(k)).into_bytes(),
        };
        out.push((k.clone(), b));
    }
    out
}

/// `name` over `e`: the derived entries' digest and item 0 through the heads.
fn served(name: &str, o: &[(String, Meta)], e: &Entry) -> (String, Vec<(String, Vec<u8>)>) {
    let mut entries = vec![e.clone()];
    family::parse(name, o)
        .unwrap()
        .derive(&mut entries)
        .unwrap();
    let digest = Index {
        family: String::new(),
        options: Vec::new(),
        entries: entries.clone(),
    }
    .digest();
    let it = item(&index(name, o.to_vec(), entries), 0, &no_scope()).unwrap();
    (digest, bytes(&it))
}

fn with_group(member: &str, o: &[(String, Meta)]) -> Vec<(String, Meta)> {
    let mut all = vec![("group".to_owned(), s(member))];
    all.extend(o.iter().cloned());
    all
}

#[test]
fn each_alias_builds_its_member_with_the_same_index_digest_and_item_bytes() {
    for (alias, member, o, e) in cases("m9c_alias") {
        let old = served(alias, &o, &e);
        let kind = served("m4raw_group", &with_group(member, &o), &e);
        assert_eq!(old, kind, "{alias} vs m4raw_group:{member}");
        assert!(old.1.len() > 1, "{alias}: no keys served");
    }
}

#[test]
fn a_member_reads_only_its_options() {
    let foreign = [
        ("repetitions", "views", s("none")),
        ("contrasts", "use_repetitions", Meta::Bool(true)),
        ("repetitions_x_contrasts", "nex_shifts", s("estimate")),
        ("merged", "pairs", s("first")),
    ];
    for ((alias, member, o, _), (m, key, v)) in cases("m9c_reads").into_iter().zip(foreign) {
        assert_eq!(member, m);
        let mut o = o;
        o.push((key.to_owned(), v));
        for (name, opts) in [(alias, o.clone()), ("m4raw_group", with_group(member, &o))] {
            let Some(Error::Value(text)) = family::parse(name, &opts).err() else {
                panic!("{name}: {key} must be refused for {member}");
            };
            assert!(
                text.contains(&format!("{name} has no option \"{key}\"")),
                "{text}"
            );
        }
    }
}

#[test]
fn only_repetitions_substitutes_and_draws_follow_the_member() {
    let all = cases("m9c_skip");
    let (_, _, rep_o, rep_e) = &all[0];
    let mut broken = rep_e.clone();
    broken
        .links
        .iter_mut()
        .for_each(|l| l.1 = "/nonexistent/m9c.h5".into());
    let sub = repetitions(&[("substitute_unreadable_groups", Meta::Bool(true))]);
    let it = item(
        &index("m4raw_repetition", sub, vec![broken.clone(), rep_e.clone()]),
        0,
        &no_scope(),
    );
    let it = it.unwrap();
    assert!(
        it.notes[0].starts_with("[M4Raw] Skipping idx=0"),
        "{:?}",
        it.notes
    );
    let held = index(
        "m4raw_repetition",
        rep_o.clone(),
        vec![broken.clone(), rep_e.clone()],
    );
    match item(&held, 0, &no_scope()) {
        Err(Error::Runtime(t)) => assert!(t.contains("does not substitute groups"), "{t}"),
        other => panic!(
            "a held-out split must raise, got {:?}",
            other.map(|i| i.order)
        ),
    }
    let (_, _, vol_o, vol_e) = &all[3];
    let mut gone = vol_e.clone();
    gone.links[0].1 = "/nonexistent/m9c.h5".into();
    let merged = index("kspace_volume", vol_o.clone(), vec![gone, vol_e.clone()]);
    assert!(matches!(item(&merged, 0, &no_scope()), Err(Error::Io(_))));

    let draws = |name: &str, o: Vec<(String, Meta)>| family::parse(name, &o).unwrap().draws();
    assert!(!draws("m4raw_repetition", rep_o.clone()));
    assert!(draws(
        "m4raw_repetition",
        repetitions(&[("input_repetition", s("random")), ("pair_seed", Meta::None)])
    ));
    assert!(!draws("m4raw_triplet", all[1].2.clone()));
    let mut drawn = all[1].2.clone();
    drawn.retain(|(k, _)| k != "views");
    drawn.push(("views".into(), s("drawn")));
    assert!(draws("m4raw_triplet", drawn));
    assert!(!draws("m4raw_repetition_triplet", all[2].2.clone()));
    assert!(draws(
        "m4raw_repetition_triplet",
        given(&[("pairs", s("drawn"))])
    ));
    assert!(!draws("kspace_volume", all[3].2.clone()));
}

//! The triplet members of `m4raw_group` through their heads (M8e-3): `input` is bitwise the
//! families' noise-unit RSS before M8e-3 under single and half precision, no private key survives,
//! the item order and the `target` copy are the owner's, and the order of the heads is pinned: a
//! swap of the combine and the concatenation, or of the concatenation and the views, moves or fails.

use super::super::coils::kspace::image_rss;
use super::super::core::dtype::{DType, as_bytes};
use super::super::core::hdf5_writer::{Dataset, Storage, write};
use super::super::core::strided::View;
use super::super::datasets::family::{Key, Missing};
use super::super::datasets::index::Entry as IndexEntry;
use super::super::datasets::item::Item;
use super::super::datasets::sources::parse_with_heads;
use super::super::sample::Array;
use super::super::sample::Meta;
use super::super::sample::cast_held::as_float;
use super::super::sample::precision::PrecisionPlan;
use super::super::sample::subject::Entry;
use super::heads::{Heads, open};
use num_complex::Complex;
use std::path::PathBuf;

const COILS: [usize; 3] = [2, 3, 4];
const SLICES: usize = 2;
const SIGMA: [f64; 3] = [0.37, 1.9, 7.3];
const NEX: [f64; 3] = [std::f64::consts::SQRT_2, 1.7320508075688772, 1.0];

fn slice(j: usize, s: usize) -> Vec<Complex<f32>> {
    (0..COILS[j] * 4 * 6)
        .map(|i| {
            let t = (i * 7 + j * 13 + s * 29) as f32;
            Complex::new((t * 0.37).sin() * 300.0, (t * 0.11).cos() * 170.0 - 9.0)
        })
        .collect()
}

fn files(tag: &str, n: usize, coils: impl Fn(usize) -> usize) -> Vec<String> {
    let d: PathBuf =
        std::env::temp_dir().join(format!("spectramr_m8e3_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    (0..n)
        .map(|f| {
            let p = d.join(format!("s{f}.h5"));
            let k: Vec<Complex<f32>> = (0..SLICES).flat_map(|s| slice(coils(f), s)).collect();
            let shape = vec![SLICES, COILS[coils(f)], 4, 6];
            let v = View::contiguous(as_bytes(&k), shape, 8).unwrap();
            let ds = Dataset {
                name: "kspace",
                view: &v,
                dtype: DType::C64,
                big: false,
                storage: Storage::Contiguous,
            };
            write(std::fs::File::create(&p).unwrap(), &[ds], &[], 1).unwrap();
            p.to_string_lossy().into_owned()
        })
        .collect()
}

fn floats(v: &[f64]) -> Meta {
    Meta::Floats {
        shape: vec![v.len()],
        values: v.to_vec(),
        f32: false,
    }
}

fn stamps() -> Vec<(String, Meta)> {
    vec![
        ("subject_index".into(), Meta::Int(0)),
        ("slice_index".into(), Meta::Int(1)),
    ]
}

fn options(precision: &str, extra: &[(&str, Meta)]) -> Vec<(String, Meta)> {
    let mut o = vec![
        ("precision".to_owned(), Meta::Str(precision.into())),
        ("compute".to_owned(), Meta::None),
    ];
    o.extend(extra.iter().map(|(k, v)| ((*k).to_owned(), v.clone())));
    o
}

fn triplet_options(precision: &str) -> Vec<(String, Meta)> {
    let ids = Meta::List((0..3).map(Meta::Int).collect());
    options(
        precision,
        &[
            ("views", Meta::Str("fixed".into())),
            ("contrast_ids", ids),
            ("group", Meta::Str("contrasts".into())),
        ],
    )
}

fn headed(name: &str, o: &[(String, Meta)], e: &IndexEntry) -> Item {
    let key: Key = Err(Missing::Scope);
    let (family, heads) = open(name, o).unwrap();
    let mut item = family.item(1, e, &key).unwrap();
    heads.apply(&mut item, &key).unwrap();
    item
}

/// The pre-M8e-3 `series` of contrast `j` at slice 1 divided by `by`, cast by `plan`.
fn before(j: usize, by: &[f64], plan: &PrecisionPlan) -> Vec<u8> {
    let k = slice(j, 1);
    let rss = image_rss(&k, [COILS[j], 4, 6, 1], 1, 1).unwrap();
    let v: Vec<f32> = rss
        .into_iter()
        .map(|v| by.iter().fold(v, |v, d| v / *d as f32))
        .collect();
    as_float(Array::owned(&[1, 4, 6, 1], v).unwrap(), plan)
        .unwrap()
        .bytes()
        .to_vec()
}

fn image_bytes(item: &Item, k: &str) -> Vec<u8> {
    match item.subject.get(k) {
        Some(Entry::Image(im)) => im.data().bytes().to_vec(),
        _ => panic!("{k} is not an image"),
    }
}

fn no_private(item: &Item) {
    let left: Vec<&str> = item.subject.keys().filter(|k| k.starts_with('_')).collect();
    assert!(left.is_empty(), "private keys left in the item: {left:?}");
    assert!(
        item.order.iter().all(|k| !k.starts_with('_')),
        "{:?}",
        item.order
    );
}

fn triplet_entry(paths: &[String]) -> IndexEntry {
    let mut e = IndexEntry::new(paths[0].clone(), Some(1));
    e.links = paths.iter().map(|p| ("series".into(), p.clone())).collect();
    e.derived = vec![
        ("sigma_root".into(), floats(&SIGMA)),
        ("nex_root".into(), floats(&NEX)),
    ];
    e.meta = stamps();
    e
}

#[test]
fn the_triplet_heads_serve_the_families_bytes_in_the_owners_order() {
    let e = triplet_entry(&files("triplet", 3, |f| f));
    for precision in ["single", "half"] {
        let plan = PrecisionPlan::named(precision, None).unwrap();
        let item = headed("m4raw_group", &triplet_options(precision), &e);
        let want: Vec<u8> = (0..3)
            .flat_map(|j| before(j, &[SIGMA[j], NEX[j]], &plan))
            .collect();
        assert_eq!(image_bytes(&item, "input"), want, "{precision}");
        no_private(&item);
        // `target` is a copy, not a link: a write to one never reaches the other.
        assert!(item.links.is_empty());
        assert_eq!(image_bytes(&item, "target"), want, "{precision}");
        let order: Vec<&str> = item.order.iter().map(String::as_str).collect();
        let owner = [
            "input",
            "target",
            "view_a",
            "view_b",
            "contrast_idx_a",
            "contrast_idx_b",
            "subject_index",
            "slice_index",
        ];
        assert_eq!(order, owner);
        // Item 1 under the fixed rotation is the pair (1, 2).
        let (view, _) = item.subject.array("view_a").unwrap();
        let n = want.len() / 3;
        assert_eq!(view.bytes(), &want[n..2 * n]);
        assert!(matches!(
            item.subject.get("contrast_idx_b"),
            Some(Entry::Meta(Meta::Int(2)))
        ));
    }
}

/// The triplet's item 1 with its heads applied in the order `perm` gives.
fn permuted(perm: [usize; 3]) -> Result<Item, String> {
    let e = triplet_entry(&files("perm", 3, |f| f));
    let o = triplet_options("single");
    let (family, given) = parse_with_heads("m4raw_group", &o).unwrap();
    let given = perm.iter().map(|&i| given[i].clone()).collect();
    let heads = Heads::build("m4raw_group", &given).unwrap();
    let key: Key = Err(Missing::Scope);
    let mut item = family.item(1, &e, &key).unwrap();
    heads.apply(&mut item, &key).map_err(|x| x.to_string())?;
    Ok(item)
}

#[test]
fn a_swap_of_the_triplet_heads_moves_the_input_or_fails() {
    let declared = permuted([0, 1, 2]).unwrap();
    if let Ok(swapped) = permuted([1, 0, 2]) {
        assert_ne!(
            image_bytes(&swapped, "input"),
            image_bytes(&declared, "input")
        );
    }
    assert!(
        permuted([0, 2, 1]).is_err(),
        "the views need the concatenated input"
    );
}

#[test]
fn the_table_names_a_repeated_stage_with_its_member_and_a_single_one_without() {
    let kinds: Vec<String> = super::table::plane_table()
        .into_iter()
        .filter(|r| r.area == "head")
        .map(|r| r.kind)
        .collect();
    let has = |k: &str| kinds.iter().any(|x| x == k);
    for member in ["repetitions", "contrasts", "repetitions_x_contrasts"] {
        assert!(
            has(&format!("m4raw_group/CoilCombineTransform@{member}")),
            "{kinds:?}"
        );
    }
    assert!(has("m4raw_group/ContrastViews"), "{kinds:?}");
    assert!(!has("m4raw_triplet/CoilCombineTransform"), "{kinds:?}");
    assert!(!has("m4raw_repetition/CoilCombineTransform"), "{kinds:?}");
    assert!(!has("m4raw_group/CoilCombineTransform"), "{kinds:?}");
}

#[test]
fn the_repetition_triplet_heads_serve_the_families_bytes() {
    // Two repetitions per contrast, no fit: input is each contrast's first, target its second.
    let paths = files("reps", 6, |f| f / 2);
    let mut e = IndexEntry::new(paths[0].clone(), Some(1));
    let roles = ["T1", "T1", "T2", "T2", "FLAIR", "FLAIR"];
    e.links = roles
        .iter()
        .zip(&paths)
        .map(|(r, p)| ((*r).into(), p.clone()))
        .collect();
    let sigma = [0.5, 0.25, 3.0, 1.5, 9.0, 4.5];
    e.derived = vec![
        (
            "fits".into(),
            Meta::Floats {
                shape: vec![3, 3],
                values: vec![0.0; 9],
                f32: false,
            },
        ),
        ("sigma_root".into(), floats(&sigma)),
    ];
    e.meta = stamps();
    let o = options(
        "single",
        &[
            ("pairs", Meta::Str("first".into())),
            ("group", Meta::Str("repetitions_x_contrasts".into())),
        ],
    );
    let item = headed("m4raw_group", &o, &e);
    let plan = PrecisionPlan::named("single", None).unwrap();
    let input: Vec<u8> = (0..3)
        .flat_map(|j| before(j, &[sigma[2 * j]], &plan))
        .collect();
    let target: Vec<u8> = (0..3)
        .flat_map(|j| before(j, &[sigma[2 * j + 1]], &plan))
        .collect();
    assert_eq!(image_bytes(&item, "input"), input);
    assert_eq!(image_bytes(&item, "target"), target);
    no_private(&item);
    let order: Vec<&str> = item.order.iter().map(String::as_str).collect();
    assert_eq!(
        order,
        [
            "input",
            "target",
            "noise_power",
            "subject_index",
            "slice_index"
        ]
    );
}

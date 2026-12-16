//! The `merged` member of `m4raw_group` (alias `kspace_volume`): its family serves the kept
//! repetitions stacked and the member-scoped head `RepetitionAverage` merges them in the item path,
//! to the bytes of `kernels::repetition::phase_aligned_mean` over the same repetitions. The order
//! of the merge is pinned: the swapped order (the mean, then its alignment onto repetition 0) is a
//! different value. Other members do not run the head.

use super::super::core::dtype::{DType, as_bytes};
use super::super::core::hdf5_writer::{Dataset, Storage, write};
use super::super::core::strided::View;
use super::super::datasets::family::{Key, Missing};
use super::super::datasets::index::Entry as IndexEntry;
use super::super::datasets::item::Item;
use super::super::datasets::sources::parse_with_heads;
use super::super::kernels::repetition::{
    aligned_mean_reference as phase_aligned_mean, mean, phase_align,
};
use super::super::sample::Meta;
use super::super::sample::subject::Entry;
use super::heads::open;
use num_complex::Complex;
use std::path::PathBuf;

const SHAPE: [usize; 4] = [2, 2, 4, 3];

fn rep(r: usize) -> Vec<Complex<f32>> {
    let n: usize = SHAPE.iter().product();
    (0..n)
        .map(|i| {
            let base = Complex::new((i % 7) as f32 - 3.0, (i % 5) as f32 * 0.5 + 0.25);
            base * Complex::from_polar(1.0 + 0.1 * r as f32, 0.4 + 0.9 * r as f32)
                + Complex::new(0.01 * (i * r) as f32, -0.02 * r as f32)
        })
        .collect()
}

fn files(tag: &str) -> Vec<String> {
    let d: PathBuf =
        std::env::temp_dir().join(format!("spectramr_c8d_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    (0..3)
        .map(|r| {
            let p = d.join(format!("rep{r}.h5"));
            let k = rep(r);
            let v = View::contiguous(as_bytes(&k), SHAPE.to_vec(), 8).unwrap();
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

fn pc() -> Vec<(String, Meta)> {
    vec![
        ("precision".into(), Meta::Str("single".into())),
        ("compute".into(), Meta::None),
    ]
}

fn entry(paths: &[String]) -> IndexEntry {
    let mut e = IndexEntry::new(paths[0].clone(), None);
    e.links = paths.iter().map(|p| ("rep".into(), p.clone())).collect();
    e
}

fn kspace(item: &Item) -> (Vec<usize>, Vec<Complex<f32>>) {
    match item.subject.get("kspace") {
        Some(Entry::Image(im)) => (
            im.data().shape().to_vec(),
            im.data().view::<Complex<f32>>().unwrap().to_vec(),
        ),
        _ => panic!("kspace is not an image"),
    }
}

/// Item 0 of `e` under source `name`, without and with its heads.
fn items(name: &str, options: &[(String, Meta)], e: &IndexEntry) -> (Item, Item) {
    let key: Key = Err(Missing::Scope);
    let (family, heads) = open(name, options).unwrap();
    let bare = family.item(0, e, &key).unwrap();
    let mut headed = bare.clone();
    heads.apply(&mut headed, &key).unwrap();
    (bare, headed)
}

#[test]
fn the_merged_member_merges_in_its_head_to_the_kernels_bytes() {
    let paths = files("merge");
    let e = entry(&paths);
    let (bare, headed) = items("kspace_volume", &pc(), &e);
    // The family alone serves the stack; the head is what merges (observed, not assumed).
    let (stack_shape, _) = kspace(&bare);
    assert_eq!(
        stack_shape,
        vec![3 * SHAPE[0], SHAPE[1], SHAPE[2], SHAPE[3]]
    );
    let (shape, got) = kspace(&headed);
    assert_eq!(shape, SHAPE.to_vec());
    let reps: Vec<Vec<Complex<f32>>> = (0..3).map(rep).collect();
    let views: Vec<&[Complex<f32>]> = reps.iter().map(Vec::as_slice).collect();
    let want = phase_aligned_mean(&views, SHAPE[2] * SHAPE[3]).unwrap();
    assert_eq!(as_bytes(&got), as_bytes(&want));
    assert_eq!(headed.order, vec!["kspace".to_owned(), "n_reps".to_owned()]);
    assert!(matches!(
        headed.subject.get("n_reps"),
        Some(Entry::Meta(Meta::Int(3)))
    ));

    // The kind under `group: merged` runs the same head to the same bytes.
    let mut kind = pc();
    kind.push(("group".into(), Meta::Str("merged".into())));
    let (_, by_kind) = items("m4raw_group", &kind, &e);
    assert_eq!(as_bytes(&kspace(&by_kind).1), as_bytes(&got));

    // Swapped order: the mean first, then aligned onto repetition 0. Must not be the head's value.
    let swapped = phase_align(&mean(&views).unwrap(), views[0], SHAPE[2] * SHAPE[3]).unwrap();
    assert_ne!(as_bytes(&swapped), as_bytes(&got));
}

#[test]
fn a_member_scoped_head_runs_on_its_member_only() {
    let given = |name: &str, extra: &[(&str, &str)]| {
        let mut o = pc();
        o.extend(
            extra
                .iter()
                .map(|(k, v)| ((*k).to_owned(), Meta::Str((*v).into()))),
        );
        let (_, g) = parse_with_heads(name, &o).unwrap();
        g.iter().map(|(s, _)| *s).collect::<Vec<_>>()
    };
    assert_eq!(given("kspace_volume", &[]), vec!["RepetitionAverage"]);
    assert_eq!(
        given("m4raw_group", &[("group", "merged")]),
        vec!["RepetitionAverage"]
    );
    assert_eq!(
        given("m4raw_repetition_triplet", &[("pairs", "first")]),
        vec![
            "AcquiredNoisePower",
            "RepetitionRegister",
            "CoilCombineTransform",
            "ConcatRole"
        ]
    );
    let refused = parse_with_heads("m4raw_repetition_triplet", &{
        let mut o = pc();
        o.push(("pairs".into(), Meta::Str("first".into())));
        o.push((
            "head.RepetitionAverage.mode".into(),
            Meta::Str("mean".into()),
        ));
        o
    });
    let text = format!(
        "{}",
        refused.err().expect("another member has no such head")
    );
    assert!(
        text.contains("has no head stage \"RepetitionAverage\""),
        "{text}"
    );
}

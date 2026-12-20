//! `volume` layout `frames` against a scalar reference: the frame axis moved to the channel slot from NIfTI and
//! `.npy` on every axis, the sibling and self targets, the stamps, thread independence and the
//! owner's refusals.

use super::super::core::dtype::DType;
use super::super::core::error::Error;
use super::super::sample::{Entry as Slot, Meta};
use super::index::Entry;
use super::tests_files::{
    index, indices, item, nifti, no_scope, npy, one_vs_four, options as base_options, scratch, val,
};

/// The common options under `volume` with `layout` picking `frames` (formerly `cine`).
fn options(extra: &[(&str, Meta)]) -> Vec<(String, Meta)> {
    let mut o = base_options(extra);
    o.push(("layout".into(), Meta::Str("frames".into())));
    o
}

fn opts(axis: i64, total: Option<i64>, source: &str) -> Vec<(String, Meta)> {
    options(&[
        ("frame_axis", Meta::Int(axis)),
        ("total_frames", total.map_or(Meta::None, Meta::Int)),
        ("target_source", Meta::Str(source.into())),
    ])
}

fn entry(path: &str, target: Option<&str>) -> Entry {
    let mut e = Entry::new(path.into(), None);
    if let Some(t) = target {
        e.links.push(("target".into(), t.into()));
    }
    e.meta = vec![
        ("subject_id".into(), Meta::Str("subj".into())),
        ("file_id".into(), Meta::Str("fid".into())),
    ];
    e
}

/// `_frame_axis_to_channel` of a volume holding `f`: frames first, the rest in order.
fn reference(
    shape: [usize; 4],
    axis: usize,
    f: &dyn Fn(&[usize]) -> f32,
) -> (Vec<usize>, Vec<f32>) {
    let order: Vec<usize> = std::iter::once(axis)
        .chain((0..4).filter(|&a| a != axis))
        .collect();
    let out: Vec<usize> = order.iter().map(|&a| shape[a]).collect();
    let v = indices(&out, true)
        .iter()
        .map(|o| {
            let mut nat = [0usize; 4];
            for (j, &a) in order.iter().enumerate() {
                nat[a] = o[j];
            }
            f(&nat)
        })
        .collect();
    (out, v)
}

fn image(it: &super::item::Item, name: &str) -> (Vec<usize>, Vec<f32>) {
    let x = it.subject.image(name).unwrap().data();
    (x.shape().to_vec(), x.view::<f32>().unwrap().to_vec())
}

#[test]
fn every_frame_axis_moves_to_the_channel_slot_with_a_sibling_target() {
    let d = scratch("cine_axes");
    let shape = [3usize, 4, 2, 5];
    let twin = |i: &[usize]| val(i) + 0.25;
    let files = [
        (
            nifti(&d.join("a.nii"), &shape, &val),
            nifti(&d.join("a_gt.nii.gz"), &shape, &twin),
        ),
        (
            npy(&d.join("b.npy"), &shape, DType::F64, &val),
            npy(&d.join("b_gt.npy"), &shape, DType::F32, &twin),
        ),
    ];
    for axis in 0..4 {
        for (p, t) in &files {
            let idx = index(
                "volume",
                opts(axis as i64, None, "sibling"),
                vec![entry(p, Some(t))],
            );
            let it = item(&idx, 0, &no_scope()).unwrap();
            assert_eq!(
                it.order,
                [
                    "input",
                    "frame_order",
                    "n_frames",
                    "subject_id",
                    "file_id",
                    "target"
                ]
            );
            assert_eq!(
                image(&it, "input"),
                reference(shape, axis, &val),
                "{p} axis {axis}"
            );
            assert_eq!(
                image(&it, "target"),
                reference(shape, axis, &twin),
                "{t} axis {axis}"
            );
            let n = shape[axis] as i64;
            match it.subject.get("frame_order") {
                Some(Slot::Meta(Meta::List(l))) => {
                    assert_eq!(l, &(0..n).map(Meta::Int).collect::<Vec<_>>())
                }
                other => panic!("{other:?}"),
            }
            assert!(
                matches!(it.subject.get("n_frames"), Some(Slot::Meta(Meta::Int(k))) if *k == n)
            );
        }
    }
}

#[test]
fn a_self_target_is_a_copy_of_the_input() {
    let d = scratch("cine_self");
    let p = nifti(&d.join("a.nii"), &[3, 4, 2, 5], &val);
    let idx = index("volume", opts(3, Some(5), "self"), vec![entry(&p, None)]);
    let it = item(&idx, 0, &no_scope()).unwrap();
    let (input, target) = (image(&it, "input"), image(&it, "target"));
    assert_eq!(input, target);
    let a = it.subject.image("input").unwrap().data().bytes().as_ptr();
    assert_ne!(
        a,
        it.subject.image("target").unwrap().data().bytes().as_ptr()
    );
}

#[test]
fn one_and_four_threads_serve_the_same_bytes() {
    let d = scratch("cine_threads");
    let shape = [6usize, 5, 3, 4];
    let entries = (0..6)
        .map(|k| {
            entry(
                &nifti(&d.join(format!("v{k}.nii")), &shape, &|i| val(i) + k as f32),
                None,
            )
        })
        .collect();
    let idx = index("volume", opts(1, None, "self"), entries);
    one_vs_four(&idx, 6, &no_scope(), "input");
}

#[test]
fn the_owners_refusals_raise() {
    let d = scratch("cine_bad");
    let p = nifti(&d.join("a.nii"), &[3, 4, 2, 5], &val);
    let flat = npy(&d.join("flat.npy"), &[3, 4, 2], DType::F32, &val);
    let odd = d.join("a.mha").to_string_lossy().into_owned();
    let cut = d.join("cut.nii");
    std::fs::write(&cut, &std::fs::read(&p).unwrap()[..400]).unwrap();
    let cut = cut.to_string_lossy().into_owned();
    let value = |o: Vec<(String, Meta)>, e: Entry, want: &str| match item(
        &index("volume", o, vec![e]),
        0,
        &no_scope(),
    ) {
        Err(Error::Value(m)) => assert!(m.contains(want), "{m}"),
        other => panic!("{want}: {:?}", other.map(|_| ())),
    };
    value(
        opts(3, Some(4), "self"),
        entry(&p, None),
        "has 5 frames along axis 3",
    );
    value(
        opts(3, None, "self"),
        entry(&flat, None),
        "Expected 4D cine volume",
    );
    value(
        opts(3, None, "self"),
        entry(&odd, None),
        "Unsupported cine format",
    );
    value(
        opts(3, None, "sibling"),
        entry(&p, None),
        "carries no 'target_path'",
    );
    value(
        opts(4, None, "self"),
        entry(&p, None),
        "frame_axis must be in [0, 3]",
    );
    value(opts(3, None, "mirror"), entry(&p, None), "target_source");
    for bad in [d.join("absent.nii").to_string_lossy().into_owned(), cut] {
        let idx = index("volume", opts(3, None, "self"), vec![entry(&bad, None)]);
        assert!(item(&idx, 0, &no_scope()).is_err(), "{bad}");
    }
}

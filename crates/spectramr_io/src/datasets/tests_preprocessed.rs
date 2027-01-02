//! `preprocessed` against a scalar reference: image roles by rank, k-space roles in the writer's
//! layout, `|maps|` beside the maps, the stamps' order, thread independence and the refusals.

use super::super::core::dtype::DType;
use super::super::core::error::Error;
use super::super::core::npy_writer;
use super::super::sample::Meta;
use super::index::{Entry, Index};
use super::item::Item;
use super::tests_files::{
    index, indices, item, nifti, no_scope, npy, one_vs_four, options, scratch, val,
};
use num_complex::Complex;
use std::path::Path;

fn opts(kspace: &[&str]) -> Vec<(String, Meta)> {
    let roles = kspace.iter().map(|r| Meta::Str((*r).into())).collect();
    options(&[("kspace_roles", Meta::List(roles))])
}

/// A complex64 `.npy` of `shape`: element `i` is `val(i) + 1j * (val(i) + 0.25)`.
fn npy_c64(path: &Path, shape: &[usize]) -> String {
    let mut out =
        npy_writer::header(&npy_writer::descr(DType::C64, false).unwrap(), false, shape).unwrap();
    for i in indices(shape, true) {
        out.extend(val(&i).to_le_bytes());
        out.extend((val(&i) + 0.25).to_le_bytes());
    }
    std::fs::write(path, out).unwrap();
    path.to_string_lossy().into_owned()
}

fn entry(input: String, target: String, maps: Option<String>) -> Entry {
    let mut e = Entry::new(input, None);
    e.links = vec![("target".into(), target)];
    e.links.extend(maps.map(|m| ("sensitivity".to_owned(), m)));
    e.meta = vec![
        (
            "statistics".into(),
            Meta::Map(vec![("mean".into(), Meta::Float(0.5))]),
        ),
        ("source_path".into(), Meta::Str("in".into())),
        ("subject_id".into(), Meta::Str("s1".into())),
        ("task_type".into(), Meta::Str("reconstruction".into())),
    ];
    e
}

fn data(it: &Item, name: &str) -> (Vec<usize>, DType, Vec<u8>) {
    let x = it.subject.image(name).unwrap().data();
    (x.shape().to_vec(), x.dtype(), x.bytes().to_vec())
}

fn f32_bytes(v: impl Iterator<Item = f32>) -> Vec<u8> {
    v.flat_map(f32::to_le_bytes).collect()
}

#[test]
fn image_roles_maps_and_stamps_are_served_in_the_owners_order() {
    let d = scratch("pre_image");
    let input = npy(&d.join("s1.npy"), &[2, 3, 4], DType::F64, &val);
    let target = nifti(&d.join("s1_rss.nii.gz"), &[4, 3, 2], &|i| val(i) * 2.0);
    let maps = npy_c64(&d.join("s1_coil_maps.npy"), &[2, 3, 4]);
    let idx = index(
        "preprocessed",
        opts(&[]),
        vec![entry(input, target, Some(maps))],
    );
    let it = item(&idx, 0, &no_scope()).unwrap();
    assert_eq!(
        it.order,
        [
            "target",
            "input",
            "sensitivity",
            "sensitivity_complex",
            "statistics",
            "source_path",
            "subject_id",
            "task_type"
        ]
    );
    assert_eq!(it.plain, ["statistics"]);
    let c = indices(&[2, 3, 4], true);
    let want = f32_bytes(c.iter().map(|i| val(i)));
    assert_eq!(data(&it, "input"), (vec![2, 3, 4, 1], DType::F32, want));
    let t = f32_bytes(indices(&[4, 3, 2], true).iter().map(|i| val(i) * 2.0));
    assert_eq!(data(&it, "target"), (vec![4, 3, 2, 1], DType::F32, t));
    let mag = f32_bytes(c.iter().map(|i| {
        let (re, im) = (f64::from(val(i)), f64::from(val(i) + 0.25));
        (re * re + im * im).sqrt() as f32
    }));
    assert_eq!(
        data(&it, "sensitivity"),
        (vec![2, 3, 4, 1], DType::F32, mag)
    );
    let (sh, dt, _) = data(&it, "sensitivity_complex");
    assert_eq!((sh, dt), (vec![2, 3, 4, 1], DType::C64));
}

#[test]
fn kspace_roles_take_the_writers_layout() {
    let d = scratch("pre_kspace");
    let k3 = npy_c64(&d.join("k3.npy"), &[3, 4, 5]);
    let k4 = npy_c64(&d.join("k4.npy"), &[2, 3, 4, 5]);
    let img = nifti(&d.join("img.nii"), &[4, 5], &val);
    let idx = index(
        "preprocessed",
        opts(&["input"]),
        vec![entry(k3, img.clone(), None), entry(k4, img, None)],
    );
    let it = item(&idx, 0, &no_scope()).unwrap();
    let (sh, dt, bytes) = data(&it, "input");
    assert_eq!((sh, dt), (vec![1, 4, 5, 3], DType::C64));
    let got: Vec<Complex<f32>> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| {
            let f = |k: usize| f32::from_le_bytes(b[k..k + 4].try_into().unwrap());
            Complex::new(f(0), f(4))
        })
        .collect();
    let want: Vec<Complex<f32>> = indices(&[1, 4, 5, 3], true)
        .iter()
        .map(|i| {
            let s = [i[3], i[1], i[2]];
            Complex::new(val(&s), val(&s) + 0.25)
        })
        .collect();
    assert_eq!(got, want);
    assert_eq!(data(&it, "target").0, [1, 4, 5, 1]);
    let it = item(&idx, 1, &no_scope()).unwrap();
    assert_eq!(data(&it, "input").0, [3, 4, 5, 2]);
}

#[test]
fn one_and_four_threads_serve_the_same_bytes() {
    let d = scratch("pre_threads");
    let entries = (0..6)
        .map(|k| {
            let input = npy(&d.join(format!("s{k}.npy")), &[2, 3, 4], DType::F32, &val);
            let maps = npy_c64(&d.join(format!("s{k}_maps.npy")), &[2, 3, 4]);
            entry(input.clone(), input, Some(maps))
        })
        .collect();
    let idx = index("preprocessed", opts(&[]), entries);
    one_vs_four(&idx, 6, &no_scope(), "sensitivity");
    one_vs_four(&idx, 6, &no_scope(), "input");
}

fn first_err(idx: &Index) -> Error {
    item(idx, 0, &no_scope()).expect_err("an error")
}

#[test]
fn bad_files_shapes_and_options_raise() {
    let d = scratch("pre_bad");
    let good = npy(&d.join("s.npy"), &[2, 3, 4], DType::F32, &val);
    let one = |input: String, kspace: &[&str]| {
        index(
            "preprocessed",
            opts(kspace),
            vec![entry(input, good.clone(), None)],
        )
    };
    let e = first_err(&one(d.join("s.mha").to_string_lossy().into(), &[]));
    assert!(matches!(e, Error::Value(m) if m.starts_with("Unsupported file format: .mha")));
    assert!(
        item(
            &one(d.join("gone.npy").to_string_lossy().into(), &[]),
            0,
            &no_scope()
        )
        .is_err()
    );
    let corrupt = d.join("bad.npy");
    std::fs::write(&corrupt, b"not a numpy file").unwrap();
    assert!(item(&one(corrupt.to_string_lossy().into(), &[]), 0, &no_scope()).is_err());
    let k5 = npy_c64(&d.join("k5.npy"), &[1, 1, 2, 3, 4]);
    let e = first_err(&one(k5.clone(), &["input"]));
    assert!(matches!(e, Error::Value(m) if m.ends_with(
        "k-space of shape (1, 1, 2, 3, 4); expected (S, H, W) or (S, coils, H, W)."
    )));
    let e = first_err(&one(good.clone(), &["graph"]));
    assert!(matches!(e, Error::Value(m) if m.contains("kspace_roles")));
    let mut extra = opts(&[]);
    extra.push(("output_domain".into(), Meta::Str("graph".into())));
    let idx = index(
        "preprocessed",
        extra,
        vec![entry(good.clone(), good.clone(), None)],
    );
    assert!(item(&idx, 0, &no_scope()).is_err());
}

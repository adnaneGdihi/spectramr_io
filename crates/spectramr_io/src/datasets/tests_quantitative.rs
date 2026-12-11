//! `quantitative` (`volume` member `maps`) against a scalar reference: inputs concatenated on axis
//! 0, the maps by name and stacked as `target`, the leading axes of 2-D and 3-D volumes, the
//! min-max map, float promotion in the concatenation, thread independence, the old name against the
//! kind, the shared NIfTI read, and the refusals.

use super::super::core::dtype::DType;
use super::super::core::error::Error;
use super::super::sample::Meta;
use super::index::{Entry, Index};
use super::tests_files::{
    index, indices, item, nifti, no_scope, npy, one_vs_four, options, scratch, val,
};

const MAPS: [&str; 2] = ["t1", "pd"];

fn entry(inputs: &[String], maps: &[(&str, String)]) -> Entry {
    let mut e = Entry::new(inputs[0].clone(), None);
    e.links = inputs[1..]
        .iter()
        .map(|p| ("input".to_owned(), p.clone()))
        .collect();
    e.links
        .extend(maps.iter().map(|(n, p)| (format!("map:{n}"), p.clone())));
    e.meta = vec![
        ("subject_id".into(), Meta::Str("s1".into())),
        ("file_id".into(), Meta::Str("f1".into())),
    ];
    e
}

fn opts(units: &str, precision: &str) -> Vec<(String, Meta)> {
    let mut o = options(&[
        (
            "target_maps",
            Meta::List(MAPS.iter().map(|m| Meta::Str((*m).into())).collect()),
        ),
        ("units", Meta::Str(units.into())),
    ]);
    o[0].1 = Meta::Str(precision.into());
    o
}

/// Three inputs and the two maps of a `[4, 3, 2]` volume, NIfTI and `.npy`; map `k` adds `10 k`.
fn corpus(tag: &str, map_dtype: DType) -> Vec<Entry> {
    let d = scratch(tag);
    let shape = [4usize, 3, 2];
    let inputs = vec![
        nifti(&d.join("c0.nii"), &shape, &val),
        npy(&d.join("c1.npy"), &shape, DType::F32, &|i| val(i) + 1.0),
        nifti(&d.join("c2.nii.gz"), &shape, &|i| val(i) + 2.0),
    ];
    let maps = vec![
        ("t1", nifti(&d.join("t1.nii"), &shape, &|i| val(i) * 3.0)),
        (
            "pd",
            npy(&d.join("pd.npy"), &shape, map_dtype, &|i| val(i) + 10.0),
        ),
    ];
    vec![entry(&inputs, &maps)]
}

fn values(it: &super::item::Item, name: &str) -> (Vec<usize>, DType, Vec<f64>) {
    let x = it.subject.image(name).unwrap().data();
    let v = match x.dtype() {
        DType::F64 => x.view::<f64>().unwrap().to_vec(),
        _ => x.view::<f32>().unwrap().iter().map(|&v| v as f64).collect(),
    };
    (x.shape().to_vec(), x.dtype(), v)
}

fn volume(f: &dyn Fn(&[usize]) -> f32) -> Vec<f64> {
    indices(&[4, 3, 2], true)
        .iter()
        .map(|i| f(i) as f64)
        .collect()
}

#[test]
fn inputs_and_maps_are_served_as_the_owner_stacks_them() {
    let idx = index(
        "quantitative",
        opts("physical", "single"),
        corpus("q_basic", DType::F32),
    );
    let it = item(&idx, 0, &no_scope()).unwrap();
    assert_eq!(
        it.order,
        ["input", "subject_id", "file_id", "t1", "pd", "target"]
    );
    let (sh, dt, v) = values(&it, "input");
    assert_eq!((sh, dt), (vec![3, 4, 3, 2], DType::F32));
    let want: Vec<f64> = (0..3)
        .flat_map(|k| volume(&|i| val(i) + k as f32))
        .collect();
    assert_eq!(v, want);
    let t1 = volume(&|i| val(i) * 3.0);
    let pd = volume(&|i| val(i) + 10.0);
    assert_eq!(values(&it, "t1").2, t1);
    assert_eq!(values(&it, "pd").2, pd);
    let (sh, _, v) = values(&it, "target");
    assert_eq!(sh, [2, 4, 3, 2]);
    assert_eq!(v, [t1, pd].concat());
}

#[test]
fn normalized_maps_are_min_max_scaled_in_their_dtype() {
    let idx = index(
        "quantitative",
        opts("normalized", "single"),
        corpus("q_norm", DType::F32),
    );
    let it = item(&idx, 0, &no_scope()).unwrap();
    let raw: Vec<f32> = indices(&[4, 3, 2], true)
        .iter()
        .map(|i| val(i) * 3.0)
        .collect();
    let (lo, hi) = raw
        .iter()
        .fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
    let want: Vec<f64> = raw
        .iter()
        .map(|&x| ((x - lo) / (hi - lo) * 1.0 + 0.0) as f64)
        .collect();
    assert_eq!(values(&it, "t1").2, want);
    assert_eq!(values(&it, "input").2[..24], volume(&val)[..]);
}

#[test]
fn a_wider_map_promotes_the_target_and_2d_volumes_gain_both_axes() {
    let idx = index(
        "quantitative",
        opts("physical", "header"),
        corpus("q_wide", DType::F64),
    );
    let it = item(&idx, 0, &no_scope()).unwrap();
    assert_eq!(values(&it, "t1").1, DType::F32);
    assert_eq!(values(&it, "pd").1, DType::F64);
    let (_, dt, v) = values(&it, "target");
    assert_eq!(dt, DType::F64);
    assert_eq!(v[..24], volume(&|i| val(i) * 3.0)[..]);
    let d = scratch("q_flat");
    let flat = nifti(&d.join("flat.nii"), &[4, 3], &val);
    let mut e = entry(
        std::slice::from_ref(&flat),
        &[("t1", flat.clone()), ("pd", flat.clone())],
    );
    e.meta.clear();
    let idx = index("quantitative", opts("physical", "single"), vec![e]);
    let it = item(&idx, 0, &no_scope()).unwrap();
    assert_eq!(values(&it, "input").0, [1, 4, 3, 1]);
}

#[test]
fn one_and_four_threads_serve_the_same_bytes() {
    let mut entries = Vec::new();
    for k in 0..6 {
        entries.extend(corpus(&format!("q_threads{k}"), DType::F32));
    }
    let idx = index("quantitative", opts("normalized", "single"), entries);
    one_vs_four(&idx, 6, &no_scope(), "target");
}

fn first_err(idx: &Index) -> Error {
    item(idx, 0, &no_scope()).expect_err("an error")
}

fn kind_opts(units: &str) -> Vec<(String, Meta)> {
    let mut o = opts(units, "single");
    o.insert(0, ("layout".into(), Meta::Str("maps".into())));
    o
}

#[test]
fn the_old_name_is_volume_member_maps_with_its_heads() {
    let old = index(
        "quantitative",
        opts("normalized", "single"),
        corpus("q_old", DType::F32),
    );
    let kind = index(
        "volume",
        kind_opts("normalized"),
        corpus("q_kind", DType::F32),
    );
    let (a, b) = (
        item(&old, 0, &no_scope()).unwrap(),
        item(&kind, 0, &no_scope()).unwrap(),
    );
    assert_eq!(a.order, b.order);
    for k in ["input", "t1", "pd", "target"] {
        let (x, y) = (a.subject.image(k).unwrap(), b.subject.image(k).unwrap());
        assert_eq!(x.data().bytes(), y.data().bytes(), "{k}");
    }
}

#[test]
fn the_maps_options_are_member_maps_own() {
    let mut images = opts("physical", "single");
    images.insert(0, ("layout".into(), Meta::Str("images".into())));
    let e = super::family::parse("volume", &images)
        .err()
        .expect("refused");
    assert!(
        matches!(&e, Error::Value(m) if m.contains(r#"volume has no option "target_maps""#)),
        "{e:?}"
    );
    let mut bare = kind_opts("physical");
    bare.retain(|(k, _)| k != "units");
    let e = super::family::parse("volume", &bare)
        .err()
        .expect("refused");
    assert!(
        matches!(&e, Error::Value(m) if m.contains("volume option units is required")),
        "{e:?}"
    );
}

#[test]
fn a_nifti_is_read_as_universal_nifti_reads_it_and_a_5d_one_is_refused() {
    let d = scratch("q_ranks");
    let four = nifti(&d.join("four.nii"), &[4, 3, 2, 2], &val);
    let maps = [("t1", four.clone()), ("pd", four.clone())];
    let q = index(
        "quantitative",
        opts("physical", "single"),
        vec![entry(std::slice::from_ref(&four), &maps)],
    );
    let it = item(&q, 0, &no_scope()).unwrap();
    let u = index(
        "universal_nifti",
        options(&[]),
        vec![Entry::new(four, None)],
    );
    let want = item(&u, 0, &no_scope()).unwrap();
    let got = it.subject.image("input").unwrap();
    assert_eq!(got.data().shape(), [2, 4, 3, 2]);
    assert_eq!(
        got.data().bytes(),
        want.subject.image("image").unwrap().data().bytes()
    );
    let five = nifti(&d.join("five.nii"), &[2, 2, 2, 2, 2], &val);
    let maps = [("t1", five.clone()), ("pd", five.clone())];
    let q = index(
        "quantitative",
        opts("physical", "single"),
        vec![entry(&[five], &maps)],
    );
    let e = first_err(&q);
    assert!(matches!(e, Error::Unsupported(_)), "{e:?}");
}

#[test]
fn bad_files_shapes_and_options_raise() {
    let base = || corpus("q_bad", DType::F32);
    let mut odd = base();
    odd[0].path = odd[0].path.replace("c0.nii", "c0.mha");
    let e = first_err(&index("quantitative", opts("physical", "single"), odd));
    assert!(matches!(e, Error::Value(m) if m.contains("Unsupported quantitative volume format")));
    let mut gone = base();
    gone[0].path.push_str(".absent.nii");
    assert!(
        item(
            &index("quantitative", opts("physical", "single"), gone),
            0,
            &no_scope()
        )
        .is_err()
    );
    let d = scratch("q_bad_shape");
    let other = nifti(&d.join("other.nii"), &[4, 3, 5], &val);
    let mut clash = base();
    clash[0].links[0].1 = other;
    let e = first_err(&index("quantitative", opts("physical", "single"), clash));
    assert!(matches!(e, Error::Runtime(m) if m.contains("Sizes of tensors must match")));
    let corrupt = base();
    std::fs::write(&corrupt[0].path, b"not a nifti").unwrap();
    assert!(
        item(
            &index("quantitative", opts("physical", "single"), corrupt),
            0,
            &no_scope()
        )
        .is_err()
    );
    let e = first_err(&index("quantitative", opts("percent", "single"), base()));
    assert!(matches!(e, Error::Value(m) if m.contains("units")));
    let mut none = opts("physical", "single");
    none[2].1 = Meta::List(Vec::new());
    assert!(matches!(
        first_err(&index("quantitative", none, base())),
        Error::Value(_)
    ));
    let mut extra = opts("physical", "single");
    extra.push(("grid".into(), Meta::Int(1)));
    assert!(item(&index("quantitative", extra, base()), 0, &no_scope()).is_err());
}

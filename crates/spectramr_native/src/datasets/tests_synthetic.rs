//! `synthetic`: every key from its draws by the owner's arithmetic (scalar reference), the
//! moments of the served values, one item per (root, draw) on every pass and a different one per
//! draw, the owner's dtypes, the option contract, and the refusal of a draw outside a draw scope.

use super::super::core::dtype::DType;
use super::super::core::error::Result;
use super::super::sample::Meta;
use super::super::transforms::stage::StageCtx;
use super::family::{DrawKey, Family, Key, Missing};
use super::index::Entry;
use super::item::Item;
use super::options::Options;
use super::synthetic::{OP, Synthetic};

fn options(patch: &[i64], mode: &str) -> Vec<(String, Meta)> {
    vec![
        (
            "patch".into(),
            Meta::List(patch.iter().map(|&n| Meta::Int(n)).collect()),
        ),
        ("precision".into(), Meta::Str(mode.into())),
        ("compute".into(), Meta::None),
    ]
}

fn synthetic(o: &[(String, Meta)]) -> Result<Synthetic> {
    let opts = Options::new(super::family::spec("synthetic")?, o)?;
    let s = Synthetic::parse(&opts)?;
    opts.finish()?;
    Ok(s)
}

fn key(root: &str, pass: i64) -> Key {
    Ok(DrawKey {
        root: root.into(),
        pass,
        sample: "ignored".into(),
    })
}

fn entry(j: i64) -> Entry {
    let mut e = Entry::new(String::new(), Some(j));
    e.meta = vec![("file_id".into(), Meta::Str(format!("synthetic_{j:04}")))];
    e
}

fn f32s(item: &Item, key: &str) -> Vec<f32> {
    item.subject
        .image(key)
        .unwrap()
        .data()
        .view::<f32>()
        .unwrap()
        .to_vec()
}

fn physics(item: &Item) -> Vec<f32> {
    item.subject
        .array("physics")
        .unwrap()
        .0
        .view::<f32>()
        .unwrap()
        .to_vec()
}

#[test]
fn every_key_is_the_owners_arithmetic_on_its_draws() {
    let s = synthetic(&options(&[4, 3, 2], "single")).unwrap();
    let item = s.item(0, &entry(5), &key("17", 0)).unwrap();
    assert_eq!(item.order, ["input", "target", "mri", "physics", "file_id"]);
    assert_eq!(
        item.subject.image("input").unwrap().data().shape(),
        [1, 4, 3, 2]
    );
    let stream = StageCtx::new(key("17", 0), 0, 1)
        .run_stream(OP, "5")
        .unwrap();
    let mut z = vec![0.0f32; 48];
    stream.fill_normal_f32(0, &mut z).unwrap();
    let input: Vec<f32> = z[..24].iter().map(|&v| v * 0.5 + 0.5).collect();
    let target: Vec<f32> = input
        .iter()
        .zip(&z[24..])
        .map(|(&x, &v)| x + v * 0.1)
        .collect();
    assert_eq!(f32s(&item, "input"), input);
    assert_eq!(f32s(&item, "target"), target);
    let mut u = vec![0.0f32; 4];
    stream.fill_uniform_f32(0, &mut u).unwrap();
    assert_eq!(physics(&item), u);
    assert!(
        matches!(item.subject.get("file_id"), Some(super::super::sample::Entry::Meta(Meta::Str(f))) if f == "synthetic_0005")
    );
}

#[test]
fn the_served_values_have_the_owners_moments() {
    let s = synthetic(&options(&[128, 128, 2], "double")).unwrap();
    let item = s.item(0, &entry(0), &key("3", 0)).unwrap();
    let data = |k: &str| {
        item.subject
            .image(k)
            .unwrap()
            .data()
            .view::<f64>()
            .unwrap()
            .to_vec()
    };
    let (x, y) = (data("input"), data("target"));
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    let d: Vec<f64> = x.iter().zip(&y).map(|(a, b)| b - a).collect();
    let dvar = d.iter().map(|v| v * v).sum::<f64>() / n;
    // Five standard errors of each moment over 32768 draws.
    assert!((mean - 0.5).abs() < 5.0 * 0.5 / n.sqrt(), "mean {mean}");
    assert!(
        (var - 0.25).abs() < 5.0 * 0.25 * (2.0 / n).sqrt(),
        "var {var}"
    );
    assert!(
        (dvar - 0.01).abs() < 5.0 * 0.01 * (2.0 / n).sqrt(),
        "noise var {dvar}"
    );
    let mut many = Vec::new();
    for j in 0..2000 {
        many.extend(physics(&s.item(0, &entry(j), &key("3", 0)).unwrap()));
    }
    assert!(many.iter().all(|&u| (0.0..1.0).contains(&u)));
    let m = many.iter().map(|&u| f64::from(u)).sum::<f64>() / many.len() as f64;
    assert!((m - 0.5).abs() < 5.0 * (1.0 / 12.0f64).sqrt() / (many.len() as f64).sqrt());
}

#[test]
fn an_item_is_fixed_per_root_and_draw_and_differs_between_draws() {
    let s = synthetic(&options(&[8, 8, 1], "single")).unwrap();
    let get = |j, k: Key| f32s(&s.item(0, &entry(j), &k).unwrap(), "input");
    let a = get(2, key("9", 0));
    assert_eq!(a, get(2, key("9", 0)));
    assert_eq!(a, get(2, key("9", 7)));
    assert_ne!(a, get(3, key("9", 0)));
    assert_ne!(a, get(2, key("10", 0)));
}

#[test]
fn each_precision_mode_holds_the_owners_dtype() {
    for (mode, want) in [
        ("single", DType::F32),
        ("double", DType::F64),
        ("half", DType::F16),
        ("header", DType::F32),
    ] {
        let s = synthetic(&options(&[4, 4, 1], mode)).unwrap();
        let item = s.item(0, &entry(1), &key("1", 0)).unwrap();
        for k in ["input", "target"] {
            assert_eq!(
                item.subject.image(k).unwrap().data().dtype(),
                want,
                "{mode}"
            );
        }
        assert_eq!(item.subject.array("physics").unwrap().0.dtype(), DType::F32);
    }
}

#[test]
fn a_draw_outside_a_draw_scope_raises() {
    let s = synthetic(&options(&[4, 4, 1], "single")).unwrap();
    assert!(s.draws());
    let e = s
        .item(0, &entry(0), &Err(Missing::Scope))
        .err()
        .unwrap()
        .to_string();
    assert!(
        e.contains("no spectramr.data.plane.draw_scope is active"),
        "{e}"
    );
    let e = s
        .item(0, &entry(0), &Err(Missing::Root))
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("no SeedPlan is installed"), "{e}");
}

#[test]
fn bad_options_and_entries_are_refused() {
    assert!(synthetic(&options(&[4, 4], "single")).is_err());
    assert!(synthetic(&options(&[4, 0, 1], "single")).is_err());
    let mut o = options(&[4, 4, 1], "single");
    o.push(("num_samples".into(), Meta::Int(3)));
    assert!(
        synthetic(&o)
            .err()
            .unwrap()
            .to_string()
            .contains("num_samples")
    );
    let s = synthetic(&options(&[4, 4, 1], "single")).unwrap();
    let e = s
        .item(0, &Entry::new(String::new(), None), &key("1", 0))
        .err()
        .unwrap();
    assert!(e.to_string().contains("draw index"));
}

/// Served on the calling thread (kernels at the process thread count) and on three loader workers
/// (kernels inline, one thread each): the same bytes. The count is fixed once per process, so the
/// loader workers are the in-process way to change it.
#[test]
fn the_bytes_do_not_depend_on_the_thread_count() {
    use super::super::core::scoped_par::{Ordered, Panicked};
    let bits = |j: usize| -> Vec<u32> {
        let s = synthetic(&options(&[64, 64, 2], "single")).unwrap();
        let item = s.item(0, &entry(j as i64), &key("7", 0)).unwrap();
        let (i, t, p) = (f32s(&item, "input"), f32s(&item, "target"), physics(&item));
        i.iter().chain(&t).chain(&p).map(|v| v.to_bits()).collect()
    };
    let here: Vec<_> = (0..4).map(bits).collect();
    let mut pool = Ordered::new(4, 3, 4, move |j| Ok::<_, Panicked>(bits(j))).unwrap();
    let pooled: Vec<_> = std::iter::from_fn(|| pool.recv())
        .map(|r| r.unwrap())
        .collect();
    assert_eq!(here, pooled);
}

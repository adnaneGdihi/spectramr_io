//! Burgers and Darcy against the owner's frozen output (`tests/goldens/pde_golden.npz`, written by
//! `gen_pde_golden.py`): each stage from the owner's own input (injected draws), within the owner's
//! sensitivity to a one-ulp change of that input; the Rust draws by a two-sample KS test of one
//! statistic per item; and the option contract.

use super::super::core::npy::Npy;
use super::super::core::reader::Reader;
use super::super::kernels::synth::{burgers, darcy, grf};
use super::super::sample::{Array, Meta};
use super::family::{self, Missing};
use super::index::Entry;
use super::steps::selector;
use std::path::Path;

const GOLDEN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/goldens/pde_golden.npz"
);

fn golden(key: &str) -> Array<'static> {
    let src = Npy::open(Path::new(GOLDEN), &selector(None, key)).expect(key);
    let lay = src.layout();
    let mut a = Array::zeros_of(lay.dtype, &lay.shape).unwrap();
    src.read_into(a.bytes_mut().unwrap()).unwrap();
    a
}

fn f32s(key: &str) -> Vec<f32> {
    golden(key).view::<f32>().unwrap().to_vec()
}

fn f64s(key: &str) -> Vec<f64> {
    golden(key).view::<f64>().unwrap().to_vec()
}

fn max_err(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs())
        .fold(0.0, f64::max)
}

/// Two-sample Kolmogorov-Smirnov statistic.
pub(super) fn ks2(mut a: Vec<f64>, mut b: Vec<f64>) -> f64 {
    a.sort_by(f64::total_cmp);
    b.sort_by(f64::total_cmp);
    let (mut i, mut j, mut d) = (0, 0, 0.0f64);
    while i < a.len() && j < b.len() {
        let v = a[i].min(b[j]);
        while i < a.len() && a[i] <= v {
            i += 1;
        }
        while j < b.len() && b[j] <= v {
            j += 1;
        }
        d = d.max((i as f64 / a.len() as f64 - j as f64 / b.len() as f64).abs());
    }
    d
}

/// The KS critical value at alpha = 0.001 for samples of `n` and `m`.
pub(super) fn ks2_bound(n: usize, m: usize) -> f64 {
    1.95 * ((n + m) as f64 / (n * m) as f64).sqrt()
}

fn options(kind: &str, n: i64) -> Vec<(String, Meta)> {
    options_of(kind, n, 0, "train")
}

fn options_of(kind: &str, n: i64, run_seed: i64, split: &str) -> Vec<(String, Meta)> {
    let mut o = vec![
        ("resolution".to_owned(), Meta::Int(n)),
        ("smoothness".to_owned(), Meta::Float(4.0)),
        ("run_seed".to_owned(), Meta::Int(run_seed)),
        ("split".to_owned(), Meta::Str(split.into())),
        ("precision".to_owned(), Meta::Str("single".into())),
        ("compute".to_owned(), Meta::None),
    ];
    let extra: &[(&str, Meta)] = if kind == "pde_burgers" {
        &[
            ("length_scale", Meta::Float(0.05)),
            ("nu", Meta::Float(1e-3)),
            ("final_time", Meta::Float(1.0)),
            ("n_steps", Meta::Int(500)),
        ]
    } else {
        &[
            ("length_scale", Meta::Float(0.2)),
            ("f_const", Meta::Float(1.0)),
        ]
    };
    o.extend(extra.iter().map(|(k, v)| ((*k).to_owned(), v.clone())));
    o
}

/// The `(a, b)` of item `seed` of a family built from `options`.
fn served(kind: &str, n: i64, seed: usize) -> (Vec<f32>, Vec<f32>) {
    served_of(&options(kind, n), kind, seed)
}

fn served_of(o: &[(String, Meta)], kind: &str, seed: usize) -> (Vec<f32>, Vec<f32>) {
    let f = family::parse(kind, o).unwrap();
    let mut e = Entry::new(String::new(), None);
    e.meta = vec![("file_id".into(), Meta::Str(format!("x_{seed}")))];
    let item = f.item(seed, &e, &Err(Missing::Scope)).unwrap();
    let get = |k: &str| {
        item.subject
            .image(k)
            .unwrap()
            .data()
            .view::<f32>()
            .unwrap()
            .to_vec()
    };
    assert_eq!(item.order, ["input", "target", "mri", "file_id"]);
    (get("input"), get("target"))
}

#[test]
fn burgers_matches_the_owner_from_its_own_draws() {
    for n in [32, 64, 128] {
        let noise = f32s(&format!("burgers__{n}__noise"));
        let u0 = f32s(&format!("burgers__{n}__u0"));
        let field = grf::grf_1d(&noise, 0.05, 4.0).unwrap();
        let e_grf = max_err(&field, &u0);
        let ut = burgers::solve(&u0, 1e-3, 1.0, 500);
        let e_ut = max_err(&ut, &f32s(&format!("burgers__{n}__ut")));
        let floor = f64s(&format!("burgers__{n}__floor"))[0];
        eprintln!("burgers n={n}: grf {e_grf:.3e}, solve {e_ut:.3e}, owner floor {floor:.3e}");
        assert!(e_grf <= 2e-6, "grf {e_grf}");
        assert!(e_ut <= 2.0 * floor, "solve {e_ut} floor {floor}");
    }
}

#[test]
fn darcy_matches_the_owner_from_its_own_draws() {
    for n in [16usize, 32, 24] {
        let noise = f32s(&format!("darcy__{n}__noise"));
        let a = f32s(&format!("darcy__{n}__a"));
        let scale = f64s(&format!("darcy__{n}__scale"))[0];
        let e_grf = max_err(&grf::grf_2d(&noise, n, scale, 4.0).unwrap(), &a);
        let u = darcy::solve(&a, n, 1.0).unwrap();
        let e_u = max_err(&u, &f32s(&format!("darcy__{n}__u")));
        let floor = f64s(&format!("darcy__{n}__floor"))[0];
        eprintln!("darcy n={n}: grf {e_grf:.3e}, solve {e_u:.3e}, owner floor {floor:.3e}");
        assert!(e_grf <= 2e-6, "grf {e_grf}");
        assert!(e_u <= 2.0 * floor, "solve {e_u} floor {floor}");
    }
}

#[test]
fn served_draws_match_the_owner_in_distribution() {
    let stat = |kind: &str, n: i64, pick: fn(&[f32]) -> f64| -> Vec<f64> {
        (0..64).map(|s| pick(&served(kind, n, s).1)).collect()
    };
    let amax = |x: &[f32]| x.iter().map(|v| f64::from(v.abs())).fold(0.0, f64::max);
    let max = |x: &[f32]| x.iter().map(|&v| f64::from(v)).fold(f64::MIN, f64::max);
    for (key, kind, n, pick) in [
        (
            "dist__burgers64_max",
            "pde_burgers",
            64,
            amax as fn(&[f32]) -> f64,
        ),
        ("dist__darcy16_max", "pde_darcy", 16, max),
    ] {
        let owner = f64s(key);
        let d = ks2(stat(kind, n, pick), owner.clone());
        eprintln!(
            "{key}: KS D = {d:.3} (bound {:.3})",
            ks2_bound(64, owner.len())
        );
        assert!(d <= ks2_bound(64, owner.len()), "{key}: D = {d}");
    }
}

#[test]
fn items_are_fixed_per_seed_and_options_are_checked() {
    assert_eq!(served("pde_darcy", 8, 3), served("pde_darcy", 8, 3));
    assert_ne!(served("pde_darcy", 8, 3).0, served("pde_darcy", 8, 4).0);
    let mut o = options("pde_burgers", 16);
    o.push(("viscosity".into(), Meta::Float(1.0)));
    let err = family::parse("pde_burgers", &o).err().unwrap().to_string();
    assert!(err.contains("viscosity"), "{err}");
    let mut o = options("pde_burgers", 16);
    o[1].1 = Meta::Int(4);
    assert!(family::parse("pde_burgers", &o).is_ok());
    o[1].1 = Meta::Bool(true);
    assert!(family::parse("pde_burgers", &o).is_err());
    let o = options("pde_darcy", 2);
    assert!(family::parse("pde_darcy", &o).is_err());
}

#[test]
fn a_negative_run_seed_is_a_seed_like_any_other() {
    let neg = options_of("pde_darcy", 8, -5, "train");
    assert_ne!(
        served_of(&neg, "pde_darcy", 1),
        served("pde_darcy", 8, 1),
        "run seed -5 draws as run seed 0 does"
    );
}

/// Under `seed_offset + i` train item 1_000_000 and val item 0 (offset 1_000_000) were the same
/// seed, and the run seed was ignored. Now the seed is `derive_seed(run_seed, "data_sample",
/// ["pde_synthetic|<problem>|<split>|<i>"])`.
#[test]
fn item_seeds_follow_run_seed_split_problem_and_index() {
    use super::super::rng::{Item, derive_seed};
    use super::pde_item::Grf;
    let grf = |run_seed: i64, split: &str| Grf {
        n: 8,
        length_scale: 0.2,
        smoothness: 4.0,
        run_seed,
        split: split.into(),
    };
    let want = |root: i64, token: &str| {
        derive_seed(Item::Int(root.into()), "data_sample", &[Item::Str(token)]).unwrap() as i64
    };
    assert_eq!(
        grf(7, "val").seed("burgers_1d", 3).unwrap(),
        want(7, "pde_synthetic|burgers_1d|val|3")
    );
    let old = |offset: i64, i: i64| offset + i;
    assert_eq!(old(0, 1_000_000), old(1_000_000, 0));
    let (train, val) = (grf(0, "train"), grf(0, "val"));
    assert_ne!(
        train.seed("burgers_1d", 1_000_000).unwrap(),
        val.seed("burgers_1d", 0).unwrap()
    );
    assert_ne!(
        train.seed("burgers_1d", 0).unwrap(),
        val.seed("burgers_1d", 0).unwrap()
    );
    assert_ne!(
        train.seed("burgers_1d", 0).unwrap(),
        train.seed("darcy_2d", 0).unwrap()
    );
    assert_ne!(
        grf(0, "train").seed("darcy_2d", 5).unwrap(),
        grf(1, "train").seed("darcy_2d", 5).unwrap()
    );
}

#[test]
fn the_served_items_follow_the_run_seed_and_the_split() {
    for kind in ["pde_burgers", "pde_darcy"] {
        let (train0, train1) = (
            options_of(kind, 8, 0, "train"),
            options_of(kind, 8, 1, "train"),
        );
        let val0 = options_of(kind, 8, 0, "val");
        let base = served_of(&train0, kind, 0);
        assert_eq!(base, served_of(&train0, kind, 0), "{kind}: not repeatable");
        assert_ne!(
            base.0,
            served_of(&train1, kind, 0).0,
            "{kind}: run seed ignored"
        );
        assert_ne!(
            base.0,
            served_of(&val0, kind, 0).0,
            "{kind}: splits share an item"
        );
    }
}

#[test]
fn burgers_past_the_stability_limit_is_refused_at_construction() {
    // dt nu (pi N)^2 = 0.002 * 1e-3 * (pi 512)^2 = 5.2 > 2; N = 256 gives 1.3 and is accepted.
    let err = family::parse("pde_burgers", &options("pde_burgers", 512))
        .err()
        .unwrap()
        .to_string();
    assert!(
        err.contains("stability limit") && err.contains("512"),
        "{err}"
    );
    assert!(family::parse("pde_burgers", &options("pde_burgers", 1024)).is_err());
    assert!(family::parse("pde_burgers", &options("pde_burgers", 256)).is_ok());
    assert!(family::parse("pde_burgers", &options("pde_burgers", 128)).is_ok());
}

/// At N = 256 the explicit scheme returned NaN for 12 of 20 initial conditions and the plane
/// served it; now each such item raises and every other one is finite.
#[test]
fn a_non_finite_burgers_item_raises_instead_of_being_served() {
    let f = family::parse("pde_burgers", &options("pde_burgers", 256)).unwrap();
    let e = Entry::new(String::new(), None);
    let (mut raised, mut served) = (0, 0);
    for i in 0..20 {
        match f.item(i, &e, &Err(Missing::Scope)) {
            Err(err) => {
                let m = err.to_string();
                assert!(
                    m.contains("non-finite") && m.contains("resolution 256"),
                    "{m}"
                );
                raised += 1;
            }
            Ok(item) => {
                let t = item
                    .subject
                    .image("target")
                    .unwrap()
                    .data()
                    .view::<f32>()
                    .unwrap()
                    .to_vec();
                assert!(t.iter().all(|v| v.is_finite()));
                served += 1;
            }
        }
    }
    assert!(raised > 0, "no item diverged at N = 256 ({served} served)");
}

/// Served on the calling thread (kernels at the process thread count) and on three loader workers
/// (kernels inline, one thread each): the same bytes. The count is fixed once per process, so the
/// loader workers are the in-process way to change it.
#[test]
fn the_bytes_do_not_depend_on_the_thread_count() {
    use super::super::core::scoped_par::{Ordered, Panicked};
    let bits = |(a, b): (Vec<f32>, Vec<f32>)| -> Vec<u32> {
        a.iter().chain(&b).map(|v| v.to_bits()).collect()
    };
    let here: Vec<_> = (0..4).map(|s| bits(served("pde_burgers", 64, s))).collect();
    let mut pool = Ordered::new(4, 3, 4, move |s| {
        Ok::<_, Panicked>(bits(served("pde_burgers", 64, s)))
    })
    .unwrap();
    let pooled: Vec<_> = std::iter::from_fn(|| pool.recv())
        .map(Result::unwrap)
        .collect();
    assert_eq!(here, pooled);
}

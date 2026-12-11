//! The head's `divisors`: bitwise the triplet families' noise-unit RSS before M8e-3 under every
//! precision, the division before the cast (a swap moves the half-precision value), the stamps
//! removed, and each refusal planted.

use super::super::super::super::coils::kspace::image_rss;
use super::super::super::super::core::dtype::DType;
use super::super::super::super::sample::args::Args;
use super::super::super::super::sample::cast_held::as_float;
use super::super::super::super::sample::precision::PrecisionPlan;
use super::super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::super::sample::{Array, Domain, Image, Kind};
use super::super::super::stage::{Missing, Stage, StageCtx, StageSpec};
use super::super::combine_spec::CoilStage;
use num_complex::Complex;

const KEYS: [&str; 3] = ["_contrast_0", "_contrast_1", "_contrast_2"];
const COILS: [usize; 3] = [2, 3, 4];
const SIGMA: [f64; 3] = [0.37, 1.9, 7.3];
const NEX: [f64; 3] = [std::f64::consts::SQRT_2, 1.7320508075688772, 1.0];

fn texts(v: &[&str]) -> Meta {
    Meta::List(v.iter().map(|t| Meta::Str((*t).into())).collect())
}

fn options(method: &str, precision: &str, divisors: &[&str]) -> Vec<(String, Meta)> {
    let s = |v: &str| Meta::Str(v.into());
    let mut o = vec![
        ("method", s(method)),
        ("keys", texts(&KEYS)),
        ("real_input", s("odd_channels_are_magnitudes")),
        ("pairing", s("slice_interleave")),
        ("mount", s("head")),
        ("precision", s("plan")),
        ("served", s("kspace")),
        ("precision_mode", s(precision)),
        ("compute", Meta::None),
    ];
    if !divisors.is_empty() {
        o.push(("divisors", texts(divisors)));
    }
    o.into_iter().map(|(k, v)| (k.to_owned(), v)).collect()
}

fn stage(o: &[(String, Meta)]) -> Result<CoilStage, String> {
    let a = Args::new(&CoilStage::SPEC, o).map_err(|e| e.to_string())?;
    let s = CoilStage::build(&a).map_err(|e| e.to_string())?;
    a.finish().map_err(|e| e.to_string())?;
    Ok(s)
}

fn noise(n: usize, seed: u64) -> Vec<f64> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 900.0
        })
        .collect()
}

/// Key `j`'s k-space `(C_j, H, W, 1)` held as `T`.
fn kspace<T: Copy>(j: usize, f: fn(f64) -> T) -> Vec<Complex<T>> {
    let v = noise(2 * COILS[j] * 4 * 6, 11 + j as u64);
    v.chunks(2)
        .map(|p| Complex::new(f(p[0]), f(p[1])))
        .collect()
}

fn subject(held: DType) -> Subject<'static> {
    let mut e: Vec<(String, Entry<'static>)> = Vec::new();
    for (j, k) in KEYS.iter().enumerate() {
        let shape = [COILS[j], 4, 6, 1];
        let a = match held {
            DType::C64 => Array::owned(&shape, kspace(j, |x| x as f32)),
            _ => Array::owned(&shape, kspace(j, |x| x)),
        };
        let image = Image::new(a.unwrap(), None, Kind::Scalar, Domain::KSpace).unwrap();
        e.push(((*k).into(), Entry::Image(image)));
    }
    for (name, v) in [("_sigma_root", SIGMA), ("_nex_root", NEX)] {
        let m = Meta::Floats {
            shape: vec![3],
            values: v.to_vec(),
            f32: false,
        };
        e.push((name.into(), Entry::Meta(m)));
    }
    Subject::new(e).unwrap()
}

/// The pre-M8e-3 `m4raw_triplet::series` of key `j`, then the family's cast.
fn before(j: usize, held: DType, plan: &PrecisionPlan, swap: bool) -> Array<'static> {
    macro_rules! go {
        ($T:ty, $f:expr) => {{
            let k = kspace::<$T>(j, $f);
            let rss = image_rss(&k, [COILS[j], 4, 6, 1], 1, 1).unwrap();
            let (s, n) = (SIGMA[j] as $T, NEX[j] as $T);
            if swap {
                let a = as_float(Array::owned(&[1, 4, 6, 1], rss).unwrap(), plan).unwrap();
                return divided_after_cast(a, SIGMA[j], NEX[j]);
            }
            let v: Vec<$T> = rss.into_iter().map(|v| v / s / n).collect();
            as_float(Array::owned(&[1, 4, 6, 1], v).unwrap(), plan).unwrap()
        }};
    }
    match held {
        DType::C64 => go!(f32, |x| x as f32),
        _ => go!(f64, |x| x),
    }
}

/// torch's float16 division after the cast: each step in float32, rounded to float16.
fn divided_after_cast(a: Array<'static>, s: f64, n: f64) -> Array<'static> {
    use super::super::super::super::core::half::F16;
    let h = |x: f32| F16::from_f32(x).to_f32();
    let (s, n) = (h(s as f32), h(n as f32));
    let out: Vec<F16> = a
        .view::<F16>()
        .unwrap()
        .iter()
        .map(|x| F16::from_f32(h(x.to_f32() / s) / n))
        .collect();
    Array::owned(a.shape(), out).unwrap()
}

fn run(s: &CoilStage, subj: &mut Subject<'static>) {
    s.apply(subj, &mut StageCtx::new(Err(Missing::Scope), 0, 1))
        .unwrap();
}

#[test]
fn the_scaled_rss_is_bitwise_the_families_under_every_precision() {
    let cases = [
        ("single", DType::C64),
        ("double", DType::C128),
        ("half", DType::C64),
        ("header", DType::C64),
        ("header", DType::C128),
    ];
    for (precision, held) in cases {
        let plan = PrecisionPlan::named(precision, None).unwrap();
        let st = stage(&options(
            "rss_image",
            precision,
            &["_sigma_root", "_nex_root"],
        ))
        .unwrap();
        let mut subj = subject(held);
        run(&st, &mut subj);
        for (j, k) in KEYS.iter().enumerate() {
            let got = subj.image(k).unwrap();
            let want = before(j, held, &plan, false);
            assert_eq!(got.data().dtype(), want.dtype(), "{precision} {k}");
            assert_eq!(got.data().shape(), &[1, 4, 6, 1], "{precision} {k}");
            assert_eq!(got.data().bytes(), want.bytes(), "{precision} {k}");
            assert_eq!(got.domain, Domain::Image);
        }
        assert!(!subj.contains("_sigma_root") && !subj.contains("_nex_root"));
    }
}

#[test]
fn dividing_after_the_cast_is_a_different_value_under_half() {
    let plan = PrecisionPlan::named("half", None).unwrap();
    let st = stage(&options("rss_image", "half", &["_sigma_root", "_nex_root"])).unwrap();
    let mut subj = subject(DType::C64);
    run(&st, &mut subj);
    let moved = (0..3).any(|j| {
        let swapped = before(j, DType::C64, &plan, true);
        subj.image(KEYS[j]).unwrap().data().bytes() != swapped.bytes()
    });
    assert!(
        moved,
        "the swap must move a value, or the test pins nothing"
    );
}

#[test]
fn each_misdeclared_divisor_is_refused() {
    let refused = |o: Vec<(String, Meta)>, want: &str| {
        let text = stage(&o).err().expect("must be refused");
        assert!(text.contains(want), "{text:?} lacks {want:?}");
    };
    refused(
        options("rss", "single", &["_sigma_root"]),
        "read by method 'rss_image' only",
    );
    refused(
        options("magnitude", "single", &["_sigma_root"]),
        "read by method 'rss_image' only",
    );
    refused(
        options("rss_image", "single", &["sigma_root"]),
        "must be a private stamp",
    );
    let mut grouped = options("rss_image", "single", &["_sigma_root"]);
    grouped.push(("layout_key".into(), Meta::Str("bart_layout".into())));
    refused(grouped, "takes layout_key or divisors, not both");
    let st = stage(&options("rss_image", "single", &["_sigma_root"])).unwrap();
    let mut short = subject(DType::C64);
    let m = Meta::Floats {
        shape: vec![2],
        values: vec![1.0, 2.0],
        f32: false,
    };
    short.insert("_sigma_root".into(), Entry::Meta(m));
    let err = st
        .apply(&mut short, &mut StageCtx::new(Err(Missing::Scope), 0, 1))
        .expect_err("a stamp of the wrong length must raise");
    assert!(err.to_string().contains("must be 3 floats"), "{err}");
    let mut real = subject(DType::C64);
    let r = Array::owned(&[2, 4, 6, 1], vec![0.0f32; 48]).unwrap();
    real.image_mut(KEYS[0]).unwrap().replace_data(r).unwrap();
    let err = st
        .apply(&mut real, &mut StageCtx::new(Err(Missing::Scope), 0, 1))
        .expect_err("a real key must raise");
    assert!(
        err.to_string().contains("scale a complex key's RSS"),
        "{err}"
    );
}

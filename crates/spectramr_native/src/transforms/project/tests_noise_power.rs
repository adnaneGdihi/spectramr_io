//! `AcquiredNoisePower`: bitwise the family's value before M8d-2 in both held precisions, served as
//! a float32 stamp, the keys left as they were, and each refusal planted.

use super::super::super::super::core::dtype::DType;
use super::super::super::super::kernels::math::Real;
use super::super::super::super::sample::args::Args;
use super::super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::super::sample::{Array, Domain, Image, Kind};
use super::super::super::stage::{Missing, Stage, StageCtx, StageSpec};
use super::AcquiredNoisePower;
use num_complex::Complex;

fn texts(v: &[&str]) -> Meta {
    Meta::List(v.iter().map(|t| Meta::Str((*t).into())).collect())
}

fn built(keys: &[&str], into: &str) -> Result<AcquiredNoisePower, String> {
    let given = vec![
        ("keys".to_owned(), texts(keys)),
        ("into".to_owned(), Meta::Str(into.into())),
    ];
    let a = Args::new(&AcquiredNoisePower::SPEC, &given).map_err(|e| e.to_string())?;
    let s = AcquiredNoisePower::build(&a).map_err(|e| e.to_string())?;
    a.finish().map_err(|e| e.to_string())?;
    Ok(s)
}

/// `n` coils `(n, 4, 6)` with every column `w % gap == 0` unacquired on all of them.
fn values(n: usize, gap: usize) -> Vec<Complex<f64>> {
    (0..n * 4 * 6)
        .map(|i| {
            if i % 6 % gap == 0 {
                return Complex::new(0.0, 0.0);
            }
            let t = (i * 3 + n) as f64;
            Complex::new((t * 0.41).sin() * 7.0, (t * 0.23).cos() * 3.0)
        })
        .collect()
}

fn kspace(held: DType, n: usize, gap: usize) -> Array<'static> {
    let v = values(n, gap);
    match held {
        DType::C64 => {
            let v: Vec<Complex<f32>> = v
                .iter()
                .map(|z| Complex::new(z.re as f32, z.im as f32))
                .collect();
            Array::owned(&[n, 4, 6, 1], v)
        }
        _ => Array::owned(&[n, 4, 6, 1], v),
    }
    .unwrap()
}

fn subject(held: DType) -> Subject<'static> {
    let e: Vec<(String, Entry<'static>)> = [("_a", 2, 3), ("_b", 3, 2)]
        .into_iter()
        .map(|(k, n, gap)| {
            let im = Image::new(kspace(held, n, gap), None, Kind::Scalar, Domain::KSpace).unwrap();
            (k.to_owned(), Entry::Image(im))
        })
        .collect();
    Subject::new(e).unwrap()
}

fn run(st: &AcquiredNoisePower, s: &mut Subject<'static>) -> Result<(), String> {
    st.apply(s, &mut StageCtx::new(Err(Missing::Scope), 0, 1))
        .map_err(|e| e.to_string())
}

/// The family's loop before M8d-2: pixel-major, coils in order.
fn before<T: Real>(z: &[Complex<T>], c: usize) -> f64 {
    let hw = 24;
    let mut hit = 0usize;
    for p in 0..hw {
        let mut sum = T::ZERO;
        for coil in 0..c {
            let v = z[coil * hw + p];
            sum = sum + <T as Real>::hypot(v.re, v.im);
        }
        hit += usize::from(sum > T::ZERO);
    }
    f64::from((f64::from(hit as f32 / hw as f32) * c as f64) as f32)
}

#[test]
fn the_power_is_bitwise_the_familys_and_the_keys_are_untouched() {
    for held in [DType::C64, DType::C128] {
        let st = built(&["_a", "_b"], "noise_power").unwrap();
        let mut s = subject(held);
        run(&st, &mut s).unwrap();
        let want: Vec<f64> = [("_a", 2, 3), ("_b", 3, 2)]
            .into_iter()
            .map(|(_, n, gap)| {
                let a = kspace(held, n, gap);
                match held {
                    DType::C64 => before(a.view::<Complex<f32>>().unwrap(), n),
                    _ => before(a.view::<Complex<f64>>().unwrap(), n),
                }
            })
            .collect();
        assert_eq!(want, [2.0 * (16.0 / 24.0) as f32 as f64, 1.5]);
        match s.get("noise_power") {
            Some(Entry::Meta(Meta::Floats { shape, values, f32 })) => {
                assert!(*f32 && shape == &[2]);
                let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(values), bits(&want), "{}", held.name());
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(
            s.image("_a").unwrap().data().bytes(),
            kspace(held, 2, 3).bytes()
        );
    }
}

#[test]
fn each_misdeclared_option_is_refused_at_build() {
    let refused = |keys: &[&str], into: &str, want: &str| {
        let text = built(keys, into).err().expect("must be refused");
        assert!(text.contains(want), "{text:?} lacks {want:?}");
    };
    refused(&[], "noise_power", "needs at least one key");
    refused(&["_a", "_a"], "noise_power", "names key \"_a\" twice");
    let public = "must be a public name that is not one of its keys";
    refused(&["_a"], "_noise_power", public);
    refused(&["_a", "x"], "x", public);
}

#[test]
fn each_malformed_item_raises() {
    let st = built(&["_a", "_b"], "noise_power").unwrap();
    let raises = |mut s: Subject<'static>, want: &str| {
        let err = run(&st, &mut s).expect_err("must raise");
        assert!(err.contains(want), "{err:?} lacks {want:?}");
    };
    let mut held = subject(DType::C64);
    held.insert("noise_power".into(), Entry::Meta(Meta::Int(1)));
    raises(held, "already holds \"noise_power\"");
    let mut gone = subject(DType::C64);
    gone.remove("_b").unwrap();
    raises(gone, "_b");
    let kind = "must be complex k-space (C, H, W, 1)";
    let mut real = subject(DType::C64);
    let r = Array::owned(&[2, 4, 6, 1], vec![0.0f32; 48]).unwrap();
    real.image_mut("_a").unwrap().replace_data(r).unwrap();
    raises(real, kind);
    let mut image = subject(DType::C128);
    image.image_mut("_b").unwrap().domain = Domain::Image;
    raises(image, kind);
}

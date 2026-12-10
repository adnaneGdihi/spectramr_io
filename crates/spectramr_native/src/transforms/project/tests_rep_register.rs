//! `RepetitionRegister`: each key moved by its own shift exactly as the family moved it before M8d-2,
//! a `(0, 0)` shift a no-op, the stamp removed, and each refusal planted.

use super::super::super::super::core::dtype::DType;
use super::super::super::super::kernels::fft::{Dir, fft2c};
use super::super::super::super::kernels::shift::fourier_shift;
use super::super::super::super::sample::args::Args;
use super::super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::super::sample::{Array, Domain, Image, Kind};
use super::super::super::stage::{Missing, Stage, StageCtx, StageSpec};
use super::RepetitionRegister;
use num_complex::Complex;

fn texts(v: &[&str]) -> Meta {
    Meta::List(v.iter().map(|t| Meta::Str((*t).into())).collect())
}

fn built(keys: &[&str], shifts: &str) -> Result<RepetitionRegister, String> {
    let given = vec![
        ("mode".to_owned(), Meta::Str("per_key_image".into())),
        ("keys".to_owned(), texts(keys)),
        ("shifts".to_owned(), Meta::Str(shifts.into())),
    ];
    given_built(&given)
}

fn given_built(given: &[(String, Meta)]) -> Result<RepetitionRegister, String> {
    let a = Args::new(&RepetitionRegister::SPEC, given).map_err(|e| e.to_string())?;
    let s = RepetitionRegister::build(&a).map_err(|e| e.to_string())?;
    a.finish().map_err(|e| e.to_string())?;
    Ok(s)
}

fn values(c: usize, seed: usize) -> Vec<Complex<f64>> {
    (0..c * 4 * 6)
        .map(|i| {
            let t = (i * 5 + seed * 17) as f64;
            Complex::new((t * 0.29).sin() * 40.0, (t * 0.13).cos() * 25.0)
        })
        .collect()
}

fn kspace(held: DType, c: usize, seed: usize) -> Array<'static> {
    let v = values(c, seed);
    match held {
        DType::C64 => {
            let v: Vec<Complex<f32>> = v
                .iter()
                .map(|z| Complex::new(z.re as f32, z.im as f32))
                .collect();
            Array::owned(&[c, 4, 6, 1], v)
        }
        _ => Array::owned(&[c, 4, 6, 1], v),
    }
    .unwrap()
}

fn subject(held: DType, shifts: Meta) -> Subject<'static> {
    let mut e: Vec<(String, Entry<'static>)> = Vec::new();
    for (j, k) in ["_a", "_b"].iter().enumerate() {
        let im = Image::new(kspace(held, 2 + j, j), None, Kind::Scalar, Domain::KSpace).unwrap();
        e.push(((*k).into(), Entry::Image(im)));
    }
    e.push(("_moves".into(), Entry::Meta(shifts)));
    Subject::new(e).unwrap()
}

fn shifts(shape: Vec<usize>, values: Vec<f64>) -> Meta {
    Meta::Floats {
        shape,
        values,
        f32: false,
    }
}

fn run(st: &RepetitionRegister, s: &mut Subject<'static>) -> Result<(), String> {
    st.apply(s, &mut StageCtx::new(Err(Missing::Scope), 0, 1))
        .map_err(|e| e.to_string())
}

/// The family's move before M8d-2.
fn before<T: super::FftReal + super::Real>(
    mut z: Vec<Complex<T>>,
    c: usize,
    d: (f64, f64),
) -> Vec<Complex<T>> {
    fft2c(&mut z, (4, 6, 1), Dir::Inverse, 1).unwrap();
    fourier_shift(&mut z, (4, 6), &vec![(d.0 as f32, d.1 as f32); c], 1).unwrap();
    fft2c(&mut z, (4, 6, 1), Dir::Forward, 1).unwrap();
    z
}

#[test]
fn each_key_moves_as_the_family_moved_it_and_a_zero_shift_is_a_no_op() {
    for held in [DType::C64, DType::C128] {
        let st = built(&["_a", "_b"], "_moves").unwrap();
        let mut s = subject(held, shifts(vec![2, 2], vec![0.5, -1.25, 0.0, 0.0]));
        run(&st, &mut s).unwrap();
        assert!(!s.contains("_moves"));
        let got = s.image("_a").unwrap().data().bytes().to_vec();
        let a = kspace(held, 2, 0);
        let want = match held {
            DType::C64 => {
                let z = before(a.view::<Complex<f32>>().unwrap().to_vec(), 2, (0.5, -1.25));
                Array::owned(&[2, 4, 6, 1], z).unwrap()
            }
            _ => {
                let z = before(a.view::<Complex<f64>>().unwrap().to_vec(), 2, (0.5, -1.25));
                Array::owned(&[2, 4, 6, 1], z).unwrap()
            }
        };
        assert_eq!(got, want.bytes(), "{}", held.name());
        assert_ne!(got, a.bytes(), "the move must change the key");
        let b = s.image("_b").unwrap();
        assert_eq!(b.data().bytes(), kspace(held, 3, 1).bytes());
        assert_eq!(b.domain, Domain::KSpace);
    }
}

#[test]
fn each_misdeclared_option_is_refused_at_build() {
    let refused = |keys: &[&str], name: &str, want: &str| {
        let text = built(keys, name).err().expect("must be refused");
        assert!(text.contains(want), "{text:?} lacks {want:?}");
    };
    refused(&[], "_moves", "needs at least one key");
    refused(&["_a", "_b", "_a"], "_moves", "names key \"_a\" twice");
    refused(&["_a"], "moves", "must be a private stamp");
}

#[test]
fn each_misdeclared_mode_or_source_is_refused_at_build() {
    let text = |v: &str| Meta::Str(v.into());
    let refused = |given: Vec<(&str, Meta)>, want: &str| {
        let given: Vec<(String, Meta)> =
            given.into_iter().map(|(k, v)| (k.to_owned(), v)).collect();
        let err = given_built(&given).err().expect("must be refused");
        assert!(err.contains(want), "{err:?} lacks {want:?}");
    };
    let groups = || texts(&["_g"]);
    refused(
        vec![("mode", text("anywhere"))],
        "mode must be 'per_key_image' or 'onto_input_kspace'",
    );
    refused(
        vec![
            ("mode", text("onto_input_kspace")),
            ("source", text("guess")),
            ("groups", groups()),
        ],
        "source must be 'store' or 'estimate'",
    );
    refused(
        vec![
            ("mode", text("per_key_image")),
            ("source", text("estimate")),
        ],
        "'per_key_image' moves by given shifts only",
    );
    refused(
        vec![
            ("mode", text("onto_input_kspace")),
            ("groups", texts(&["g"])),
        ],
        "group \"g\" must be a private prefix",
    );
    refused(
        vec![
            ("mode", text("onto_input_kspace")),
            ("source", text("estimate")),
            ("groups", groups()),
        ],
        "'estimate' needs registration 'translation'",
    );
    refused(
        vec![
            ("mode", text("onto_input_kspace")),
            ("groups", groups()),
            ("keys", texts(&["_a"])),
        ],
        "was given and not read",
    );
    let ok = vec![
        ("mode".to_owned(), text("onto_input_kspace")),
        ("source".to_owned(), text("estimate")),
        ("registration".to_owned(), text("translation")),
        ("groups".to_owned(), groups()),
    ];
    assert!(given_built(&ok).is_ok());
}

#[test]
fn each_malformed_item_raises() {
    let st = built(&["_a", "_b"], "_moves").unwrap();
    let raises = |mut s: Subject<'static>, want: &str| {
        let err = run(&st, &mut s).expect_err("must raise");
        assert!(err.contains(want), "{err:?} lacks {want:?}");
    };
    let stamp = "must be (2, 2) floats";
    raises(subject(DType::C64, shifts(vec![2, 3], vec![0.0; 6])), stamp);
    raises(subject(DType::C64, shifts(vec![4], vec![0.0; 4])), stamp);
    raises(subject(DType::C64, Meta::Int(0)), stamp);
    let mut none = subject(DType::C64, Meta::Int(0));
    none.remove("_moves").unwrap();
    raises(none, stamp);
    let zero = || shifts(vec![2, 2], vec![0.0; 4]);
    let mut gone = subject(DType::C64, zero());
    gone.remove("_b").unwrap();
    raises(gone, "_b");
    let kind = "must be complex k-space (C, H, W, 1)";
    let mut real = subject(DType::C64, zero());
    let r = Array::owned(&[2, 4, 6, 1], vec![0.0f32; 48]).unwrap();
    real.image_mut("_a").unwrap().replace_data(r).unwrap();
    raises(real, kind);
    let mut deep = subject(DType::C64, zero());
    let d = Array::owned(&[1, 4, 6, 2], vec![Complex::new(0.0f32, 0.0); 48]).unwrap();
    deep.image_mut("_a").unwrap().replace_data(d).unwrap();
    raises(deep, kind);
    let mut image = subject(DType::C64, zero());
    image.image_mut("_a").unwrap().domain = Domain::Image;
    raises(image, kind);
}

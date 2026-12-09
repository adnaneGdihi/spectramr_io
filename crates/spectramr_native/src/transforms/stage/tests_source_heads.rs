//! `FixedScale`, `UnitRange` and `ConcatRole`, each rule with a planted violation: the division in
//! float32 (float64 under a double plan, one rounding to float16 under a half plan), an absent role
//! skipped and a non-uint8 one refused; the min-max only under `normalized`, and a float16 map
//! refused; the role joined with torch's promotion and torch's error texts.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::Error;
use super::super::super::core::half::F16;
use super::super::super::sample::args::Args;
use super::super::super::sample::array::Array;
use super::super::super::sample::cast::cast_real;
use super::super::super::sample::precision::PrecisionPlan;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::concat_role::ConcatRole;
use super::source_scale::{FixedScale, UnitRange};
use super::{Missing, Stage, StageCtx, StageSpec};

fn texts(v: &[&str]) -> Meta {
    Meta::List(v.iter().map(|t| Meta::Str((*t).into())).collect())
}

fn built<S: StageSpec>(given: Vec<(&str, Meta)>) -> Result<S, String> {
    let given: Vec<(String, Meta)> = given.into_iter().map(|(k, v)| (k.into(), v)).collect();
    let a = Args::new(&S::SPEC, &given).map_err(|e| e.to_string())?;
    let s = S::build(&a).map_err(|e| e.to_string())?;
    a.finish().map_err(|e| e.to_string())?;
    Ok(s)
}

fn img(a: Array<'static>, kind: Kind) -> Entry<'static> {
    Entry::Image(Image::new(a, None, kind, Domain::Image).unwrap())
}

fn run(stage: &dyn Stage, s: &mut Subject<'static>) -> Result<(), Error> {
    stage.apply(s, &mut StageCtx::new(Err(Missing::Scope), 0, 1))
}

fn luma() -> Array<'static> {
    Array::owned(&[1, 2, 3, 1], vec![0u8, 1, 7, 128, 254, 255]).unwrap()
}

fn scale(mode: &str) -> FixedScale {
    built(vec![
        ("keys", texts(&["input", "lesion"])),
        ("divisor", Meta::Float(255.0)),
        ("precision", Meta::Str(mode.into())),
        ("compute", Meta::None),
    ])
    .unwrap()
}

#[test]
fn fixed_scale_divides_in_the_plans_float_and_keeps_the_label_kind() {
    let raw = [0u8, 1, 7, 128, 254, 255];
    for mode in ["single", "double", "half"] {
        let mut s = Subject::new(vec![
            ("input".into(), img(luma(), Kind::Scalar)),
            ("lesion".into(), img(luma(), Kind::Label)),
        ])
        .unwrap();
        run(&scale(mode), &mut s).unwrap();
        for key in ["input", "lesion"] {
            let im = s.image(key).unwrap();
            let x = im.data();
            match mode {
                "double" => {
                    let want: Vec<f64> = raw.iter().map(|&v| f64::from(v) / 255.0).collect();
                    assert_eq!(x.view::<f64>().unwrap(), &want[..]);
                }
                "single" => {
                    let want: Vec<f32> = raw.iter().map(|&v| f32::from(v) / 255.0).collect();
                    assert_eq!(x.view::<f32>().unwrap(), &want[..]);
                }
                _ => {
                    assert_eq!(x.dtype(), DType::F16);
                    let got: Vec<f32> = x
                        .view::<F16>()
                        .unwrap()
                        .iter()
                        .map(|h| h.to_f32())
                        .collect();
                    // The source's former path: divide in float32, then `held`'s one cast.
                    let f: Vec<f32> = raw.iter().map(|&v| f32::from(v) / 255.0).collect();
                    let mut h = vec![F16::ZERO; f.len()];
                    cast_real(&f, &mut h).unwrap();
                    let once: Vec<f32> = h.iter().map(|x| x.to_f32()).collect();
                    assert_eq!(got, once);
                }
            }
        }
        assert_eq!(s.image("lesion").unwrap().kind, Kind::Label);
    }
}

#[test]
fn fixed_scale_skips_an_absent_role_and_refuses_another_dtype() {
    let mut s = Subject::new(vec![("input".into(), img(luma(), Kind::Scalar))]).unwrap();
    run(&scale("single"), &mut s).unwrap();
    let f = Array::owned(&[1, 1, 1, 1], vec![1.0f32]).unwrap();
    let mut t = Subject::new(vec![("input".into(), img(f, Kind::Scalar))]).unwrap();
    assert!(matches!(run(&scale("single"), &mut t), Err(Error::Type(_))));
    let zero = built::<FixedScale>(vec![
        ("keys", texts(&["input"])),
        ("divisor", Meta::Float(0.0)),
        ("precision", Meta::Str("single".into())),
        ("compute", Meta::None),
    ]);
    assert!(zero.is_err());
}

fn maps(units: &str) -> UnitRange {
    built(vec![
        ("keys", texts(&["t1"])),
        ("units", Meta::Str(units.into())),
    ])
    .unwrap()
}

#[test]
fn unit_range_scales_only_normalized_maps_and_refuses_half() {
    let t1 = || Array::owned(&[1, 1, 1, 3], vec![2.0f32, 4.0, 6.0]).unwrap();
    let mut s = Subject::new(vec![("t1".into(), img(t1(), Kind::Scalar))]).unwrap();
    run(&maps("physical"), &mut s).unwrap();
    assert_eq!(
        s.image("t1").unwrap().data().view::<f32>().unwrap(),
        &[2.0, 4.0, 6.0]
    );
    run(&maps("normalized"), &mut s).unwrap();
    assert_eq!(
        s.image("t1").unwrap().data().view::<f32>().unwrap(),
        &[0.0, 0.5, 1.0]
    );
    assert!(
        built::<UnitRange>(vec![
            ("keys", texts(&["t1"])),
            ("units", Meta::Str("si".into()))
        ])
        .is_err()
    );
    let h = Array::owned(&[1, 1, 1, 1], vec![F16::from_f32(1.0)]).unwrap();
    let mut s = Subject::new(vec![("t1".into(), img(h, Kind::Scalar))]).unwrap();
    assert!(matches!(
        run(&maps("normalized"), &mut s),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn concat_role_promotes_and_raises_torchs_texts() {
    let join: ConcatRole = built(vec![
        ("keys", texts(&["a", "b"])),
        ("into", Meta::Str("target".into())),
    ])
    .unwrap();
    let a = Array::owned(&[1, 1, 1, 2], vec![1.0f32, 2.0]).unwrap();
    let b = Array::owned(&[1, 1, 1, 2], vec![3.0f64, 4.0]).unwrap();
    let mut s = Subject::new(vec![
        ("a".into(), img(a, Kind::Scalar)),
        ("b".into(), img(b, Kind::Scalar)),
    ])
    .unwrap();
    run(&join, &mut s).unwrap();
    let t = s.image("target").unwrap();
    assert_eq!(t.data().shape(), &[2, 1, 1, 2]);
    assert_eq!(t.data().view::<f64>().unwrap(), &[1.0, 2.0, 3.0, 4.0]);
    let c = Array::owned(&[1, 1, 1, 3], vec![0.0f32; 3]).unwrap();
    let mut bad = Subject::fields(vec![
        (
            "a".into(),
            img(
                Array::owned(&[1, 1, 1, 2], vec![0.0f32; 2]).unwrap(),
                Kind::Scalar,
            ),
        ),
        ("b".into(), img(c, Kind::Scalar)),
    ]);
    let Err(Error::Runtime(text)) = run(&join, &mut bad) else {
        panic!("a size mismatch must raise torch's RuntimeError")
    };
    assert!(
        text.starts_with("Sizes of tensors must match except in dimension 0."),
        "{text}"
    );
    assert!(
        built::<ConcatRole>(vec![("keys", texts(&[])), ("into", Meta::Str("t".into()))]).is_err()
    );
}

#[test]
fn fixed_scale_reads_precision_through_the_one_owner() {
    let with = |compute: Meta| {
        built::<FixedScale>(vec![
            ("keys", texts(&["input"])),
            ("divisor", Meta::Float(255.0)),
            ("precision", Meta::Str("single".into())),
            ("compute", compute),
        ])
    };
    // The stage refuses exactly what `PrecisionPlan::named`, which a source's `Options` uses too, refuses.
    for bad in ["torch.nope", "torch.int64"] {
        let owner = PrecisionPlan::named("single", Some(bad))
            .err()
            .unwrap()
            .to_string();
        let stage = with(Meta::Str(bad.into())).err().unwrap();
        assert!(
            stage.contains(&owner),
            "{bad}: stage {stage:?}, owner {owner:?}"
        );
    }
    assert!(with(Meta::Str("torch.float64".into())).is_ok());
}

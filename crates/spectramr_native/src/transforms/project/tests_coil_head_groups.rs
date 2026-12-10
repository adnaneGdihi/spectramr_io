//! The coil head's `layout_key`, each rule with a planted violation: the RSS runs over the coils of
//! each coil-major group and keeps the groups (not over all channels, not group-major); the layout
//! leaves the subject; a mismatched layout, real input and a non-`rss_image` method are refused;
//! without the option the head reduces every channel as before.

use super::super::super::super::core::dtype::DType;
use super::super::super::super::sample::args::Args;
use super::super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::super::sample::{Array, Domain, Image, Kind};
use super::super::super::stage::{Missing, Stage, StageCtx, StageSpec};
use super::super::combine_spec::CoilStage;
use num_complex::Complex;

const HW: usize = 6;

fn s(v: &str) -> Meta {
    Meta::Str(v.into())
}

fn head(method: &str, layout: bool) -> Result<CoilStage, String> {
    let mut g: Vec<(String, Meta)> = vec![
        ("method".into(), s(method)),
        ("keys".into(), Meta::List(vec![s("input"), s("target")])),
        ("real_input".into(), s("odd_channels_are_magnitudes")),
        ("pairing".into(), s("slice_interleave")),
        ("mount".into(), s("head")),
        ("precision".into(), s("plan")),
        ("image_key".into(), s("input")),
        ("precision_mode".into(), s("single")),
        ("compute".into(), Meta::None),
    ];
    if layout {
        g.push(("layout_key".into(), s("bart_layout")));
    }
    let a = Args::new(&CoilStage::SPEC, &g).map_err(|e| e.to_string())?;
    let st = CoilStage::build(&a).map_err(|e| e.to_string())?;
    a.finish().map_err(|e| e.to_string())?;
    Ok(st)
}

/// `coils x groups` complex planes of 2 x 3, value `(c + 1) + i (g + p)`.
fn images(coils: usize, groups: usize) -> Vec<Complex<f32>> {
    let mut z = Vec::new();
    for c in 0..coils {
        for g in 0..groups {
            z.extend((0..HW).map(|p| Complex::new((c + 1) as f32, (g + p) as f32)));
        }
    }
    z
}

fn subject(z: Vec<Complex<f32>>, layout: Option<Meta>) -> Subject<'static> {
    let n = z.len() / HW;
    let img = |z: Vec<Complex<f32>>| {
        let a = Array::owned(&[n, 2, 3, 1], z).unwrap();
        Entry::Image(Image::new(a, None, Kind::Scalar, Domain::Image).unwrap())
    };
    let mut e = vec![("input".into(), img(z.clone())), ("target".into(), img(z))];
    if let Some(m) = layout {
        e.push(("bart_layout".into(), Entry::Meta(m)));
    }
    Subject::new(e).unwrap()
}

fn lay(c: i64, g: i64) -> Meta {
    Meta::List(vec![Meta::Int(c), Meta::Int(g)])
}

fn run(st: &CoilStage, sub: &mut Subject<'static>) -> Result<(), String> {
    st.apply(sub, &mut StageCtx::new(Err(Missing::Scope), 0, 1))
        .map_err(|e| e.to_string())
}

#[test]
fn the_rss_runs_over_the_coils_of_each_coil_major_group() {
    let (coils, groups) = (3, 2);
    let z = images(coils, groups);
    let mut sub = subject(z.clone(), Some(lay(3, 2)));
    run(&head("rss_image", true).unwrap(), &mut sub).unwrap();
    assert!(!sub.contains("bart_layout"));
    for key in ["input", "target"] {
        let d = sub.image(key).unwrap().data();
        assert_eq!((d.shape(), d.dtype()), (&[2, 2, 3, 1][..], DType::F32));
        let got = d.view::<f32>().unwrap();
        for g in 0..groups {
            for p in 0..HW {
                let sum: f32 = (0..coils)
                    .map(|c| z[(c * groups + g) * HW + p].norm_sqr())
                    .sum();
                let want = sum.sqrt();
                assert!((got[g * HW + p] - want).abs() <= 1e-6 * want, "{g} {p}");
            }
        }
    }
    // Planted: read group-major, the same buffer gives other values.
    let mut other = subject(z, Some(lay(2, 3)));
    run(&head("rss_image", true).unwrap(), &mut other).unwrap();
    assert_eq!(other.image("input").unwrap().data().shape(), &[3, 2, 3, 1]);
}

#[test]
fn without_the_layout_every_channel_is_reduced_as_before() {
    let mut sub = subject(images(3, 2), None);
    run(&head("rss_image", false).unwrap(), &mut sub).unwrap();
    assert_eq!(sub.image("input").unwrap().data().shape(), &[1, 2, 3, 1]);
}

#[test]
fn a_mismatched_or_malformed_layout_and_real_input_are_refused() {
    let st = head("rss_image", true).unwrap();
    let mut sub = subject(images(3, 2), Some(lay(4, 2)));
    let e = run(&st, &mut sub).err().unwrap();
    assert!(e.contains("layout [4, 2] does not match 6 channels"), "{e}");
    for bad in [lay(0, 2), Meta::List(vec![Meta::Int(6)]), s("3x2")] {
        let mut sub = subject(images(3, 2), Some(bad));
        let e = run(&st, &mut sub).err().unwrap();
        assert!(e.contains("holds no [coil, group] sizes"), "{e}");
    }
    let mut missing = subject(images(3, 2), None);
    assert!(run(&st, &mut missing).is_err());
    let a = Array::owned(&[6, 2, 3, 1], vec![1.0f32; 6 * HW]).unwrap();
    let img = Entry::Image(Image::new(a, None, Kind::Scalar, Domain::Image).unwrap());
    let mut real = Subject::new(vec![
        ("input".into(), img),
        ("bart_layout".into(), Entry::Meta(lay(3, 2))),
    ])
    .unwrap();
    let e = run(&st, &mut real).err().unwrap();
    assert!(e.contains("complex coil images, got image float32"), "{e}");
}

#[test]
fn the_layout_is_refused_under_another_method() {
    let e = head("magnitude", true).err().unwrap();
    assert!(e.contains("under method 'rss_image' only"), "{e}");
}

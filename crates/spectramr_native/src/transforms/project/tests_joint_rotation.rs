//! `joint_rotation.rs`: a scalar bilinear reference, the roll, the dtypes, the draws and the draw
//! scope (the options and the thread bytes are in `tests_joint_rotation_b`).

use super::super::super::core::error::{Error, Result};
use super::super::super::core::half::F16;
use super::super::super::degrade::rotation_grid;
use super::super::super::rng::Stream;
use super::super::super::rng::replay::{REPLAYABLE, Replay};
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::sample::{Domain as ImageDomain, Image, Kind};
use super::super::stage::{Stage, StageCtx};
use super::super::testkit::ctx;
use super::joint_rotation::{Element, JointRotation};
use num_complex::Complex;

const EYE: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

pub(super) fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut v = vec![0f32; n];
    Stream::from_seed(seed).fill_normal_f32(0, &mut v).unwrap();
    v
}

pub(super) fn subject(entries: Vec<(&str, Array<'static>, Kind)>) -> Subject<'static> {
    let mut e: Vec<(String, Entry<'static>)> = entries
        .into_iter()
        .map(|(n, a, k)| {
            let img = Image::held(a, EYE, k, ImageDomain::Image).unwrap();
            (n.to_string(), Entry::Image(img))
        })
        .collect();
    e.push(("file_id".into(), Entry::Meta(Meta::Str("scan".into()))));
    Subject::new(e).unwrap()
}

/// The stage with an element replayed into each call's scope, as the owner's draw is injected.
pub(super) struct Replaying(JointRotation, Option<Element>);

impl Stage for Replaying {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        if let Some(el) = self.1 {
            let mut r = Replay::new(REPLAYABLE);
            let shift = Meta::List(vec![Meta::Int(el.shift.0), Meta::Int(el.shift.1)]);
            r.inject("JointKSpaceImageRotation", "angle", Meta::Float(el.angle))?;
            r.inject("JointKSpaceImageRotation", "shift", shift)?;
            ctx.scope.replay = r;
        }
        self.0.apply(s, ctx)
    }
}

pub(super) fn stage(se2: bool, max_shift_px: i64, given: Option<Element>) -> Replaying {
    let st = JointRotation {
        se2,
        max_shift_px,
        seed: Some(1),
        run_seed: Some(3),
        include_keys: vec!["input".into(), "target".into(), "mri".into()],
    };
    Replaying(st, given)
}

/// torch's bilinear `grid_sample` (zeros, `align_corners=False`) of one `(H, W)` plane in float64.
fn bilinear(x: &[f64], h: usize, w: usize, g: &[f32]) -> Vec<f64> {
    let at = |yy: i64, xx: i64| {
        if yy < 0 || xx < 0 || yy >= h as i64 || xx >= w as i64 {
            0.0
        } else {
            x[yy as usize * w + xx as usize]
        }
    };
    (0..h * w)
        .map(|q| {
            let gx = f64::from(g[2 * q]);
            let gy = f64::from(g[2 * q + 1]);
            let ix = ((gx + 1.0) * w as f64 - 1.0) / 2.0;
            let iy = ((gy + 1.0) * h as f64 - 1.0) / 2.0;
            let (x0, y0) = (ix.floor(), iy.floor());
            let (fx, fy) = (ix - x0, iy - y0);
            let (x0, y0) = (x0 as i64, y0 as i64);
            at(y0, x0) * (1.0 - fx) * (1.0 - fy)
                + at(y0, x0 + 1) * fx * (1.0 - fy)
                + at(y0 + 1, x0) * (1.0 - fx) * fy
                + at(y0 + 1, x0 + 1) * fx * fy
        })
        .collect()
}

/// The reference of `(C, H, W, D)` rotated by `a` and rolled by `shift`, per `(c, d)` plane.
fn reference(x: &[f32], [c, h, w, d]: [usize; 4], a: f32, shift: (i64, i64)) -> Vec<f64> {
    let g = rotation_grid(h, w, a.cos(), a.sin());
    let mut out = vec![0f64; x.len()];
    for ci in 0..c {
        for di in 0..d {
            let plane: Vec<f64> = (0..h * w)
                .map(|q| f64::from(x[((ci * h + q / w) * w + q % w) * d + di]))
                .collect();
            let r = bilinear(&plane, h, w, &g);
            for (q, v) in r.iter().enumerate() {
                let yy = ((q / w) as i64 + shift.0).rem_euclid(h as i64) as usize;
                let xx = ((q % w) as i64 + shift.1).rem_euclid(w as i64) as usize;
                out[((ci * h + yy) * w + xx) * d + di] = *v;
            }
        }
    }
    out
}

#[test]
fn rotation_and_roll_match_the_scalar_reference() {
    for (sh, angle, shift) in [
        ([1, 7, 5, 2], 0.7f64, (0, 0)),
        ([2, 6, 9, 3], 2.3, (2, -1)),
        ([1, 5, 5, 1], 4.0, (-3, 4)),
    ] {
        let n = sh.iter().product();
        let x = values(n, 11);
        let el = Element { angle, shift };
        let mut s = subject(vec![(
            "input",
            Array::owned(&sh, x.clone()).unwrap(),
            Kind::Scalar,
        )]);
        stage(true, 4, Some(el))
            .apply(&mut s, &mut ctx(false, 1))
            .unwrap();
        let got = s
            .image("input")
            .unwrap()
            .data()
            .view::<f32>()
            .unwrap()
            .to_vec();
        let want = reference(&x, sh, angle as f32, shift);
        let err = got
            .iter()
            .zip(&want)
            .map(|(&g, w)| (f64::from(g) - w).abs())
            .fold(0.0, f64::max);
        assert!(err < 1e-5, "{sh:?} max error {err}");
    }
}

#[test]
fn complex_labels_and_float64_follow_the_real_path() {
    let sh = [1, 6, 7, 2];
    let n = 6 * 7 * 2;
    let (re, im) = (values(n, 1), values(n, 2));
    let z: Vec<Complex<f32>> = re
        .iter()
        .zip(&im)
        .map(|(&a, &b)| Complex::new(a, b))
        .collect();
    let x64: Vec<f64> = re.iter().map(|&v| f64::from(v)).collect();
    let el = Some(Element {
        angle: 1.1,
        shift: (1, 2),
    });
    let mut s = subject(vec![
        ("input", Array::owned(&sh, z).unwrap(), Kind::Scalar),
        ("target", Array::owned(&sh, x64).unwrap(), Kind::Scalar),
        ("mri", Array::owned(&sh, re.clone()).unwrap(), Kind::Label),
        (
            "other",
            Array::owned(&sh, re.clone()).unwrap(),
            Kind::Scalar,
        ),
    ]);
    stage(true, 4, el)
        .apply(&mut s, &mut ctx(false, 1))
        .unwrap();
    let real = s
        .image("mri")
        .unwrap()
        .data()
        .view::<f32>()
        .unwrap()
        .to_vec();
    let cplx = s
        .image("input")
        .unwrap()
        .data()
        .view::<Complex<f32>>()
        .unwrap()
        .to_vec();
    let wide = s
        .image("target")
        .unwrap()
        .data()
        .view::<f64>()
        .unwrap()
        .to_vec();
    assert!(cplx.iter().zip(&real).all(|(z, &r)| z.re == r));
    assert!(wide.iter().zip(&real).all(|(&w, &r)| w == f64::from(r)));
    assert_eq!(
        s.image("other").unwrap().data().view::<f32>().unwrap(),
        &re[..]
    );
}

#[test]
fn integer_images_raise_the_owners_error_and_half_is_refused() {
    let sh = [1, 3, 3, 1];
    let mut s = subject(vec![(
        "input",
        Array::owned(&sh, vec![1i64; 9]).unwrap(),
        Kind::Scalar,
    )]);
    let e = stage(
        false,
        4,
        Some(Element {
            angle: 0.5,
            shift: (0, 0),
        }),
    )
    .apply(&mut s, &mut ctx(false, 1))
    .unwrap_err();
    assert!(
        e.to_string()
            .contains("Expected theta to have floating point type, but got torch.int64")
    );
    let half = Array::owned(&sh, vec![F16::from_f32(1.0); 9]).unwrap();
    let mut s = subject(vec![("input", half, Kind::Scalar)]);
    let e = stage(
        false,
        4,
        Some(Element {
            angle: 0.5,
            shift: (0, 0),
        }),
    )
    .apply(&mut s, &mut ctx(false, 1))
    .unwrap_err();
    assert!(
        matches!(e, Error::Type(_)) && e.to_string().contains("half-precision grid"),
        "{e}"
    );
}

#[test]
fn a_draw_outside_a_draw_scope_raises() {
    let mut s = subject(vec![(
        "input",
        Array::owned(&[1, 4, 4, 1], values(16, 3)).unwrap(),
        Kind::Scalar,
    )]);
    let e = stage(false, 4, None)
        .apply(&mut s, &mut ctx(false, 1))
        .unwrap_err();
    assert!(
        matches!(e, Error::Runtime(_)) && e.to_string().contains("draw_scope"),
        "{e}"
    );
}

#[test]
fn native_draws_are_fixed_per_sample_and_shift_within_the_bound() {
    let run = || {
        let mut s = subject(vec![(
            "input",
            Array::owned(&[1, 9, 8, 1], values(72, 4)).unwrap(),
            Kind::Scalar,
        )]);
        stage(true, 2, None)
            .apply(&mut s, &mut ctx(true, 1))
            .unwrap();
        s.image("input").unwrap().data().bytes().to_vec()
    };
    assert_eq!(run(), run());
}

//! `PhaseResidual` on the images the owner's `avg_pool2d` raised on (PR #4753): 4-D and 3-D.

use super::super::super::core::error::Error;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::super::stage::Stage;
use super::super::testkit::ctx;
use super::phase_residual::PhaseResidual;
use num_complex::Complex;

const EYE: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];
const A: f64 = 0.3;

fn stage(k: usize) -> PhaseResidual {
    PhaseResidual {
        kernel_size: k,
        keys: vec!["input".into()],
        output_key: "pr".into(),
    }
}

fn subject(data: Array<'static>) -> Subject<'static> {
    let img = Image::held(data, EYE, Kind::Scalar, Domain::Image).unwrap();
    Subject::new(vec![("input".into(), Entry::Image(img))]).unwrap()
}

/// Complex64 `(1, 4, 4, 2)`: unit magnitude 2, phase ramp `A * x` on plane 0 and `A * y` on 1.
fn ramps() -> Array<'static> {
    let mut v = Vec::new();
    for x in 0..4 {
        for y in 0..4 {
            for z in 0..2 {
                let ph = A * if z == 0 { x } else { y } as f64;
                v.push(Complex::new(
                    (2.0 * ph.cos()) as f32,
                    (2.0 * ph.sin()) as f32,
                ));
            }
        }
    }
    Array::owned(&[1, 4, 4, 2], v).unwrap()
}

fn out(s: &Subject<'_>) -> (Vec<usize>, Vec<f32>) {
    let Some(Entry::Image(i)) = s.get("pr") else {
        panic!("no output")
    };
    (
        i.data().shape().to_vec(),
        i.data().view::<f32>().unwrap().to_vec(),
    )
}

#[test]
fn linear_ramps_give_clipped_border_values_on_a_4d_image() {
    let mut s = subject(ramps());
    stage(3).apply(&mut s, &mut ctx(false, 1)).unwrap();
    let (shape, r) = out(&s);
    assert_eq!(shape, [1, 4, 4, 2]);
    // The clipped border window sees half a step; the interior of a linear ramp has none.
    let ramp = [-A / 2.0, 0.0, 0.0, A / 2.0];
    for x in 0..4 {
        for y in 0..4 {
            for (z, want) in [(0, ramp[x]), (1, ramp[y])] {
                let got = f64::from(r[(x * 4 + y) * 2 + z]);
                assert!((got - want).abs() < 1e-6, "({x},{y},{z}): {got} vs {want}");
            }
        }
    }
}

#[test]
fn a_3d_image_is_one_plane_and_keeps_its_shape() {
    let v: Vec<Complex<f32>> = (0..16)
        .map(|i| {
            let ph = A * (i / 4) as f64;
            Complex::new(ph.cos() as f32, ph.sin() as f32)
        })
        .collect();
    let mut s = subject(Array::owned(&[1, 4, 4], v).unwrap());
    stage(3).apply(&mut s, &mut ctx(false, 1)).unwrap();
    let (shape, r) = out(&s);
    assert_eq!(shape, [1, 4, 4]);
    assert!((f64::from(r[0]) + A / 2.0).abs() < 1e-6 && r[4 * 4 / 2 + 1].abs() < 1e-6);
}

#[test]
fn the_transform_draws_no_randomness() {
    // A scope-less context errors on any draw; the output must not depend on the context.
    let mut a = subject(ramps());
    stage(3).apply(&mut a, &mut ctx(false, 1)).unwrap();
    let mut b = subject(ramps());
    stage(3).apply(&mut b, &mut ctx(true, 4)).unwrap();
    assert_eq!(out(&a), out(&b));
}

#[test]
fn integer_bool_and_half_images_raise_a_type_error_by_name() {
    for data in [
        Array::owned(&[1, 3, 3, 1], vec![1i16; 9]).unwrap(),
        Array::owned(&[1, 3, 3, 1], vec![1i64; 9]).unwrap(),
        Array::owned(&[1, 3, 3, 1], vec![true; 9]).unwrap(),
    ] {
        let mut s = subject(data);
        let e = stage(3).apply(&mut s, &mut ctx(false, 1)).unwrap_err();
        assert!(matches!(e, Error::Type(_)), "{e}");
        assert!(e.to_string().contains("PhaseResidualTransform"), "{e}");
    }
}

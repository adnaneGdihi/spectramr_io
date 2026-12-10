//! The blocked step pass (`map::apply`, `map::apply_inplace`) against the per-element sequence it
//! replaced, kept here verbatim as the definition: every output bit, in f32 and f64, across block
//! and chunk edges, with non-finite input and bounds, at 1 and 3 threads, with planted near misses.

use super::super::math::Real;
use super::super::math::elementwise::clamp;
use super::map::{self, Step};

/// The former per-element step sequence, each scalar cast to the dtype.
fn definition<T: Real>(steps: &[Step], mut v: T) -> T {
    for s in steps {
        v = match *s {
            Step::Sub(a) => v - T::from_f64(a),
            Step::Div(a) => v / T::from_f64(a),
            Step::Mul(a) => v * T::from_f64(a),
            Step::Add(a) => v + T::from_f64(a),
            Step::Clamp(lo, hi) => clamp(v, lo.map(T::from_f64), hi.map(T::from_f64)),
            Step::ClipF64(lo, hi) => {
                let f = v.to_f64();
                T::from_f64(if f.is_nan() || lo.is_nan() || hi.is_nan() {
                    f64::NAN
                } else {
                    f.max(lo).min(hi)
                })
            }
        };
    }
    v
}

/// Twelve decades of both signs, with +-0, +-inf, NaN and subnormals mixed in.
fn data<T: Real>(n: usize) -> Vec<T> {
    let mut s = 0x2545_f491_4f6c_dd1du64;
    (0..n)
        .map(|i| {
            s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let v = match i % 97 {
                0 => f64::NAN,
                1 => f64::INFINITY,
                2 => f64::NEG_INFINITY,
                3 => -0.0,
                4 => 1e-41,
                _ => {
                    let u = (s >> 11) as f64 / (1u64 << 53) as f64;
                    (u - 0.5) * 10f64.powf(12.0 * u - 6.0)
                }
            };
            T::from_f64(v)
        })
        .collect()
}

/// Equal bits, except that two NaNs are equal whatever their sign and payload.
fn same<T: Real>(a: &[T], b: &[T]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            (x.is_nan() && y.is_nan()) || x.to_f64().to_bits() == y.to_f64().to_bits()
        })
}

fn sequences() -> Vec<Vec<Step>> {
    vec![
        vec![],
        vec![Step::Mul(0.37)],
        vec![
            Step::Sub(0.5),
            Step::Div(1.7),
            Step::Clamp(Some(-1.0), Some(2.0)),
            Step::Mul(3.0),
            Step::Add(-0.25),
        ],
        vec![Step::Clamp(None, Some(0.1)), Step::Clamp(Some(-0.1), None)],
        vec![Step::Clamp(None, None), Step::Div(3.0)],
        vec![Step::Sub(-2.5), Step::ClipF64(-1e3, 1e3), Step::Mul(1e-3)],
        vec![Step::ClipF64(f64::NAN, 1.0)],
        vec![Step::Div(0.0), Step::Add(1.0)],
    ]
}

fn check<T: Real>() {
    for n in [0, 1, 1023, 1024, 1025, 3 * 16 * 1024 + 7] {
        let x = data::<T>(n);
        for steps in sequences() {
            let want: Vec<T> = x.iter().map(|&v| definition(&steps, v)).collect();
            for t in [1, 3] {
                let mut got = vec![T::ZERO; n];
                map::apply(&x, &mut got, &steps, t).unwrap();
                assert!(same(&got, &want), "apply n={n} t={t} {steps:?}");
                let mut inplace = x.clone();
                map::apply_inplace(&mut inplace, &steps, t).unwrap();
                assert!(same(&inplace, &want), "inplace n={n} t={t} {steps:?}");
            }
        }
    }
}

#[test]
fn the_blocked_pass_is_the_per_element_sequence_bitwise_in_f32_and_f64() {
    check::<f32>();
    check::<f64>();
}

#[test]
fn planted_near_misses_turn_the_comparison_red() {
    let x = data::<f32>(4099);
    let steps = sequences()[2].clone();
    let mut got = vec![0f32; x.len()];
    map::apply(&x, &mut got, &steps, 1).unwrap();
    let plant = |f: &dyn Fn(f32) -> f32| x.iter().map(|&v| f(v)).collect::<Vec<f32>>();
    // Unplanted control: the definition itself must match.
    assert!(same(&got, &plant(&|v| definition(&steps, v))));
    // The divide as a reciprocal multiply.
    let recip = 1.0f32 / 1.7;
    let rec = plant(&|v| definition(&steps[2..], (v - 0.5) * recip));
    assert!(!same(&got, &rec), "reciprocal divide");
    // A clamp that sends NaN to a bound (f32::clamp keeps NaN; max/min do not).
    #[allow(clippy::manual_clamp)]
    let nan_lost = plant(&|v| ((((v - 0.5) / 1.7).max(-1.0).min(2.0)) * 3.0) + -0.25);
    assert!(!same(&got, &nan_lost), "clamp drops NaN");
    // Two steps exchanged.
    let swapped = [steps[1], steps[0], steps[2], steps[3], steps[4]];
    assert!(
        !same(&got, &plant(&|v| definition(&swapped, v))),
        "steps reordered"
    );
}

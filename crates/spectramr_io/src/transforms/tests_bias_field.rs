//! The plane-at-a-time bias field is bitwise the term-by-term whole-volume sum it replaced, at
//! one and several threads, for 3-D volumes and single slices.

use super::super::kernels::math::elementwise::npow;
use super::intensity::bias_field_threads;

/// The former `bias_field`: one pass over the whole volume per polynomial term.
fn reference(spatial: [usize; 3], order: usize, coefficients: &[f64], invert: bool) -> Vec<f32> {
    let axes = spatial.map(|n| {
        let half = n as f64 / 2.0;
        let mut r: Vec<f64> = (0..n).map(|i| -half + i as f64 + 0.5).collect();
        let max = r.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if max > 0.0 {
            r.iter_mut().for_each(|v| *v /= max);
        }
        r
    });
    let [nx, ny, nz] = spatial;
    let mut field = vec![0f64; nx * ny * nz];
    let mut i = 0;
    for xo in 0..=order {
        for yo in 0..=order - xo {
            for zo in 0..=order - xo - yo {
                let c = coefficients[i];
                for (a, &x) in axes[0].iter().enumerate() {
                    for (b, &y) in axes[1].iter().enumerate() {
                        for (k, &z) in axes[2].iter().enumerate() {
                            let (xv, yv) = (c * npow(x, xo as f64), npow(y, yo as f64));
                            field[(a * ny + b) * nz + k] += xv * yv * npow(z, zo as f64);
                        }
                    }
                }
                i += 1;
            }
        }
    }
    field
        .iter()
        .map(|&v| {
            let e = v.exp() as f32;
            if invert { 1.0 / e } else { e }
        })
        .collect()
}

#[test]
fn the_field_is_bitwise_the_term_by_term_sum() {
    let coefficients: Vec<f64> = (0..20).map(|i| 0.37 * (i as f64 * 1.3).sin()).collect();
    for spatial in [[17, 23, 9], [40, 33, 1], [1, 1, 1], [64, 64, 64]] {
        for invert in [false, true] {
            let want = reference(spatial, 3, &coefficients, invert);
            for threads in [1, 4] {
                let got = bias_field_threads(spatial, 3, &coefficients, invert, threads).unwrap();
                let same = got
                    .iter()
                    .zip(&want)
                    .all(|(g, w)| g.to_bits() == w.to_bits());
                assert!(
                    same && got.len() == want.len(),
                    "{spatial:?} {invert} {threads}"
                );
            }
        }
    }
}

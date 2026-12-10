//! Reductions over k-space repetitions (`infrastructure/physics/m4raw_pseudo_gt.py`): the global
//! phase alignment of one repetition onto another, the repetition mean, and the translation estimate
//! of a group ([`register`]).
//!
//! - [`phase_align`]: `rep * exp(-j angle(sum rep conj(ref)))`, one phase per `plane`-long run
//!   (a `(slice, coil)` image). The inner product is summed in float64 and the rotation taken
//!   from it, where the owner sums and rotates in float32: allclose, not bitwise.
//! - [`mean`]: `torch.stack(reps).mean(0)`: the repetitions summed in order, then each component
//!   times `1 / n` rounded to the element type (torch's mean). Bitwise.
//!
//! - [`phase_aligned_mean`]: every repetition aligned onto the first, then [`mean`].
//!
//! Peak memory: one output the size of a repetition ([`phase_aligned_mean`]: one per repetition).

pub mod register;

#[cfg(test)]
mod tests_register;

use super::super::core::error::{Error, Result};
use super::math::Real;
use num_complex::Complex;

/// `rep` rotated per `plane`-long run by the phase that best aligns it to `reference`.
pub fn phase_align<T: Real>(
    rep: &[Complex<T>],
    reference: &[Complex<T>],
    plane: usize,
) -> Result<Vec<Complex<T>>> {
    if rep.len() != reference.len() || plane == 0 || !rep.len().is_multiple_of(plane) {
        return Err(Error::Value(format!(
            "phase_align: repetition {} and reference {} values in runs of {plane}",
            rep.len(),
            reference.len()
        )));
    }
    let mut out = Vec::with_capacity(rep.len());
    for (r, q) in rep.chunks_exact(plane).zip(reference.chunks_exact(plane)) {
        let (mut re, mut im) = (0f64, 0f64);
        for (a, b) in r.iter().zip(q) {
            let (ar, ai, br, bi) = (a.re.to_f64(), a.im.to_f64(), b.re.to_f64(), b.im.to_f64());
            re += ar * br + ai * bi;
            im += ai * br - ar * bi;
        }
        let theta = im.atan2(re);
        let (c, s) = (T::from_f64(theta.cos()), T::from_f64(-theta.sin()));
        out.extend(
            r.iter()
                .map(|z| Complex::new(z.re * c - z.im * s, z.re * s + z.im * c)),
        );
    }
    Ok(out)
}

/// The mean of equally long repetitions, as torch's `stack(reps).mean(0)`.
pub fn mean<T: Real>(reps: &[&[Complex<T>]]) -> Result<Vec<Complex<T>>> {
    let Some(first) = reps.first() else {
        return Err(Error::Value(
            "[M4Raw] _average_reps received no repetitions to average.".into(),
        ));
    };
    if reps.iter().any(|r| r.len() != first.len()) {
        return Err(Error::Value(
            "repetition mean: repetitions differ in size".into(),
        ));
    }
    let mut out = first.to_vec();
    for r in &reps[1..] {
        for (o, z) in out.iter_mut().zip(r.iter()) {
            *o = Complex::new(o.re + z.re, o.im + z.im);
        }
    }
    let k = T::from_f64(1.0 / reps.len() as f64);
    for o in &mut out {
        *o = Complex::new(o.re * k, o.im * k);
    }
    Ok(out)
}

/// `phase_aligned_mean(reps, reps[0])`: each repetition aligned onto the first, then the mean.
pub fn phase_aligned_mean<T: Real>(
    reps: &[&[Complex<T>]],
    plane: usize,
) -> Result<Vec<Complex<T>>> {
    let Some(anchor) = reps.first() else {
        return mean::<T>(&[]);
    };
    let aligned = reps
        .iter()
        .map(|r| phase_align(r, anchor, plane))
        .collect::<Result<Vec<_>>>()?;
    mean(&aligned.iter().map(Vec::as_slice).collect::<Vec<_>>())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_is_sum_times_reciprocal() {
        let a = [Complex::new(1.0f32, 2.0)];
        let b = [Complex::new(2.0f32, 4.0)];
        let c = [Complex::new(4.0f32, 1.0)];
        let m = mean(&[&a, &b, &c]).unwrap();
        let k = (1.0f64 / 3.0) as f32;
        assert_eq!(m[0], Complex::new(7.0 * k, 7.0 * k));
    }

    #[test]
    fn phase_align_removes_a_global_rotation() {
        let reference: Vec<Complex<f64>> = (0..8)
            .map(|i| Complex::new(i as f64 + 1.0, 0.5 * i as f64))
            .collect();
        let rot = Complex::from_polar(1.0, 1.1);
        let rep: Vec<_> = reference.iter().map(|z| z * rot).collect();
        let got = phase_align(&rep, &reference, 4).unwrap();
        for (g, r) in got.iter().zip(&reference) {
            assert!(crate::kernels::math::exact::cabs(g - r) < 1e-12);
        }
    }

    #[test]
    fn mismatched_inputs_are_refused() {
        let a = [Complex::new(1.0f32, 0.0); 4];
        assert!(phase_align(&a, &a[..2], 2).is_err());
        assert!(mean::<f32>(&[]).is_err());
    }
}

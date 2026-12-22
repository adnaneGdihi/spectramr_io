//! What a mask is worth to a method: measurements for [`QualityReq::measure`].
//!
//! [`QualityReq::measure`]: super::meta::QualityReq

use super::meta::{Limit, OnFail, QualityReq};
use crate::kernels::fft::{Conv, Dir, UnitPlan};
use num_complex::Complex;

/// Aliasing that a sparsity penalty can tell from the image. Necessary and not sufficient: 1-D
/// line masks that pass still gain little from sparsity alone.
pub const INCOHERENCE: QualityReq = QualityReq {
    name: "incoherence",
    limit: Limit::AtMost(0.55),
    on_fail: OnFail::Warn,
    measure: |l| sidelobe(l.mask, l.plane),
};

/// The largest side lobe of the mask's point-spread function over its peak, 1 for an empty mask.
/// The lines of a line mask are weighted by the spacing around them, without which a dense
/// centre reads as coherent.
fn sidelobe(mask: &[f32], (h, w): (usize, usize)) -> f64 {
    if mask.chunks(w).all(|r| r == &mask[..w]) {
        return peak_ratio(&spaced(&mask[..w]), (1, w));
    }
    if mask.chunks(w).all(|r| r.iter().all(|v| *v == r[0])) {
        let column: Vec<f32> = mask.iter().step_by(w).copied().collect();
        return peak_ratio(&spaced(&column), (1, h));
    }
    peak_ratio(mask, (h, w))
}

/// Each sampled line at half the circular distance between its two sampled neighbours.
fn spaced(line: &[f32]) -> Vec<f32> {
    let n = line.len();
    let at: Vec<usize> = (0..n).filter(|&k| line[k] != 0.0).collect();
    let mut out = vec![0.0; n];
    for (k, &q) in at.iter().enumerate() {
        let before = at[(k + at.len() - 1) % at.len()];
        let after = at[(k + 1) % at.len()];
        out[q] = ((q + n - before) % n + (after + n - q) % n) as f32 * 0.5;
    }
    out
}

fn peak_ratio(weights: &[f32], (h, w): (usize, usize)) -> f64 {
    let mut psf: Vec<Complex<f32>> = weights.iter().map(|&v| Complex::new(v, 0.0)).collect();
    let plan = UnitPlan::<f32>::new(&[h, w], &[0, 1], Dir::Inverse, Conv::Plain);
    plan.run(None, &mut psf, &mut plan.scratch());
    let size = |z: &Complex<f32>| f64::from(z.re).hypot(f64::from(z.im));
    let peak = size(&psf[0]);
    if peak == 0.0 {
        return 1.0;
    }
    psf[1..].iter().map(size).fold(0.0, f64::max) / peak
}

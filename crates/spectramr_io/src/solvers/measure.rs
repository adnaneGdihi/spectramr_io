//! What a mask is worth to a method: measurements for [`QualityReq::measure`]. The g-factor is in
//! `gfactor.rs`.
//!
//! [`QualityReq::measure`]: super::meta::QualityReq

use super::meta::{Limit, QualityReq};
use crate::kernels::fft::{Conv, Dir, UnitPlan};
use num_complex::Complex;

/// Aliasing that a sparsity penalty can tell from the image. Necessary and not sufficient: 1-D
/// line masks that pass still gain little from sparsity alone.
pub const INCOHERENCE: QualityReq = QualityReq::new("incoherence", Limit::AtMost(0.55), |l| {
    sidelobe(l.mask, l.frames, l.plane)
});

/// The axis a mask's lines are counted along, when it is constant along the other one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lines {
    /// Constant down the columns: lines at `w` positions.
    AlongW,
    AlongH,
}

/// How the `(h, w)` planes of `mask` are line masks, all alike.
pub fn lines(mask: &[f32], (h, w): (usize, usize)) -> Option<Lines> {
    let planes = || mask.chunks(h * w);
    if planes().all(|p| p.chunks(w).all(|r| r == &p[..w])) {
        return Some(Lines::AlongW);
    }
    (planes().all(|p| p.chunks(w).all(|r| r.iter().all(|v| *v == r[0])))).then_some(Lines::AlongH)
}

/// The line profile of each plane, one after another, and the number of lines.
pub fn profiles(mask: &[f32], (h, w): (usize, usize), along: Lines) -> (Vec<f32>, usize) {
    match along {
        Lines::AlongW => {
            let first = mask.chunks(h * w).flat_map(|p| p[..w].iter().copied());
            (first.collect(), w)
        }
        Lines::AlongH => (mask.iter().step_by(w).copied().collect(), h),
    }
}

/// The largest side lobe of the point-spread function over its peak, 1 for an empty mask. Over
/// several frames it is the function of the pattern in space and frame together, whose side lobes
/// are the aliases a joint model has to tell apart. The lines of a line mask are weighted by the
/// spacing around them, without which a dense centre reads as coherent.
fn sidelobe(mask: &[f32], frames: usize, (h, w): (usize, usize)) -> f64 {
    let Some(along) = lines(mask, (h, w)) else {
        return peak_ratio(mask, &[frames, h, w]);
    };
    let (p, n) = profiles(mask, (h, w), along);
    let weighted: Vec<f32> = p.chunks(n).flat_map(spaced).collect();
    peak_ratio(&weighted, &[frames, 1, n])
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

fn peak_ratio(weights: &[f32], shape: &[usize; 3]) -> f64 {
    let mut psf: Vec<Complex<f32>> = weights.iter().map(|&v| Complex::new(v, 0.0)).collect();
    let plan = UnitPlan::<f32>::new(shape, &[0, 1, 2], Dir::Inverse, Conv::Plain);
    plan.run(None, &mut psf, &mut plan.scratch());
    let size = |z: &Complex<f32>| f64::from(z.re).hypot(f64::from(z.im));
    let peak = size(&psf[0]);
    if peak == 0.0 {
        return 1.0;
    }
    psf[1..].iter().map(size).fold(0.0, f64::max) / peak
}

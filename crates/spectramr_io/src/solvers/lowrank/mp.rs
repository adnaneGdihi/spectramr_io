//! The Marchenko-Pastur rule of Veraart et al. (NeuroImage 142:394, 2016) and its host patch
//! loop; the CUDA half is `lr_shrink` with `mp`.

use super::host::{Block, pixels};
use super::tiles::Tiling;
use crate::core::error::Result;
use crate::core::scoped_par::map_runs;
use crate::solvers::space::C32;

/// From the ascending eigenvalues of `M^H M`, `M` `(pixels, w.len())`: the noise's standard
/// deviation and the first column that is signal.
fn noise(w: &[f64], pixels: usize) -> (f64, usize) {
    let e = w.len();
    let (r, q) = (e.min(pixels), e.max(pixels) as f64);
    let value = |p: usize| w[e - r + p].max(0.0) / q;
    let (mut sum, mut sigma2, mut cut) = (0.0, 0.0, 0);
    for p in 0..r {
        sum += value(p);
        let mean = sum / (p + 1) as f64;
        let edge = (value(p) - value(0)) / (4.0 * ((p + 1) as f64 / q).sqrt());
        if edge < mean {
            (sigma2, cut) = (mean, p + 1);
        }
    }
    (sigma2.sqrt(), e - r + cut)
}

/// Denoises every patch of `x` in place and adds each patch's sigma and rank to its pixels.
pub(super) fn patches(
    t: &Tiling,
    items: usize,
    threads: usize,
    x: &mut [C32],
    (sigma, rank): (&mut [C32], &mut [C32]),
) -> Result<()> {
    let (e, plane) = (t.frames, t.plane.0 * t.plane.1);
    let (n, (down, across)) = (e * plane, t.grid());
    let parts: Vec<(usize, usize, usize)> = (0..items)
        .flat_map(|item| (0..down * across).map(move |b| (item, b / across, b % across)))
        .collect();
    let source = &*x;
    let done = map_runs(&parts, threads, |run| {
        let mut block = Block::new(e);
        (run.iter())
            .map(|&(item, i, j)| {
                block.m.clear();
                for f in 0..e {
                    let frame = &source[item * n + f * plane..][..plane];
                    block.m.extend(pixels(t, (i, j)).map(|p| frame[p]));
                }
                block.decompose()?;
                let count = block.m.len() / e;
                let (s, first) = noise(&block.w, count);
                let bad = block.w[0].is_nan();
                block.project(|col, _| {
                    let gain = f64::from(u8::from(col >= first));
                    if bad { f64::NAN } else { gain }
                })?;
                Ok((block.out.clone(), s, e - first))
            })
            .collect::<Vec<Result<_>>>()
    });
    for (&(item, i, j), out) in parts.iter().zip(done.into_iter().flatten()) {
        let (out, s, kept) = out?;
        let count = out.len() / e;
        for (k, p) in pixels(t, (i, j)).enumerate() {
            (0..e).for_each(|f| x[item * n + f * plane + p] = out[f * count + k]);
            sigma[item * plane + p] += C32::new(s as f32, 0.0);
            rank[item * plane + p] += C32::new(kept as f32, 0.0);
        }
    }
    Ok(())
}

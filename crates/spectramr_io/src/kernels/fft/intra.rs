//! One unit's passes on several threads, for a transform with fewer leading units than threads
//! and nothing trailing the last transformed axis (one `(1, X, Y, Z)` volume over all three
//! axes, one `(1, H, W)` slice). Each pass splits into independent lines exactly as the serial
//! pass (`pass.rs`) cuts them: rows by whole rows, a strided axis by slab or, with fewer slabs
//! than threads, by the same `tile_width` column blocks, transformed into a staging copy and
//! scattered back by rows. Every line is transformed from the same values by the same plan, so
//! the output is bitwise the serial path's at any thread count.
//! Peak memory: one staging copy of a slab when a strided axis has fewer slabs than threads.

use super::super::super::core::error::Result;
use super::super::super::core::scoped_par;
use super::pass::{Axis, rows, tile_width, tiles};
use super::plan::FftReal;
use super::unit::UnitPlan;
use num_complex::Complex;

/// Whether [`unit_par`] should run: more threads than leading units and enough bytes to share.
pub(super) fn wanted(lead: usize, bytes: usize, threads: usize) -> bool {
    lead < threads && scoped_par::threads_for(bytes, threads) > 1
}

/// [`UnitPlan::run`] of one unit on `threads`.
pub(super) fn unit_par<T: FftReal>(
    plan: &UnitPlan<T>,
    src: Option<&[Complex<T>]>,
    buf: &mut [Complex<T>],
    threads: usize,
) -> Result<()> {
    let last = plan.axes.len().saturating_sub(1);
    for (k, ax) in plan.axes.iter().enumerate() {
        let from = if k == 0 { src } else { None };
        let scale = if k == last { plan.scale } else { None };
        if ax.inner == 1 {
            rows_par(ax, from, buf, scale, threads)?;
        } else if ax.outer >= threads {
            slabs_par(ax, from, buf, scale, threads)?;
        } else {
            for o in 0..ax.outer {
                let slab = ax.n * ax.inner;
                let at = o * slab..(o + 1) * slab;
                let from = from.map(|s| &s[at.clone()]);
                columns_par(ax, from, &mut buf[at], scale, threads)?;
            }
        }
    }
    Ok(())
}

fn zeros<T: FftReal>(n: usize) -> Vec<Complex<T>> {
    vec![Complex::new(T::ZERO, T::ZERO); n]
}

/// The last axis: runs of whole rows, each through the serial row pass.
fn rows_par<T: FftReal>(
    ax: &Axis<T>,
    src: Option<&[Complex<T>]>,
    buf: &mut [Complex<T>],
    scale: Option<T>,
    threads: usize,
) -> Result<()> {
    scoped_par::try_for_each_run(buf, ax.n, threads, |first, run| -> Result<()> {
        let mut fs = zeros(ax.fft.get_inplace_scratch_len());
        let at = first * ax.n;
        rows(ax, src.map(|s| &s[at..at + run.len()]), run, scale, &mut fs);
        Ok(())
    })
}

/// A strided axis with at least `threads` slabs: runs of whole slabs through the serial pass.
fn slabs_par<T: FftReal>(
    ax: &Axis<T>,
    src: Option<&[Complex<T>]>,
    buf: &mut [Complex<T>],
    scale: Option<T>,
    threads: usize,
) -> Result<()> {
    let slab = ax.n * ax.inner;
    scoped_par::try_for_each_run(buf, slab, threads, |first, run| -> Result<()> {
        let part = Axis {
            n: ax.n,
            outer: run.len() / slab,
            inner: ax.inner,
            pre: ax.pre,
            post: ax.post,
            fft: ax.fft.clone(),
        };
        let mut fs = zeros(ax.fft.get_inplace_scratch_len());
        let mut tile = zeros(tile_width::<T>(ax.n, ax.inner) * ax.n);
        let at = first * slab;
        let from = src.map(|s| &s[at..at + run.len()]);
        tiles(&part, from, run, scale, &mut tile, &mut fs);
        Ok(())
    })
}

/// One slab of a strided axis by column blocks: each block of `tw` columns is gathered (rolled
/// by `pre`) into its own place in a staging copy and transformed there; then every output row
/// is filled from the blocks (rolled by `post`, scaled), as `pass::tiles` scatters a tile.
fn columns_par<T: FftReal>(
    ax: &Axis<T>,
    src: Option<&[Complex<T>]>,
    buf: &mut [Complex<T>],
    scale: Option<T>,
    threads: usize,
) -> Result<()> {
    let (n, inner) = (ax.n, ax.inner);
    let tw = tile_width::<T>(n, inner);
    let mut staging = zeros(n * inner);
    {
        let from: &[Complex<T>] = src.unwrap_or(&*buf);
        scoped_par::try_for_each_run(&mut staging, tw * n, threads, |first, run| -> Result<()> {
            let mut fs = zeros(ax.fft.get_inplace_scratch_len());
            for (k, t) in run.chunks_mut(tw * n).enumerate() {
                let (c0, w) = ((first + k) * tw, t.len() / n);
                let mut dr = ax.pre;
                for r in 0..n {
                    for (j, v) in from[r * inner + c0..r * inner + c0 + w].iter().enumerate() {
                        t[j * n + dr] = *v;
                    }
                    dr = if dr + 1 == n { 0 } else { dr + 1 };
                }
                ax.fft.process_with_scratch(t, &mut fs);
            }
            Ok(())
        })?;
    }
    scoped_par::try_for_each_run(buf, inner, threads, |first, run| -> Result<()> {
        for (k, row) in run.chunks_mut(inner).enumerate() {
            let r = (first + k + n - ax.post) % n;
            for (b, t) in staging.chunks(tw * n).enumerate() {
                let out = &mut row[b * tw..b * tw + t.len() / n];
                match scale {
                    Some(c) => out
                        .iter_mut()
                        .enumerate()
                        .for_each(|(j, v)| *v = t[j * n + r] * c),
                    None => out
                        .iter_mut()
                        .enumerate()
                        .for_each(|(j, v)| *v = t[j * n + r]),
                }
            }
        }
        Ok(())
    })
}

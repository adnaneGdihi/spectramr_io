//! The forward NUFFT (images to samples) and its adjoint (samples to images) on one [`Plan`],
//! batched over leading items (coils, channels, slices) that share the trajectory. At least as many items as threads are split over them, one grid and one thread each; fewer run one after another on every thread.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par::try_for_each_run;
use super::super::fft::{Conv, Dir, transform_threads};
use super::plan::Plan;
use super::spread::{interp, spread};
use num_complex::Complex;

type C32 = Complex<f32>;

/// The unnormalised forward DFT of a `(K0, K1)` grid in place: rows, then columns
/// (`kernels::fft`, `Conv::Plain`), each pass parallel over its lines.
fn fft_grid(grid: &mut [C32], (k0, k1): (usize, usize), threads: usize) -> Result<()> {
    transform_threads(
        None,
        grid,
        &[k0, k1],
        &[1],
        Dir::Forward,
        Conv::Plain,
        threads,
    )?;
    transform_threads(
        None,
        grid,
        &[1, k0, k1],
        &[1],
        Dir::Forward,
        Conv::Plain,
        threads,
    )
}

/// Grid cell of image index `n` on a `k` grid, the image centred at `n / 2`.
fn cell(i: usize, n: usize, k: usize) -> usize {
    (i + k - n / 2) % k
}

fn check(
    plan: &Plan,
    items_in: usize,
    per_in: usize,
    items_out: usize,
    per_out: usize,
) -> Result<usize> {
    if per_in == 0
        || per_out == 0
        || !items_in.is_multiple_of(per_in)
        || !items_out.is_multiple_of(per_out)
    {
        return Err(Error::Value(format!(
            "NUFFT buffers of {items_in} and {items_out} elements are not whole items of {per_in} \
             and {per_out} ({} samples, image {:?})",
            plan.samples(),
            plan.geo.image
        )));
    }
    let b = items_in / per_in;
    if items_out / per_out != b {
        return Err(Error::Value(format!(
            "NUFFT input holds {b} items, output {}",
            items_out / per_out
        )));
    }
    Ok(b)
}

/// Threads over the items, and threads inside one item.
fn split(items: usize, threads: usize) -> (usize, usize) {
    if threads > 1 && items >= threads {
        (threads, 1)
    } else {
        (1, threads)
    }
}

/// `y_j = sum_n x_n exp(-i k_j . (n - N / 2))` for every item of `images` `(B, N0, N1)` into
/// `out` `(B, M)`.
pub fn forward_into(plan: &Plan, images: &[C32], out: &mut [C32], threads: usize) -> Result<()> {
    let (n0, n1) = plan.geo.image;
    let m = plan.samples();
    if m == 0 {
        if !out.is_empty() {
            return Err(Error::Value(
                "NUFFT forward: output for an empty trajectory".into(),
            ));
        }
        return Ok(());
    }
    let items = check(plan, images.len(), n0 * n1, out.len(), m)?;
    let (outer, inner) = split(items, threads);
    try_for_each_run(out, m, outer, |first, run| -> Result<()> {
        let mut grid = vec![C32::new(0.0, 0.0); plan.geo.grid_len()];
        let xs = images[first * n0 * n1..].chunks_exact(n0 * n1);
        for (x, y) in xs.zip(run.chunks_exact_mut(m)) {
            image_to_grid(plan, x, &mut grid, inner)?;
            interp(plan, &grid, y, inner)?;
        }
        Ok(())
    })
}

/// The forward's first half for one `(N0, N1)` image: apodised, centred on the zeroed `grid`
/// `(K0, K1)` and transformed; `spread::interp` or `spread::interp_at` then reads the samples.
pub fn image_to_grid(plan: &Plan, x: &[C32], grid: &mut [C32], threads: usize) -> Result<()> {
    let (n0, n1) = plan.geo.image;
    let (k0, k1) = plan.geo.grid;
    if x.len() != n0 * n1 || grid.len() != k0 * k1 {
        return Err(Error::Value(format!(
            "NUFFT image of {} and grid of {} elements for image {:?}, grid {:?}",
            x.len(),
            grid.len(),
            plan.geo.image,
            plan.geo.grid
        )));
    }
    grid.fill(C32::new(0.0, 0.0));
    for (i0, row) in x.chunks_exact(n1).enumerate() {
        let at = cell(i0, n0, k0) * k1;
        let a = plan.apod0[i0];
        for (i1, &v) in row.iter().enumerate() {
            grid[at + cell(i1, n1, k1)] = v * (a * plan.apod1[i1]);
        }
    }
    fft_grid(grid, (k0, k1), threads)
}

/// The adjoint: `x_n = sum_j w_j y_j exp(+i k_j . (n - N / 2))` for every item of `samples`
/// `(B, M)` into `out` `(B, N0, N1)`, with `w` the `weights` (1 when absent). The inverse DFT is
/// the forward one of the conjugate, so no normalisation enters.
pub fn adjoint_into(
    plan: &Plan,
    samples: &[C32],
    weights: Option<&[f32]>,
    out: &mut [C32],
    threads: usize,
) -> Result<()> {
    let (n0, n1) = plan.geo.image;
    let (k0, k1) = plan.geo.grid;
    let m = plan.samples();
    if m == 0 {
        if !samples.is_empty() {
            return Err(Error::Value(
                "NUFFT adjoint: samples for an empty trajectory".into(),
            ));
        }
        out.fill(C32::new(0.0, 0.0));
        return Ok(());
    }
    let items = check(plan, samples.len(), m, out.len(), n0 * n1)?;
    let (outer, inner) = split(items, threads);
    try_for_each_run(out, n0 * n1, outer, |first, run| -> Result<()> {
        let mut grid = vec![C32::new(0.0, 0.0); plan.geo.grid_len()];
        let ys = samples[first * m..].chunks_exact(m);
        for (y, x) in ys.zip(run.chunks_exact_mut(n0 * n1)) {
            spread(plan, y, weights, true, &mut grid, inner)?;
            fft_grid(&mut grid, (k0, k1), inner)?;
            for (i0, row) in x.chunks_exact_mut(n1).enumerate() {
                let at = cell(i0, n0, k0) * k1;
                let a = plan.apod0[i0];
                for (i1, v) in row.iter_mut().enumerate() {
                    *v = grid[at + cell(i1, n1, k1)].conj() * (a * plan.apod1[i1]);
                }
            }
        }
        Ok(())
    })
}

//! `blocks/volume_warp.py::warp_volume` on the one-slice slab a 2-D kernel runs as
//! (`catalogue/motion_timing.py::run_as_volume`), the one owner of that warp here.
//!
//! A pull-back displacement `(dy, dx)` in pixels becomes torch's grid in the owner's float32
//! order, `linspace(-1, 1, n)[i] + ((2 d) / max(n - 1, 1)) [n > 1]` per axis and `z = -1` (the
//! slab's `linspace(-1, 1, 1)` plus a through-slab displacement that is zero on a slice), and
//! the real and imaginary parts are sampled with [`grid_sample_3d`] (trilinear, align_corners
//! true), torch's 5-D kernel, which the owner's `F.grid_sample` on `(B, 2C, 1, H, W)` runs.
//! Equivalence: bitwise given the displacement. Peak memory: the grid, `3 H W` float32.

use super::super::core::error::Result;
use super::super::kernels::interp::grid_sample::{Padding, grid_sample_3d};
use super::super::masks::traj::linspace_f32;
use super::warp::{Parts, PartsMut};

/// The `[1, 1, H, W, 3]` grid of the displacement `disp(i) = (dy, dx)` at pixel `i`.
pub(super) fn slab_grid(h: usize, w: usize, disp: impl Fn(usize) -> (f32, f32)) -> Vec<f32> {
    let (ys, xs) = (linspace_f32(-1.0, 1.0, h), linspace_f32(-1.0, 1.0, w));
    let step = |n: usize| {
        (
            n.saturating_sub(1).max(1) as f32,
            if n > 1 { 1f32 } else { 0.0 },
        )
    };
    let ((sy, my), (sx, mx)) = (step(h), step(w));
    let mut g = Vec::with_capacity(3 * h * w);
    for (i, &y) in ys.iter().enumerate() {
        for (j, &x) in xs.iter().enumerate() {
            let (dy, dx) = disp(i * w + j);
            g.extend([x + 2.0 * dx / sx * mx, y + 2.0 * dy / sy * my, -1.0]);
        }
    }
    g
}

/// Both parts of a `C`-coil slab sampled at `grid`.
pub(super) fn warp_slab(
    grid: &[f32],
    [c, h, w]: [usize; 3],
    src: Parts,
    dst: PartsMut,
    padding: Padding,
    threads: usize,
) -> Result<()> {
    for (s, d) in src.into_iter().zip(dst) {
        grid_sample_3d(
            s,
            [1, c, 1, h, w],
            grid,
            [1, h, w],
            d,
            padding,
            true,
            threads,
        )?;
    }
    Ok(())
}

//! `blocks/volume_warp.py::warp_volume` on a `(B, C, D, H, W)` complex volume: pull-back
//! `out(r) = x(r + d(r))`, trilinear, border padded, `align_corners` true, with the grid built in
//! the owner's float32 order (`identity + 2 flow / steps * moves`). Only the slice displacement
//! `dz` is carried here (`dy = dx = 0`), the one the multislice axes move.

use super::super::super::core::error::Result;
use super::super::super::kernels::interp::grid_sample::{Padding, grid_sample_3d};
use super::super::super::kernels::math::axis::linspace_f32;
use super::super::C32;

/// `warp_volume`'s `(steps, moves)` along an axis of `n`: a flow of one voxel is `2 / steps`, and an
/// axis of one voxel does not move.
pub(crate) fn steps_moves(n: usize) -> (f32, f32) {
    (
        n.saturating_sub(1).max(1) as f32,
        if n > 1 { 1.0 } else { 0.0 },
    )
}

/// `x` resampled at `z + dz[b, d, h, w]` voxels along D; `dz` is `[B, D, H, W]`.
pub(super) fn warp_dz(
    x: &[C32],
    dz: &[f32],
    [b, c, d, h, w]: [usize; 5],
    threads: usize,
    out: &mut [C32],
) -> Result<()> {
    let (zs, ys, xs) = (
        linspace_f32(-1.0, 1.0, d),
        linspace_f32(-1.0, 1.0, h),
        linspace_f32(-1.0, 1.0, w),
    );
    let (steps, moves) = steps_moves(d);
    let vol = d * h * w;
    let mut grid = Vec::with_capacity(3 * b * vol);
    for bi in 0..b {
        for (k, &z) in zs.iter().enumerate() {
            for (j, &y) in ys.iter().enumerate() {
                for (i, &xx) in xs.iter().enumerate() {
                    let flow = dz[((bi * d + k) * h + j) * w + i];
                    grid.extend([xx, y, z + 2.0 * flow / steps * moves]);
                }
            }
        }
    }
    grid_sample_3d(
        x,
        [b, c, d, h, w],
        &grid,
        [d, h, w],
        out,
        Padding::Border,
        true,
        threads,
    )
}

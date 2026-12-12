//! The `mean` border default of `Affine` on the device (`pad_value::borders_mean` without Otsu,
//! float32 source): the border voxels gathered in the host's order, numpy's pairwise sum with the
//! recursion planned on the host (it depends only on the border count), divided in float32, so
//! each (item, channel) default is bitwise the host's.

use super::Dev;
use super::common::{aligned, u};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};

/// numpy pairwise_sum's leaves `(start, len)` of `n` values and its additions in order (a leaf
/// index pushes, `-1` adds the top two).
fn program(start: usize, n: usize, leaves: &mut Vec<u32>, ops: &mut Vec<i32>) {
    if n <= 128 {
        ops.push((leaves.len() / 2) as i32);
        leaves.extend([start as u32, n as u32]);
        return;
    }
    let n2 = n / 2 - (n / 2) % 8;
    program(start, n2, leaves, ops);
    program(start + n2, n - n2, leaves, ops);
    ops.push(-1);
}

fn border_len([nx, ny, nz]: [usize; 3]) -> usize {
    2 * (nx * ny + nx * nz + ny * nz)
}

pub(super) fn table_bytes(shape: [usize; 5]) -> usize {
    let [b, c, nx, ny, nz] = shape;
    let len = border_len([nx, ny, nz]);
    let leaves = len.div_ceil(32) + 1;
    aligned(4 * b * c * len)
        + aligned(8 * leaves)
        + aligned(8 * leaves)
        + aligned(4 * b * c * leaves)
}

/// `fill[row]` = the mean of row `row`'s border voxels, for every (item, channel) row of `x`.
pub(super) fn border_mean(
    dev: &Dev,
    sc: &mut super::reduce::Scratch,
    x: u64,
    shape: [usize; 5],
    fill: u64,
) -> Result<()> {
    let [b, c, nx, ny, nz] = shape;
    let (rows, len) = (b * c, border_len([nx, ny, nz]));
    let (mut leaves, mut ops) = (Vec::new(), Vec::new());
    program(0, len, &mut leaves, &mut ops);
    let nleaf = leaves.len() / 2;
    let bd = sc.take(4 * rows * len)?;
    let tl = super::intensity::up(dev, sc, &leaves)?;
    let to = super::intensity::up(dev, sc, &ops)?;
    let sums = sc.take(4 * rows * nleaf)?;
    let total = rows * len;
    let mut a = [
        Arg::P(x),
        Arg::P(bd),
        u(nx),
        u(ny),
        u(nz),
        Arg::L(len as u64),
        Arg::L(total as u64),
    ];
    dev.runc("pd_borders", total, &mut a)?;
    let mut a = [
        Arg::P(bd),
        Arg::P(tl),
        u(nleaf),
        Arg::L(len as u64),
        u(rows),
        Arg::P(sums),
    ];
    dev.runc("pd_leaf", nleaf * rows, &mut a)?;
    let count = len as f32;
    if count as usize != len {
        return Err(Error::Unsupported(format!(
            "{len} border voxels exceed a float32 count"
        )));
    }
    let mut a = [
        Arg::P(sums),
        Arg::P(to),
        u(ops.len()),
        u(nleaf),
        u(rows),
        Arg::F(count),
        Arg::P(fill),
    ];
    dev.runc("pd_tree", rows, &mut a)
}

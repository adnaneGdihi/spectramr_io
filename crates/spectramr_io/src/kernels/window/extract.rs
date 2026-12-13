//! The host patch gather: windows `first .. first + count` of a `(B, C, *size)` volume into one
//! `(count * B, C, *roi)` batch, window-major (each window carries the whole batch), which is the
//! owner's `torch.cat` of its `inputs[:, :, z:z+pd, y:y+ph, x:x+pw]` slices of the padded volume.
//!
//! The pad is never materialised: each window is one `gather` (`kernels::math::gather`) with the
//! owner's `F.pad` maps (`Plan::axis_map`) cut to the window. Elements are moved as bytes, so
//! every dtype is the same copy. Windows run in parallel when there are enough of them, else one
//! window's gather takes the threads; each element is written once from one source element, so the
//! result does not depend on the thread count.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par::{self, threads_for};
use super::super::math::gather::gather_bytes;
use super::Plan;

/// Copy windows `first .. first + count` of `x` (`(B, C, *size)` of `itemsize`-byte elements) into
/// `out` (`(count * B, C, *roi)`).
pub fn extract_bytes(
    plan: &Plan,
    x: &[u8],
    itemsize: usize,
    [b, c]: [usize; 2],
    (first, count): (usize, usize),
    out: &mut [u8],
    threads: usize,
) -> Result<()> {
    plan.check_range(first, count)?;
    let want_x = b * c * plan.voxels() * itemsize;
    let slab = b * c * plan.window_voxels() * itemsize;
    if x.len() != want_x || out.len() != count * slab {
        return Err(Error::Value(format!(
            "window gather: x has {} bytes (want {want_x}), out {} (want {})",
            x.len(),
            out.len(),
            count * slab
        )));
    }
    if count == 0 || slab == 0 {
        return Ok(());
    }
    let maps = [plan.axis_map(0)?, plan.axis_map(1)?, plan.axis_map(2)?];
    let shape = [b, c, plan.size[0], plan.size[1], plan.size[2]];
    let fill = vec![0u8; itemsize];
    let t = threads_for(out.len(), threads);
    let outer = t.min(count).max(1);
    let inner = (t / outer).max(1);
    let one = |l: usize, dst: &mut [u8]| -> Result<()> {
        let o = plan.origin(l);
        let mut m: Vec<Vec<isize>> = vec![(0..b as isize).collect(), (0..c as isize).collect()];
        m.extend((0..3).map(|a| maps[a][o[a]..o[a] + plan.roi[a]].to_vec()));
        gather_bytes(x, itemsize, &shape, &m, &fill, dst, inner)
    };
    let items: Vec<(usize, &mut [u8])> = out
        .chunks_mut(slab)
        .enumerate()
        .map(|(k, d)| (first + k, d))
        .collect();
    scoped_par::try_for_each_owned(items, outer, |(l, d)| one(l, d))
}

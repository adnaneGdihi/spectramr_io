//! `metal_artifact` on the device: the dipole offset and the kept fraction of every voxel, then the
//! splat as a gather. Each `(sample, phase-encode row)` is one plane of `D W` target cells: the
//! taps are counted per cell, placed in the cells' lists, and every list is sorted into the order
//! the host's `scatter_add_` adds in, so the sums are the host's and repeat on every run. Only a
//! gradient echo's `powf` and `sinf` differ from the host's. Workspace: per sample `2 D H W` floats
//! for the map, `D H W` cell offsets and `corners D H W` taps.

use super::{Vd, bits};
use crate::backend::cuda::runtime::common::{aligned, u};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::degrade::volume::chemistry::metal::MetalPlan;

/// The planes' cell counts are summed by one thread each: a small block spreads them over the SMs.
const PLANE_BLOCK: u32 = 32;

/// Every sample's `z`, then `y`, then `x` offsets.
pub(super) fn tables(p: &MetalPlan) -> Vec<Vec<u32>> {
    (0..3)
        .map(|a| p.axes.iter().flat_map(|s| bits(&s[a])).collect())
        .collect()
}

/// The offset, kept-fraction, cell and list arrays, in this order.
pub(super) fn bytes(p: &MetalPlan, [b, _, d, h, w]: [usize; 5]) -> usize {
    (3 + p.corners()) * aligned(4 * b * d * h * w)
}

pub(super) fn run(vd: &Vd, p: &MetalPlan, (x, out): (u64, u64)) -> Result<()> {
    let [b, c, d, h, w] = vd.shape;
    let m = b * d * h * w;
    let at = |i: usize| vd.at(vd.r.tmp + i * aligned(4 * m));
    let (off, keep, cells, list) = (at(0), at(1), at(2), at(3));
    let corners = Arg::U(p.corners() as u32);
    let (q, total) = (&p.params, Arg::L(m as u64));
    let moved = [q.bw, q.rf, p.thk, p.pitch].map(Arg::F);
    vd.l.zero(cells, 4 * m)?;
    let mut a: Vec<Arg> = vd.tabs.iter().map(|&t| Arg::P(t)).collect();
    a.extend(
        [
            (q.a * q.a) as f32,
            q.scale,
            q.bw,
            q.te,
            q.rf,
            p.thk,
            p.pitch,
        ]
        .map(Arg::F),
    );
    a.extend([Arg::U(q.gradient_echo.into()), u(p.b0), corners]);
    a.extend([u(d), u(h), u(w), total]);
    a.extend([off, keep, cells].map(Arg::P));
    vd.run("vc_metal_map", m, &mut a)?;
    let blocks = u32::try_from((b * h).div_ceil(PLANE_BLOCK as usize))
        .map_err(|_| Error::Unsupported(format!("{} phase-encode rows", b * h)))?;
    let mut a = [Arg::P(cells), Arg::L((b * h) as u64), u(d * w)];
    vd.l.run("vc_metal_ends", (blocks, 1), PLANE_BLOCK, &mut a)?;
    let mut a = vec![Arg::P(off)];
    a.extend(moved);
    a.extend([
        corners,
        u(d),
        u(h),
        u(w),
        total,
        Arg::P(cells),
        Arg::P(list),
    ]);
    vd.run("vc_metal_place", m, &mut a)?;
    let mut a = [Arg::P(cells), Arg::P(list), corners, u(d * w), total];
    vd.run("vc_metal_sort", m, &mut a)?;
    let mut a = vec![Arg::P(x), Arg::P(out), Arg::U(vd.real.into())];
    a.extend([off, keep, cells, list].map(Arg::P));
    a.extend(moved);
    a.extend([corners, u(c), u(d), u(h), u(w), Arg::L(vd.n() as u64)]);
    vd.run("vc_metal_gather", vd.n(), &mut a)
}

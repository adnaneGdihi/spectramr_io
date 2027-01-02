//! `gfactor_noise` and `pi_residual_aliasing` of a volume on the device: the coil maps on `(z, y,
//! x)` (or the `coil_maps` input in float64), the SENSE solve of every aliased set of the `(D, H)`
//! plane, then the slice stage's noise and sum. The sets' member rows are uploaded from
//! [`AliasPlan::members`](crate::coils::alias::AliasPlan::members), so the CAIPI lattice has one
//! owner. A singular solve writes status code 1 for its sample.

use super::super::Vd;
use super::{launch, smooth};
use crate::backend::cuda::degrade::levels::{Levels, signal_levels};
use crate::backend::cuda::degrade::phys::Ph;
use crate::backend::cuda::degrade::sense::lobes;
use crate::backend::cuda::degrade::sense_solve::{Solve, arrays, solve};
use crate::backend::cuda::degrade::{BLOCK, Dev};
use crate::backend::cuda::runtime::common::{aligned, grid_checked, u};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::degrade::sense::Setup;
use crate::degrade::volume::contrast::sense::{GfactorPlan, ResidualPlan};
use crate::degrade::volume::fields::axis;

/// A member row past the plane (`volume_contrast.cu`'s `VC_PAST`).
const PAST: u32 = 1 << 31;

/// Byte offsets in the axis's region.
pub(super) struct Regions {
    lobes: usize,
    axes: usize,
    psi: usize,
    rows: usize,
    maps: usize,
    /// `|x|` keys and the levels (`gfactor`).
    keys: usize,
    levels: usize,
    /// g, or the residual `dm`.
    plane: usize,
    /// The `eps` uniforms, fields and peaks (`residual`).
    modes: usize,
    eps: usize,
    peak: usize,
    scr: usize,
    pub bytes: usize,
}

impl Regions {
    /// For `gfactor_noise` on `c` image channels.
    pub fn gfactor(s: &Setup, dims: [usize; 4], c: usize) -> Self {
        let n: usize = dims.iter().product();
        let levels = Levels::new(0, dims[0], dims[0] * c).bytes;
        Self::new(s, dims, Solve::Gfactor, [4 * c * n, levels, 4 * n, 0, 0, 0])
    }

    /// For `pi_residual_aliasing`, whose coils are the image's.
    pub fn residual(s: &Setup, dims: [usize; 4]) -> Self {
        let (n, bc) = (dims.iter().product::<usize>(), dims[0] * s.coils);
        let own = [0, 0, 8 * n, 64 * bc, 4 * s.coils * n, 4 * bc];
        Self::new(s, dims, Solve::Unfold, own)
    }

    fn new(s: &Setup, dims: [usize; 4], kind: Solve, own: [usize; 6]) -> Self {
        let [b, d, h, w] = dims;
        let (c, r, sets) = (s.coils, s.plan.size(), s.plan.sets());
        let mut at = 0usize;
        let mut take = |bytes: usize| {
            let o = at;
            at = at.saturating_add(aligned(bytes));
            o
        };
        let maps = match s.given() {
            Some((v, _)) => 16 * v.len(),
            None => 8 * b * c * d * h * w,
        };
        Regions {
            lobes: take(32 * b * c),
            axes: take(4 * (d + h + w)),
            psi: take(8 * c * c),
            rows: take(4 * sets * r),
            maps: take(maps),
            keys: take(own[0]),
            levels: take(own[1]),
            plane: take(own[2]),
            modes: take(own[3]),
            eps: take(own[4]),
            peak: take(own[5]),
            scr: take(arrays(kind, (c, r, b * sets * w))),
            bytes: at,
        }
    }
}

/// The axes `(z, y, x)` uploaded to the region's axis table.
fn upload_axes(dev: &Dev, at: u64, axes: &[Vec<f32>; 3]) -> Result<[u64; 3]> {
    dev.l.upload(at, &axes.concat())?;
    let y = at + 4 * axes[0].len() as u64;
    Ok([at, y, y + 4 * axes[1].len() as u64])
}

/// The maps, `Psi^-1` and member rows of `s` on the device: the solve kernels' first arguments
/// (`SETS_ARGS`).
fn sets(vd: &Vd, dev: &Dev, ph: &Ph, s: &Setup, g: &Regions) -> Result<Vec<Arg>> {
    let [b, _, d, h, w] = vd.shape;
    let (c, vol, maps) = (s.coils, d * h * w, ph.at(g.maps));
    let (dbl, mb) = match s.given() {
        Some((v, batch)) => {
            dev.l.upload(maps, v)?;
            (1, u32::from(batch != 1))
        }
        None => {
            dev.l.upload(ph.at(g.lobes), &lobes(s))?;
            let [z, y, x] = upload_axes(dev, ph.at(g.axes), s.drawn().1)?;
            let n = b * c * vol;
            let mut a = [
                Arg::P(ph.at(g.lobes)),
                Arg::P(z),
                Arg::P(y),
                Arg::P(x),
                Arg::P(maps),
                Arg::L(n as u64),
                u(d),
                u(h),
                u(w),
            ];
            launch(vd)?.run("vc_maps", grid_checked(n)?, BLOCK, &mut a)?;
            dev.run("sn_rss", b * vol, &mut [Arg::P(maps), u(b), u(c), u(vol)])?;
            (0, 1)
        }
    };
    let psi = match &s.psi_inv {
        Some(p) => {
            dev.l.upload(ph.at(g.psi), p)?;
            ph.at(g.psi)
        }
        None => 0,
    };
    let (r, n) = (s.plan.size(), s.plan.sets());
    if s.plan.rows() >= PAST as usize {
        return Err(Error::Unsupported(format!(
            "{} rows (D H) exceed the device solve's row table",
            s.plan.rows()
        )));
    }
    let rows: Vec<u32> = (0..n)
        .flat_map(|t| s.plan.members(t))
        .map(|m| m.at as u32 | if m.inside { 0 } else { PAST })
        .collect();
    dev.l.upload(ph.at(g.rows), &rows)?;
    Ok(vec![
        Arg::P(maps),
        Arg::U(dbl),
        Arg::U(mb),
        Arg::P(psi),
        Arg::P(ph.at(g.rows)),
        Arg::P(dev.status),
        Arg::L(vol as u64),
        u(c),
        u(w),
        u(r),
        u(n),
    ])
}

pub(super) fn gfactor(vd: &Vd, dev: &Dev, p: &GfactorPlan, (x, out): (u64, u64)) -> Result<()> {
    let [b, c, d, h, w] = vd.shape;
    let (s, vol) = (&p.setup, d * h * w);
    let ph = Ph::new(dev)?;
    let g = Regions::gfactor(s, [b, d, h, w], c);
    let (((seed, stride, re), (_, _, im)), r) = match p.draws {
        (Some(re), Some(im)) => ((re, im), s.plan.size()),
        _ => {
            return Err(Error::Value(
                "the device noise takes the stream's own draws".into(),
            ));
        }
    };
    let total = b * s.plan.sets() * w;
    let gmap = ph.at(g.plane);
    let mut a = sets(vd, dev, &ph, s, &g)?;
    a.extend([Arg::P(gmap), Arg::L(total as u64)]);
    let kernel = (Solve::Gfactor, "vc_gfactor");
    solve(&launch(vd)?, kernel, (s.coils, r, total), ph.at(g.scr), &a)?;
    let lv = Levels::new(dev.lay.extra + g.levels, b, b * c);
    signal_levels(dev, &lv, x, ph.at(g.keys), p.scale)?;
    let n = vd.n();
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        Arg::P(dev.at(lv.lam)),
        Arg::P(gmap),
        Arg::L(n as u64),
        Arg::L((c * vol) as u64),
        u(vol),
        Arg::F((r as f64 / 2.0).sqrt() as f32),
        Arg::L(seed),
        Arg::L(stride),
        Arg::L(re),
        Arg::L(im),
    ];
    dev.run("sn_noise", n, &mut a)
}

pub(super) fn residual(vd: &Vd, dev: &Dev, p: &ResidualPlan, (x, out): (u64, u64)) -> Result<()> {
    let [b, c, d, h, w] = vd.shape;
    let s = &p.setup;
    let ph = Ph::new(dev)?;
    let g = Regions::residual(s, [b, d, h, w]);
    let mut a = sets(vd, dev, &ph, s, &g)?;
    let &[Arg::P(maps), Arg::U(dbl), Arg::U(mb), ..] = a.as_slice() else {
        unreachable!("`sets` starts with the maps")
    };
    let (modes, eps) = (ph.at(g.modes), ph.at(g.eps));
    dev.l.upload(modes, &p.eps)?;
    // The maps have read their axes: the launches are ordered on the stream.
    let axes = upload_axes(dev, ph.at(g.axes), &[d, h, w].map(axis))?;
    smooth(vd, &ph, b * c, (modes, axes), (eps, ph.at(g.peak)))?;
    let (dm, total) = (ph.at(g.plane), b * s.plan.sets() * w);
    a.extend([
        Arg::P(eps),
        Arg::P(x),
        Arg::P(dm),
        Arg::F(p.amp),
        Arg::L(total as u64),
    ]);
    let kernel = (Solve::Unfold, "vc_unfold");
    solve(
        &launch(vd)?,
        kernel,
        (c, s.plan.size(), total),
        ph.at(g.scr),
        &a,
    )?;
    let n = vd.n();
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        Arg::P(maps),
        Arg::U(dbl),
        Arg::U(mb),
        Arg::P(dm),
        Arg::L(n as u64),
        u(c),
        u(d * h * w),
    ];
    dev.run("sn_piadd", n, &mut a)
}

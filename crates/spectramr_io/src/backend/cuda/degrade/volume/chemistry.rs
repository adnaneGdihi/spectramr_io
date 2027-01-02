//! The metal, chemical-shift, flow and gradient-hardware axes (`degrade::volume::chemistry`) on the
//! device, from the host's plan (`volume_chemistry.cu`):
//!
//! - `metal_artifact`: [`metal`]; `offres_blur_noncartesian`: the 2-D stage's batched NUFFT
//!   ([`offres_blur`]) over the slices, each under its own plane of the field;
//! - `chemical_shift_phase`, `flow_voids`: one pass of gains, the seeded field as
//!   `off_resonance_slice_shift`'s, its range by exact atomics (bitwise given the plan);
//! - `flow_ghosts`, `b0_drift`: a cuFFT pair around a line or readout factor, the centring shifts
//!   folded into the tables; `gradient_delay`: the 2-D stage's column pass on every slice;
//! - `gradwarp_residual`: one trilinear pull-back (bitwise given the plan).

use super::moves::seeded_field;
use super::{Regions, Vd, bits, complex_bits, kspace, metal, noise, vessel_bits};
use crate::backend::cuda::degrade::kline::delay_planes;
use crate::backend::cuda::degrade::offres_blur::{self, FieldPlanes, live_segments};
use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::plan::{self, Precision};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::Result;
use crate::degrade::volume::chemistry::ChemPlan;
use crate::degrade::volume::chemistry::gains::{FatField, FatPlan};
use crate::degrade::volume::chemistry::lines::readout_rates;
use crate::degrade::volume::chemistry::offres::{OffresField, OffresPlan};
use crate::degrade::volume::fields::axis;
use crate::degrade::volume::plan::Vessels;
use crate::kernels::math::axis::linspace_f32;

/// A seeded field's tables: its modes and the three axes.
fn modes(m: &[f32], dims: [usize; 3]) -> Vec<Vec<u32>> {
    let mut t = vec![bits(m)];
    t.extend(dims.map(|n| bits(&axis(n))));
    t
}

/// The `(D, H)` extents a line table is shifted over: a multislice stack has no kz.
fn encoded(volume: bool, d: usize, h: usize) -> [usize; 2] {
    [if volume { d } else { 1 }, h]
}

/// The plan's tables in upload order.
pub(super) fn tables(p: &ChemPlan, dims: [usize; 3], volume: bool) -> Vec<Vec<u32>> {
    let [d, h, w] = dims;
    let g = (1.0 / (if volume { d * h * w } else { h * w }) as f64) as f32;
    let enc = encoded(volume, d, h);
    match p {
        ChemPlan::Input | ChemPlan::Delay(_) => Vec::new(),
        ChemPlan::Metal(p) => metal::tables(p),
        ChemPlan::Fat(p) => match &p.field {
            FatField::Map(m) => vec![bits(m)],
            FatField::Seeded { modes: m, .. } => modes(m, dims),
        },
        ChemPlan::Voids(p) => vec![vessel_bits(&p.vessels)],
        ChemPlan::Ghosts(p) => {
            let lines = kspace::unshifted(&p.lines, enc, |m| m * g);
            vec![vessel_bits(&p.vessels), bits(&lines)]
        }
        ChemPlan::Drift(p) if p.readout => {
            let shift = kspace::unshifted(&p.shift, enc, |s| s);
            let rate = kspace::unshifted(&readout_rates(w), [1, w], |r| r);
            vec![bits(&shift), bits(&rate)]
        }
        ChemPlan::Drift(p) => {
            let lines = kspace::unshifted(&p.epi_factors(h), enc, |z| z * g);
            vec![complex_bits(&lines)]
        }
        ChemPlan::Residual(p) => {
            let lin = dims.map(|n| linspace_f32(-1.0, 1.0, n)).concat();
            vec![bits(&p.cs), bits(&p.axes.concat()), bits(&lin)]
        }
        ChemPlan::Offres(p) => match &p.field {
            OffresField::Map { values, .. } => vec![bits(values)],
            OffresField::Seeded(m) => modes(m, dims),
        },
    }
}

/// The blur's region for `p`.
fn blur_sizes(p: &OffresPlan, shape: [usize; 5], ordinal: i32) -> Result<offres_blur::Sizes> {
    let [b, c, d, h, w] = shape;
    let live = live_segments(&p.blur.read.times, p.blur.segments);
    offres_blur::sizes(ordinal, [b * c * d, h, w], &p.blur.n, live)
}

/// The workspace of `p`, taken from `take`.
pub(super) fn regions(
    p: &ChemPlan,
    shape: [usize; 5],
    (volume, ordinal): (bool, i32),
    r: &mut Regions,
    take: &mut dyn FnMut(usize) -> usize,
) -> Result<()> {
    let [b, c, d, h, w] = shape;
    let seeded = |r: &mut Regions, take: &mut dyn FnMut(usize) -> usize| {
        r.field = take(4 * b * d * h * w);
        r.peak = take(4 * b);
        r.part = take(8 * b);
    };
    match p {
        ChemPlan::Metal(p) => r.tmp = take(metal::bytes(p, shape)),
        ChemPlan::Fat(p) if matches!(p.field, FatField::Seeded { .. }) => seeded(r, take),
        ChemPlan::Ghosts(_) | ChemPlan::Drift(_) => {
            let (dims, batch) = noise::grid(shape, volume);
            let fft = plan::work_bytes_at(ordinal, &dims, batch, Precision::C64)?;
            r.fft = (take(fft), fft);
        }
        ChemPlan::Delay(_) => {
            r.tmp = take(8 * b * c * d * h * w);
            let fft = plan::work_bytes_at(ordinal, &[h], b * c * d * w, Precision::C64)?;
            r.fft = (take(fft), fft);
        }
        ChemPlan::Offres(p) => {
            if matches!(p.field, OffresField::Seeded(_)) {
                seeded(r, take);
            }
            r.tmp = take(blur_sizes(p, shape, ordinal)?.bytes);
        }
        _ => {}
    }
    Ok(())
}

pub(super) fn run(vd: &Vd, volume: bool, p: &ChemPlan, io: (u64, u64)) -> Result<()> {
    match p {
        ChemPlan::Input => {
            let bytes = vd.n() * if vd.real { 4 } else { 8 };
            vd.l.copy(io.1, io.0, bytes)
        }
        ChemPlan::Metal(p) => metal::run(vd, p, io),
        ChemPlan::Fat(p) => fat(vd, p, io),
        ChemPlan::Voids(p) => vessel(vd, &p.vessels, Some(p.lost), io),
        ChemPlan::Ghosts(p) => ghosts(vd, volume, &p.vessels, io),
        ChemPlan::Drift(p) => drift(vd, volume, p.readout, io),
        &ChemPlan::Delay(ramp) => delay(vd, ramp, io),
        ChemPlan::Residual(p) => {
            let [_, c, d, h, w] = vd.shape;
            let n = vd.n();
            let mut a = vec![Arg::P(io.0), Arg::P(io.1)];
            a.extend(vd.tabs.iter().map(|&t| Arg::P(t)));
            a.extend(p.px.map(Arg::F));
            a.extend([Arg::F(p.neg), u(c), u(d), u(h), u(w), Arg::L(n as u64)]);
            vd.run("vc_warp", n, &mut a)
        }
        ChemPlan::Offres(p) => offres(vd, p, io),
    }
}

/// `x |(1 - f) + f e^{iφ}|`: `f` the uploaded map, or the seeded field rescaled to `[0, ff]`.
fn fat(vd: &Vd, p: &FatPlan, (x, out): (u64, u64)) -> Result<()> {
    let [b, c, d, h, w] = vd.shape;
    let (n, vol, (cs, sn)) = (vd.n(), d * h * w, p.phase);
    let (field, maps, peak, range, ff) = match &p.field {
        FatField::Map(m) => (vd.tabs[0], m.len() / vol, 0, 0, 0.0),
        &FatField::Seeded { ff, .. } => {
            let (field, peak) = seeded_field(vd, 1)?;
            let range = vd.at(vd.r.part);
            vd.l.zero(range, 8 * b)?;
            let mut a = [
                Arg::P(field),
                Arg::L(vol as u64),
                Arg::L((b * vol) as u64),
                Arg::P(range),
            ];
            vd.run("vc_range", b * vol, &mut a)?;
            (field, b, peak, range, ff)
        }
    };
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        Arg::U(vd.real.into()),
        Arg::P(field),
        u(maps),
        Arg::P(peak),
        Arg::P(range),
        Arg::F(ff),
        Arg::F(cs),
        Arg::F(sn),
        u(c),
        Arg::L(vol as u64),
        Arg::L(n as u64),
    ];
    vd.run("vc_fat", n, &mut a)
}

/// `x V`, or `x (1 - V lost)`.
fn vessel(vd: &Vd, v: &Vessels, lost: Option<f32>, (x, out): (u64, u64)) -> Result<()> {
    let [_, c, d, h, w] = vd.shape;
    let n = vd.n();
    // The ghosts run on the lifted input, the voids on the input's own dtype.
    let real = vd.real && lost.is_some();
    let mut a = vec![Arg::P(x), Arg::P(out), Arg::U(real.into())];
    a.extend(super::vessel_args(vd.tabs[0], v));
    a.extend([Arg::U(lost.is_some().into()), Arg::F(lost.unwrap_or(0.0))]);
    a.extend([u(c), u(d), u(h), u(w), Arg::L(n as u64)]);
    vd.run("vc_vessel", n, &mut a)
}

/// The in-place cuFFT of `k` over the encoded axes and the readout.
fn fft(vd: &Vd, volume: bool, (src, dst): (u64, u64), inverse: bool) -> Result<()> {
    let (dims, batch) = noise::grid(vd.shape, volume);
    let work = (vd.at(vd.r.fft.0), vd.r.fft.1);
    plan::fftn(&vd.l, vd.ordinal, &dims, batch, (src, dst), work, inverse)
}

fn ghosts(vd: &Vd, volume: bool, v: &Vessels, (x, out): (u64, u64)) -> Result<()> {
    let [b, _, d, h, w] = vd.shape;
    vessel(vd, v, None, (x, out))?;
    fft(vd, volume, (out, out), false)?;
    let per_sample = (false, b > 1, false);
    kspace::mul(vd, (out, out), vd.tabs[1], (d * h, w), per_sample)?;
    fft(vd, volume, (out, out), true)?;
    let n = vd.n();
    let mut a = [Arg::P(x), Arg::P(out), Arg::L(n as u64)];
    vd.run("vc_add", n, &mut a)
}

fn drift(vd: &Vd, volume: bool, readout: bool, (x, out): (u64, u64)) -> Result<()> {
    let [_, _, d, h, w] = vd.shape;
    fft(vd, volume, (x, out), false)?;
    if readout {
        let n = vd.n();
        let grid = if volume { d * h * w } else { h * w };
        let mut a = [
            Arg::P(out),
            Arg::P(vd.tabs[0]),
            Arg::P(vd.tabs[1]),
            u(d * h),
            u(w),
            Arg::F((1.0 / grid as f64) as f32),
            Arg::L(n as u64),
        ];
        vd.run("vc_ramp", n, &mut a)?;
    } else {
        kspace::mul(vd, (out, out), vd.tabs[0], (d * h, w), (false, false, true))?;
    }
    fft(vd, volume, (out, out), true)
}

/// The 2-D stage's `gradient_delay` on the `B C D` planes.
fn delay(vd: &Vd, ramp: f32, (x, out): (u64, u64)) -> Result<()> {
    let [b, c, d, h, w] = vd.shape;
    let tmp = vd.at(vd.r.tmp);
    let work = (vd.at(vd.r.fft.0), vd.r.fft.1);
    let planes = [b * c * d, h, w];
    delay_planes((&vd.l, vd.ordinal), planes, ramp, (x, tmp, out), work)
}

fn offres(vd: &Vd, p: &OffresPlan, io: (u64, u64)) -> Result<()> {
    let [_, c, d, ..] = vd.shape;
    let (field, peak, maps) = match &p.field {
        OffresField::Map { maps, .. } => (vd.tabs[0], 0, *maps),
        OffresField::Seeded(_) => {
            let (field, peak) = seeded_field(vd, 1)?;
            (field, peak, 1)
        }
    };
    let planes = FieldPlanes {
        field,
        peak,
        per_peak: d,
        group: c * d,
        per: maps * d,
    };
    let z = blur_sizes(p, vd.shape, vd.ordinal)?;
    offres_blur::run(
        (&vd.l, vd.ordinal),
        &p.blur,
        &z,
        vd.at(vd.r.tmp),
        &planes,
        io,
    )
}

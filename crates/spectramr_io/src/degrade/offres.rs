//! D59 `offres_blur_noncartesian` (`catalogue/sequence_offres.py::offres_blur_volume` on a one-slice
//! volume, family iv), image space: the change off-resonance makes to the gridding reconstruction
//! of a golden-angle radial readout, `out = x + A0^H W (s_df - s_0) / g`. `s_df` is the owner's
//! `TimeSegmentedNUFFT` forward with `L = max(2, ceil(16 max_cycles θ) + 1)` segments: per segment
//! `l` the image times `exp(-i ω τ_l)` is gridded (`kernels::nufft::image_to_grid`) and read at the
//! samples its hat weight reaches (`interp_at`), the weights `relu(1 - |t - τ_l| / (Δτ + 1e-8))`
//! normalised by `sum + 1e-8` in the owner's float32 order, accumulated per sample in segment
//! order; `s_0` and `A0^H W` are the plain forward and the weighted adjoint of the one NUFFT. The
//! trajectory is `masks::traj::golden_angle_radial` (`ceil(π/2 max(H, W))` spokes of `max(H, W)`
//! samples by default), `t` the readout time with `t = 0` at the spoke centre, `W` the ramp DCF
//! (`masks::traj::ramp_dcf`), `g` the on-resonance point response at the centre (the same pair on
//! a centred impulse), `ω = 2π max_cycles θ / T_ro` times the unit-peak smooth field
//! (`smooth::smooth_field`, 4 modes, 1.5 cycles), one per sample, shared by the coils.
//!
//! Draw `rand`: 16 uniforms per sample (the owner's `per_sample_rand(B, 4, 4)` on the generator
//! `derive_axis_seed(seed, "offres_b0")`); natively the call's stream at that layout. The field is
//! drawn before the θ = 0 shortcut, as the owner draws it. Served options: `t_ro_ms`, `n_spokes`,
//! `samples_per_spoke`, `max_cycles`. The tensor inputs `b0_map_hz` (its own field, peak scaled
//! per map sample over its channels, one per coil when it has `C`; no draw) and `trajectory` with
//! `readout_times_s` (`T_ro` is their span) are [`super::offres_inputs`]'; as options they are
//! refused unless `None`. Equivalence: allclose; the tolerance is set on the change
//! `out - x` against the exact time-segmented operator (`native/README.md`, D59). A non-finite
//! pixel spreads through the NUFFT to the whole slice, as with the owner. Coils run in parallel,
//! each in the serial order, and threads left over take whole time segments (each on its own
//! grid, summed in segment order), so the output does not depend on the thread count. Peak
//! memory: the plan (`Plan::bytes`), the phase table `8 L' H W` over the `L' <= min(L, 3
//! samples_per_spoke)` segments a sample reaches, per coil thread two grids `8 (2H)(2W)` (its own
//! and the adjoint's) and three sample vectors `8 M`, per spare thread one more grid and the
//! segments' samples `8 M'`, and the segment indices.

use super::super::core::error::{Error, Result};
use super::super::core::meta::Meta;
use super::super::core::scoped_par::{threads_for, try_for_each_run};
use super::super::kernels::alloc;
use super::super::kernels::math::axis::linspace_f32;
use super::super::kernels::nufft::{adjoint_into, forward_into, image_to_grid, interp_at};
use super::draws::{Kind, Src};
use super::inputs::InputShapes;
use super::offres_inputs::{counts, readout, unit_map};
use super::offres_setup::{build_on, setup};
use super::op_read::retired_repr;
use super::smooth::smooth_field;
use super::{Applied, C32, Ctx};
use std::sync::Arc;

const MAX_CYCLES: f64 = 2.0;
const DEFAULT_T_RO_MS: f64 = 5.0;
/// More segments than this is refused (the owner would allocate them).
const MAX_SEGMENTS: f64 = 1_048_576.0;
const PI32: f32 = std::f32::consts::PI;

super::op::opts!(Complex OffresBlur = "offres_blur_noncartesian" by offres_blur {
    t_ro_ms: Option<Meta> = opt_raw(),
    b0_map_hz: Option<Meta> = opt_raw(),
    trajectory: Option<Meta> = opt_raw(),
    readout_times_s: Option<Meta> = opt_raw(),
    n_spokes: Option<Meta> = opt_raw(),
    samples_per_spoke: Option<Meta> = opt_raw(),
    max_cycles: f64 = opt(MAX_CYCLES),
});

/// The tensors are inputs; as options they are served only as `None`.
pub(crate) fn refuse_unserved(o: &OffresBlur) -> Result<()> {
    let tensors = [
        ("b0_map_hz", &o.b0_map_hz),
        ("trajectory", &o.trajectory),
        ("readout_times_s", &o.readout_times_s),
    ];
    for (name, given) in tensors {
        if !matches!(given, None | Some(Meta::None)) {
            return Err(Error::Value(format!(
                "offres_blur_noncartesian: {name} is a tensor input, not an option; pass it in \
                 inputs"
            )));
        }
    }
    Ok(())
}

/// `n_spokes` / `samples_per_spoke` as given (`None` when absent), as an integer.
pub(crate) fn count(name: &str, given: &Option<Meta>) -> Result<Option<i64>> {
    match given {
        None | Some(Meta::None) => Ok(None),
        Some(Meta::Int(v)) => Ok(Some(*v)),
        Some(Meta::Bool(b)) => Ok(Some(i64::from(*b))),
        Some(Meta::Float(v)) if v.fract() == 0.0 && v.abs() < 1e15 => Ok(Some(*v as i64)),
        Some(v) => Err(Error::Value(format!(
            "offres_blur_noncartesian: {name} must be an integer or None, got {}",
            retired_repr(v)
        ))),
    }
}

/// `T_ro` in seconds, as `_trajectory` checks `t_ro_ms`.
pub(crate) fn t_ro_s(given: &Option<Meta>) -> Result<f64> {
    let ms = match given {
        None | Some(Meta::None) => DEFAULT_T_RO_MS,
        Some(Meta::Float(v)) if *v > 0.0 => *v,
        Some(Meta::Int(v)) if *v > 0 => *v as f64,
        Some(v) => {
            return Err(Error::Value(format!(
                "t_ro_ms must be positive, got {}",
                retired_repr(v)
            )));
        }
    };
    Ok(ms * 1e-3)
}

/// The bins `τ` and, per segment, `(readout position, weight)` for the positions its hat weight
/// reaches, ascending.
pub(crate) fn segment_weights(times: &[f32], l: usize) -> (Vec<f32>, Vec<Vec<(usize, f32)>>) {
    let lo = times.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = times.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let tau = linspace_f32(lo, hi, l);
    let step = (tau[1] - tau[0]) + 1e-8f32;
    let mut by_seg = vec![Vec::new(); l];
    for (p, &t) in times.iter().enumerate() {
        // Only the bins within one step of t can weigh; every other weight is relu's 0.
        let near = (((t - lo) / step).floor() as i64).clamp(0, l as i64 - 1) as usize;
        let cand = near.saturating_sub(2)..(near + 3).min(l);
        let w: Vec<(usize, f32)> = cand
            .map(|s| (s, (1.0 - (t - tau[s]).abs() / step).max(0.0)))
            .collect();
        let sum: f32 = w.iter().map(|&(_, v)| v).sum::<f32>() + 1e-8f32;
        for (s, v) in w.into_iter().filter(|&(_, v)| v != 0.0) {
            by_seg[s].push((p, v / sum));
        }
    }
    (tau, by_seg)
}

/// `(max_cycles θ, L)` for θ != 0, checked after the draw (host and device).
pub(crate) fn offres_segments(
    max_cycles: f64,
    theta: f64,
    sps: usize,
    spokes: usize,
) -> Result<(f64, usize)> {
    let cycles = max_cycles * theta;
    let segs = (16.0 * cycles).ceil() + 1.0;
    if !segs.is_finite() || segs > MAX_SEGMENTS {
        return Err(Error::Value(format!(
            "offres_blur_noncartesian: max_cycles theta = {cycles} gives {segs} time segments, \
             not a served count"
        )));
    }
    if sps
        .checked_mul(spokes)
        .is_none_or(|m| m > u32::MAX as usize)
    {
        return Err(Error::Value(format!(
            "offres_blur_noncartesian: {spokes} spokes of {sps} samples overflow the trajectory"
        )));
    }
    Ok((cycles, (segs as usize).max(2)))
}

/// `sps * spokes` samples' trajectory, DCF, k-space values and segment indices (24 bytes each).
pub(crate) fn reserve_trajectory(sps: usize, spokes: usize) -> Result<()> {
    let opt = "samples_per_spoke x n_spokes";
    let m = alloc::elems(&[sps, spokes], "offres_blur_noncartesian", opt)?;
    alloc::reserve(m, 24, "offres_blur_noncartesian", opt)
}

/// The readout time of each position along a spoke, `t = 0` at the centre.
pub(crate) fn readout_times(sps: usize, t_ro: f64) -> Vec<f32> {
    let two_pi = (2.0 * std::f64::consts::PI) as f32;
    linspace_f32(-PI32, PI32, sps)
        .into_iter()
        .map(|v| v / two_pi * t_ro as f32)
        .collect()
}

/// The off-resonance pattern: the caller's unit map `(B, fields, H, W)`, or the seeded draw.
enum Field<'a> {
    Map(Vec<f32>),
    Seeded(Src<'a>),
}

pub(crate) fn offres_blur(o: &OffresBlur, ctx: &Ctx, buf: &mut [C32]) -> Result<Applied> {
    let [b, c, h, w] = ctx.shape;
    let n = counts(o, ctx.shape, &InputShapes::from(ctx.inputs))?;
    let read = readout(o, &n, ctx.inputs)?;
    let field = match unit_map(ctx.shape, n.fields, ctx.inputs)? {
        Some(v) => Field::Map(v),
        None => {
            let u = ctx.draw("rand", Kind::Uniform, b, 16)?;
            // The owner draws before its θ = 0 return; an unscoped call raises here at any θ.
            u.sample(0)?;
            Field::Seeded(u)
        }
    };
    if ctx.theta == 0.0 {
        return Ok(Applied::Identity);
    }
    // One row of readout positions per spoke; a given trajectory is one row.
    let (sps, spokes) = (n.table, n.samples / n.table);
    let (cycles, l) = offres_segments(o.max_cycles, ctx.theta, sps, spokes)?;
    reserve_trajectory(sps, spokes)?;
    let held = match &read.traj {
        None => setup(h, w, sps, n.spokes, ctx.threads)?,
        Some(traj) => Arc::new(build_on(h, w, traj, n.spokes, ctx.threads)?),
    };
    let (plan, dcf, gain) = (&held.plan, &held.dcf, held.gain);
    let (t_ro, fields) = (read.t_ro, n.fields);
    let (tau, by_seg) = segment_weights(&read.times, l);
    let idx: Vec<Vec<u32>> = by_seg
        .iter()
        .map(|seg| {
            (0..spokes)
                .flat_map(|s| seg.iter().map(move |&(p, _)| (s * sps + p) as u32))
                .collect()
        })
        .collect();
    let (m, hw, t) = (plan.samples(), h * w, ctx.threads);
    let zero = C32::new(0.0, 0.0);
    let scale = (2.0 * std::f64::consts::PI * (cycles / t_ro)) as f32;
    let kmax = idx.iter().map(Vec::len).max().unwrap_or(0);
    // A per-coil map gives each coil its own phase table; otherwise the coils share one.
    let cpf = c / fields;
    // Coils split evenly over the threads, each in serial order; spare threads go to the NUFFTs.
    let runs = cpf.div_ceil(cpf.div_ceil(t).max(1)).max(1);
    let inner = t / runs;
    let live: Vec<_> = by_seg
        .iter()
        .zip(&idx)
        .zip(&tau)
        .filter(|((_, ix), _)| !ix.is_empty())
        .collect();
    let mut phase = vec![zero; live.len() * hw];
    let tp = threads_for(size_of_val(phase.as_slice()), t);
    for f in 0..b * fields {
        let omega: Vec<f32> = match &field {
            Field::Map(v) => v[f * hw..][..hw].iter().map(|&v| scale * v).collect(),
            Field::Seeded(u) => smooth_field(&u.sample(f)?, 1.5, h, w, t)?
                .into_iter()
                .map(|v| scale * v)
                .collect(),
        };
        try_for_each_run(&mut phase, hw, tp, |first, run| -> Result<()> {
            for (rows, &(_, &tl)) in run.chunks_exact_mut(hw).zip(&live[first..]) {
                for (d, &om) in rows.iter_mut().zip(&omega) {
                    let (sn, cs) = (om * tl).sin_cos();
                    *d = C32::new(cs, -sn);
                }
            }
            Ok(())
        })?;
        let coils = &mut buf[f * cpf * hw..][..cpf * hw];
        try_for_each_run(coils, hw, runs, |_, run| -> Result<()> {
            let mut grid = vec![zero; plan.geo.grid_len()];
            let (mut tmp, mut rec) = (vec![zero; hw], vec![zero; hw]);
            let (mut acc, mut y0) = (vec![zero; m], vec![zero; m]);
            let mut kbin = vec![zero; kmax];
            // Spare threads take whole segments (one grid each); the sums stay in segment order.
            let mut bins: Vec<Vec<C32>> = if inner > 1 {
                live.iter()
                    .map(|((_, ix), _)| vec![zero; ix.len()])
                    .collect()
            } else {
                Vec::new()
            };
            for x in run.chunks_exact_mut(hw) {
                acc.fill(zero);
                if inner > 1 {
                    let xs: &[C32] = x;
                    try_for_each_run(&mut bins, 1, inner, |first, outs| -> Result<()> {
                        let (mut g, mut tp) = (vec![zero; plan.geo.grid_len()], vec![zero; hw]);
                        for (i, out) in (first..).zip(outs.iter_mut()) {
                            let ph = &phase[i * hw..][..hw];
                            for ((d, &v), &p) in tp.iter_mut().zip(xs).zip(ph) {
                                *d = v * p;
                            }
                            image_to_grid(plan, &tp, &mut g, 1)?;
                            interp_at(plan, &g, live[i].0.1, out, 1)?;
                        }
                        Ok(())
                    })?;
                }
                for (i, (&((seg, ix), _), ph)) in
                    live.iter().zip(phase.chunks_exact(hw)).enumerate()
                {
                    let out: &[C32] = if inner > 1 {
                        &bins[i]
                    } else {
                        for ((d, &v), &p) in tmp.iter_mut().zip(x.iter()).zip(ph) {
                            *d = v * p;
                        }
                        image_to_grid(plan, &tmp, &mut grid, 1)?;
                        let out = &mut kbin[..ix.len()];
                        interp_at(plan, &grid, ix, out, 1)?;
                        out
                    };
                    for ((&j, k), q) in ix.iter().zip(out.iter()).zip(0..) {
                        acc[j as usize] += *k * seg[q % seg.len()].1;
                    }
                }
                forward_into(plan, x, &mut y0, inner)?;
                acc.iter_mut().zip(&y0).for_each(|(a, z)| *a -= *z);
                adjoint_into(plan, &acc, Some(dcf.as_slice()), &mut rec, inner)?;
                x.iter_mut().zip(&rec).for_each(|(v, r)| *v += *r / gain);
            }
            Ok(())
        })?;
    }
    Ok(Applied::Computed)
}

#[cfg(test)]
#[path = "tests_offres.rs"]
mod tests;
#[cfg(test)]
#[path = "tests_offres_par.rs"]
mod tests_par;

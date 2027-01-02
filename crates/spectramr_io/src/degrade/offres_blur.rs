//! The pass of D59 ([`super::offres`]) over image planes, given each plane's unit-peak
//! off-resonance field: the time-segmented forward minus the plain one, then the weighted adjoint,
//! `x += A0^H W (s_df - s_0) / g`. Planes that share a field share its phase table, so a slice's
//! coils, and a volume's coils at one slice ([`super::volume`]), are one group.

use super::super::core::error::Result;
use super::super::core::scoped_par::{threads_for, try_for_each_owned, try_for_each_run};
use super::super::kernels::nufft::{adjoint_into, forward_into, image_to_grid, interp_at};
use super::C32;
use super::offres::{offres_segments, reserve_trajectory, segment_weights};
use super::offres_inputs::{Counts, Readout};
use super::offres_setup::{build_on, setup};
use std::sync::Arc;

/// A call past its checks at θ != 0.
pub(crate) struct Blur {
    pub n: Counts,
    pub read: Readout,
    /// `max_cycles θ`.
    pub cycles: f64,
    /// The time segments `L`.
    pub segments: usize,
}

impl Blur {
    pub(crate) fn new(max_cycles: f64, theta: f64, n: Counts, read: Readout) -> Result<Self> {
        let (sps, spokes) = (n.table, n.samples / n.table);
        let (cycles, segments) = offres_segments(max_cycles, theta, sps, spokes)?;
        reserve_trajectory(sps, spokes)?;
        Ok(Self {
            n,
            read,
            cycles,
            segments,
        })
    }

    /// `ω` (rad/s) of a unit field.
    pub(crate) fn scale(&self) -> f32 {
        (2.0 * std::f64::consts::PI * (self.cycles / self.read.t_ro)) as f32
    }

    /// Blurs every plane of group `f` in place with the field `unit(f)`.
    pub(crate) fn run(
        &self,
        [h, w]: [usize; 2],
        groups: Vec<Vec<&mut [C32]>>,
        unit: impl Fn(usize) -> Result<Vec<f32>> + Sync,
        threads: usize,
    ) -> Result<()> {
        // One row of readout positions per spoke; a given trajectory is one row.
        let (n, read) = (&self.n, &self.read);
        let (sps, spokes, t) = (n.table, n.samples / n.table, threads);
        let held = match &read.traj {
            None => setup(h, w, sps, n.spokes, t)?,
            Some(traj) => Arc::new(build_on(h, w, traj, n.spokes, t)?),
        };
        let (plan, dcf, gain) = (&held.plan, &held.dcf, held.gain);
        let (tau, by_seg) = segment_weights(&read.times, self.segments);
        let idx: Vec<Vec<u32>> = by_seg
            .iter()
            .map(|seg| {
                (0..spokes)
                    .flat_map(|s| seg.iter().map(move |&(p, _)| (s * sps + p) as u32))
                    .collect()
            })
            .collect();
        let (m, hw) = (plan.samples(), h * w);
        let zero = C32::new(0.0, 0.0);
        let scale = self.scale();
        let kmax = idx.iter().map(Vec::len).max().unwrap_or(0);
        let live: Vec<_> = by_seg
            .iter()
            .zip(&idx)
            .zip(&tau)
            .filter(|((_, ix), _)| !ix.is_empty())
            .collect();
        let blur = |(f, mut planes): (usize, Vec<&mut [C32]>), t: usize| -> Result<()> {
            let mut phase = vec![zero; live.len() * hw];
            let tp = threads_for(size_of_val(phase.as_slice()), t);
            let omega: Vec<f32> = unit(f)?.into_iter().map(|v| scale * v).collect();
            try_for_each_run(&mut phase, hw, tp, |first, run| -> Result<()> {
                for (rows, &(_, &tl)) in run.chunks_exact_mut(hw).zip(&live[first..]) {
                    for (d, &om) in rows.iter_mut().zip(&omega) {
                        let (sn, cs) = (om * tl).sin_cos();
                        *d = C32::new(cs, -sn);
                    }
                }
                Ok(())
            })?;
            // Planes split evenly over the threads, each in serial order; spare threads go to the NUFFTs.
            let g = planes.len();
            let runs = g.div_ceil(g.div_ceil(t).max(1)).max(1);
            let inner = t / runs;
            try_for_each_run(&mut planes, 1, runs, |_, run| -> Result<()> {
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
                for x in run.iter_mut() {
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
            })
        };
        // Groups share the threads, each in serial order; spare threads go inside a group.
        let at_once = groups.len().clamp(1, t.max(1));
        let groups = groups.into_iter().enumerate().collect();
        try_for_each_owned(groups, at_once, |g| blur(g, t.max(1) / at_once))
    }
}

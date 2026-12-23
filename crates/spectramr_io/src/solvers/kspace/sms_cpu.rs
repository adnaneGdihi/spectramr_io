//! [`Ops`] of [`super::sms`] on host slices.

use super::sms::{NONE, Ops, Sms, Turned};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_run};
use crate::kernels::linalg::C64;
use crate::solvers::space::{C32, Lead, Space};
use crate::solvers::space_cpu::{CpuSpace, CpuVector, CpuWeights, same};
use std::ops::Range;

/// `exp(-2 pi i d m)` of every index along an axis of `n`, `m` counted from `n / 2`.
fn ramp(d: f32, n: usize) -> Vec<C32> {
    (0..n)
        .map(|k| {
            let turns = f64::from(d) * (k as f64 - (n / 2) as f64);
            let (s, c) = (-std::f64::consts::TAU * turns).sin_cos();
            C32::new(c as f32, s as f32)
        })
        .collect()
}

/// The phase of every point of an `(h, w)` plane, slice after slice.
fn phases(shifts: &CpuWeights, m: Sms, (h, w): (usize, usize)) -> Vec<C32> {
    let shifts = shifts.get();
    (shifts.iter())
        .flat_map(|&d| {
            let r = ramp(d, if m.along_w { w } else { h });
            (0..h * w).map(move |p| r[if m.along_w { p % w } else { p / w }])
        })
        .collect()
}

impl<'a> Ops for CpuSpace<'a> {
    fn slice_channels(
        &self,
        shifts: &CpuWeights,
        m: Sms,
        plane: (usize, usize),
        lead: usize,
        x: &CpuVector,
        out: &mut CpuVector,
    ) -> Result<()> {
        let hw = plane.0 * plane.1;
        let slice = m.coils * hw;
        let x = x.get();
        same("calibration", x.len(), lead * m.slices * slice)?;
        let phase = phases(shifts, m, plane);
        same("shifts", phase.len(), m.slices * hw)?;
        let out = out.get_mut()?;
        same("channels", out.len(), self.items() * (m.slices + 1) * slice)?;
        let t = threads_for(2 * std::mem::size_of_val(out), self.threads());
        try_for_each_run(out, hw, t, |first, run| {
            for (k, o) in run.chunks_mut(hw).enumerate() {
                let at = first + k;
                let (coil, set) = (at % m.coils, at / m.coils);
                let (item, channel) = (set / (m.slices + 1), set % (m.slices + 1));
                let source = |s: usize| {
                    let from = ((item % lead) * m.slices + s) * slice + coil * hw;
                    x[from..from + hw].iter().zip(&phase[s * hw..(s + 1) * hw])
                };
                if channel == 0 {
                    o.fill(C32::default());
                    for s in 0..m.slices {
                        o.iter_mut()
                            .zip(source(s))
                            .for_each(|(o, (v, p))| *o += v * p);
                    }
                } else {
                    o.iter_mut()
                        .zip(source(channel - 1))
                        .for_each(|(o, (v, p))| *o = v * p);
                }
            }
            Ok::<_, Error>(())
        })
    }

    fn unshift(
        &self,
        shifts: &CpuWeights,
        m: Sms,
        plane: (usize, usize),
        x: &mut CpuVector,
    ) -> Result<()> {
        let (h, w) = plane;
        same("shifts", shifts.get().len(), m.slices)?;
        // The phase of a row or a column alone, a few sines: it is called twice an iteration.
        let turns: Vec<Vec<C32>> = (shifts.get().iter())
            .map(|&d| ramp(-d, if m.along_w { w } else { h }))
            .collect();
        let x = x.get_mut()?;
        let t = threads_for(2 * std::mem::size_of_val(x), self.threads());
        try_for_each_run(x, h * w, t, |first, run| {
            for (k, o) in run.chunks_mut(h * w).enumerate() {
                let p = &turns[(first + k) / m.coils % m.slices];
                for (row, &q) in o.chunks_mut(w).zip(p.iter().cycle()) {
                    if m.along_w {
                        row.iter_mut().zip(p).for_each(|(o, p)| *o *= p);
                    } else {
                        row.iter_mut().for_each(|o| *o *= q);
                    }
                }
            }
            Ok::<_, Error>(())
        })
    }

    fn turned(
        &self,
        shifts: &[f32],
        m: Sms,
        (h, w): (usize, usize),
        (mask, lead): (&CpuWeights<'a>, Lead),
    ) -> Result<Turned<CpuWeights<'a>>> {
        same("shifts", shifts.len(), m.slices)?;
        same(
            "weights",
            mask.get().len(),
            lead.items * lead.frames * h * w,
        )?;
        let n = if m.along_w { w } else { h };
        let mut turns = Vec::with_capacity(m.slices * n);
        for &d in shifts {
            let mut r = ramp(d, n);
            r.rotate_left(n / 2);
            turns.extend(r);
        }
        let (weights, done) = CpuWeights::turned(mask.get(), (h, w), &turns, m.along_w);
        Ok(match done {
            0 => Turned::None,
            n if n == lead.items * lead.frames => Turned::All(weights),
            _ => Turned::Some(weights),
        })
    }

    fn like(&self, x: &CpuVector) -> Result<Self::Vector> {
        Ok(CpuVector::Own(vec![C32::default(); x.get().len()]))
    }

    fn roll_slices(
        &self,
        by: &Vec<u32>,
        m: Sms,
        (h, w): (usize, usize),
        x: &CpuVector,
        out: &mut CpuVector,
    ) -> Result<()> {
        let (hw, x, out) = (h * w, x.get(), out.get_mut()?);
        same("shifts", by.len(), m.slices)?;
        same("moved slices", out.len(), x.len())?;
        same("slices", x.len() % (m.slices * m.coils * hw), 0)?;
        let t = threads_for(2 * std::mem::size_of_val(out), self.threads());
        try_for_each_run(out, hw, t, |first, run| {
            for (k, o) in run.chunks_mut(hw).enumerate() {
                let q = first + k;
                let (x, d) = (&x[q * hw..][..hw], by[q / m.coils % m.slices] as usize);
                // Along h it moves the plane on by whole rows.
                let (line, d) = if m.along_w { (w, d) } else { (hw, d * w) };
                for (o, x) in o.chunks_mut(line).zip(x.chunks(line)) {
                    o[d..].copy_from_slice(&x[..line - d]);
                    o[..d].copy_from_slice(&x[line - d..]);
                }
            }
            Ok::<_, Error>(())
        })
    }

    fn assemble(
        &self,
        map: &Vec<u32>,
        (parts, n, from): (usize, usize, usize),
        items: Range<usize>,
        gram: &Vec<C64>,
        out: &mut Vec<C64>,
    ) -> Result<()> {
        same("assembly table", map.len(), parts * n)?;
        for item in items {
            let g = &gram[item * from * from..(item + 1) * from * from];
            let out = &mut out[item * n * n..(item + 1) * n * n];
            out.fill(C64::default());
            for m in map.chunks(n) {
                for (row, &i) in out.chunks_mut(n).zip(m) {
                    if i == NONE {
                        continue;
                    }
                    let g = &g[i as usize * from..][..from];
                    for (o, &j) in row.iter_mut().zip(m) {
                        if j != NONE {
                            *o += g[j as usize];
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn share(&self, x: &mut CpuVector) -> Result<()> {
        let x = x.get_mut()?;
        let n = (x.len() / self.items().max(1)).max(1);
        let (first, rest) = x.split_at_mut(n.min(x.len()));
        rest.chunks_mut(n).for_each(|c| c.copy_from_slice(first));
        Ok(())
    }

    fn pad(
        &self,
        planes: usize,
        (h, w): (usize, usize),
        (ph, pw): (usize, usize),
        (top, left): (usize, usize),
        x: &CpuVector,
        out: &mut CpuVector,
    ) -> Result<()> {
        let (x, out) = (x.get(), out.get_mut()?);
        let count = self.items() * planes;
        same("planes", x.len(), count * h * w)?;
        same("padded planes", out.len(), count * ph * pw)?;
        out.fill(C32::default());
        for p in 0..count {
            for i in 0..h {
                let (a, b) = (p * h * w + i * w, p * ph * pw + (top + i) * pw + left);
                out[b..b + w].copy_from_slice(&x[a..a + w]);
            }
        }
        Ok(())
    }
}

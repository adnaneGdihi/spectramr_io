//! [`Ops`] of [`super::sms`] on host slices.

use super::sms::{NONE, Ops, Sms};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_run};
use crate::kernels::linalg::C64;
use crate::solvers::space::{C32, Space};
use crate::solvers::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use std::ops::Range;

fn holds(what: &str, have: usize, need: usize) -> Result<()> {
    if have == need {
        return Ok(());
    }
    Err(Error::Value(format!(
        "{what} of {have} elements, need {need}"
    )))
}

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

impl Ops for CpuSpace<'_> {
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
        holds("calibration", x.len(), lead * m.slices * slice)?;
        let phase = phases(shifts, m, plane);
        holds("shifts", phase.len(), m.slices * hw)?;
        let out = out.get_mut()?;
        holds("channels", out.len(), self.items() * (m.slices + 1) * slice)?;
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
        let hw = plane.0 * plane.1;
        let phase = phases(shifts, m, plane);
        holds("shifts", phase.len(), m.slices * hw)?;
        let x = x.get_mut()?;
        let t = threads_for(2 * std::mem::size_of_val(x), self.threads());
        try_for_each_run(x, hw, t, |first, run| {
            for (k, o) in run.chunks_mut(hw).enumerate() {
                let s = (first + k) / m.coils % m.slices;
                let p = &phase[s * hw..(s + 1) * hw];
                o.iter_mut().zip(p).for_each(|(o, p)| *o *= p.conj());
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
        holds("assembly table", map.len(), parts * n)?;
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

    fn pad(
        &self,
        planes: usize,
        (h, w): (usize, usize),
        (ph, pw): (usize, usize),
        (top, left): (usize, usize),
        crop: bool,
        x: &CpuVector,
        out: &mut CpuVector,
    ) -> Result<()> {
        let (x, out) = (x.get(), out.get_mut()?);
        let (small, large) = (
            self.items() * planes * h * w,
            self.items() * planes * ph * pw,
        );
        holds("planes", x.len(), if crop { large } else { small })?;
        holds("padded planes", out.len(), if crop { small } else { large })?;
        if !crop {
            out.fill(C32::default());
        }
        for p in 0..self.items() * planes {
            for i in 0..h {
                let (a, b) = (p * h * w + i * w, p * ph * pw + (top + i) * pw + left);
                if crop {
                    out[a..a + w].copy_from_slice(&x[b..b + w]);
                } else {
                    out[b..b + w].copy_from_slice(&x[a..a + w]);
                }
            }
        }
        Ok(())
    }
}

//! The rows of an [`Lcm`] on the host: the broadened and shifted basis, the residual and the
//! normal equations at one point. `fit_lcm_model.cu` holds the same arithmetic.

use super::normal::{Normal, project, sums, time_normal, window_normal};
use super::{Lcm, LcmTable, STARTS, Window};
use crate::kernels::fft::FftReal;
use multiversion::multiversion;
use num_complex::Complex64 as C64;
use rustfft::{Fft, FftDirection};
use std::f64::consts::{PI, TAU};
use std::sync::Arc;

/// The DFT of a window, scaled by `sqrt(2 / m)`: over all `m` bins the squares of the real part
/// sum to those of the samples.
pub(super) struct Dft {
    plan: Option<Arc<dyn Fft<f64>>>,
    buf: Vec<C64>,
    scratch: Vec<C64>,
}

impl Dft {
    pub(super) fn new(job: &Lcm) -> Self {
        let plan = (job.window).map(|w| <f64 as FftReal>::plan(w.m, FftDirection::Forward));
        let scratch = plan.as_ref().map_or(0, |p| p.get_inplace_scratch_len());
        Dft {
            plan,
            buf: vec![C64::ZERO; job.window.map_or(0, |w| w.m)],
            scratch: vec![C64::ZERO; scratch],
        }
    }

    fn run(&mut self, wave: impl Iterator<Item = C64>) {
        self.buf.fill(C64::ZERO);
        self.buf.iter_mut().zip(wave).for_each(|(b, v)| *b = v);
        if let Some(p) = &self.plan {
            p.process_with_scratch(&mut self.buf, &mut self.scratch);
        }
    }

    fn bins(&self, w: &Window) -> impl Iterator<Item = C64> {
        let (m, scale) = (w.m as i64, (2.0 / w.m as f64).sqrt());
        (0..w.rows as i64).map(move |i| self.buf[(w.first + i).rem_euclid(m) as usize] * scale)
    }

    pub(super) fn window(&mut self, wave: &[C64], w: &Window) -> Vec<C64> {
        self.run(wave.iter().copied());
        self.bins(w).collect()
    }
}

/// Complex rows, the real parts apart from the imaginary ones.
#[derive(Default, Clone)]
pub(super) struct Split {
    pub(super) re: Vec<f64>,
    pub(super) im: Vec<f64>,
}

impl Split {
    fn sized(n: usize) -> Self {
        Split {
            re: vec![0.0; n],
            im: vec![0.0; n],
        }
    }

    fn set(&mut self, from: usize, values: impl Iterator<Item = C64>) {
        let (re, im) = (&mut self.re[from..], &mut self.im[from..]);
        for ((r, i), v) in re.iter_mut().zip(im).zip(values) {
            (*r, *i) = (v.re, v.im);
        }
    }
}

/// The workspace of one voxel's rows.
pub(super) struct Rows {
    dft: Dft,
    /// The samples at unit peak.
    pub(super) y: Vec<C64>,
    /// The rows of the data, and phased.
    data: Split,
    z: Split,
    /// The signals `(k, rows)`, and with a window those of `t` times them.
    u: Split,
    tu: Split,
    res: Split,
    /// Seconds of a row (time domain), ppm from the centre (window).
    axis: Vec<f64>,
    wave: Split,
}

/// Samples between restarts of a recurrence.
const BLOCK: usize = 32;

/// `out = b exp((2 pi i shift - pi width) t)` over `t = n dt`, `b` interleaved.
#[inline(always)]
fn turn(b: &[f64], (shift, width, dt): (f64, f64, f64), out: &mut Split) {
    let step = C64::from_polar((-PI * width * dt).exp(), TAU * shift * dt);
    let mut powers = [C64::ONE; BLOCK];
    for i in 1..BLOCK {
        powers[i] = powers[i - 1] * step;
    }
    let (pr, pi) = (powers.map(|p| p.re), powers.map(|p| p.im));
    let blocks = b.chunks(2 * BLOCK);
    let out = (out.re.chunks_mut(BLOCK)).zip(out.im.chunks_mut(BLOCK));
    for (at, (b, (re, im))) in blocks.zip(out).enumerate() {
        let t = dt * (at * BLOCK) as f64;
        let v = C64::from_polar((-PI * width * t).exp(), TAU * shift * t);
        let b = b.as_chunks::<2>().0;
        for (i, ((re, im), b)) in re.iter_mut().zip(im).zip(b).enumerate() {
            let (wr, wi) = (v.re * pr[i] - v.im * pi[i], v.re * pi[i] + v.im * pr[i]);
            *re = b[0] * wr - b[1] * wi;
            *im = b[0] * wi + b[1] * wr;
        }
    }
}

impl Rows {
    pub(super) fn new(job: &Lcm) -> Self {
        let (n, r) = (job.n, job.rows());
        let axis = match job.window {
            None => (0..r).map(|i| job.dt * (job.skip + i) as f64).collect(),
            Some(w) => (0..r)
                .map(|i| w.ppm * (i as f64 - 0.5 * (r - 1) as f64))
                .collect(),
        };
        let t = if job.window.is_some() { job.k * r } else { 0 };
        Rows {
            dft: Dft::new(job),
            y: vec![C64::ZERO; n],
            data: Split::sized(r),
            z: Split::sized(r),
            u: Split::sized(job.k * r),
            tu: Split::sized(t),
            res: Split::sized(r),
            axis,
            wave: Split::sized(n),
        }
    }

    /// Sets the rows of the data turned back by `shift` Hz.
    fn load(&mut self, job: &Lcm, shift: f64) {
        let turned = (self.y.iter().enumerate())
            .map(|(n, v)| v * C64::from_polar(1.0, -TAU * shift * job.dt * n as f64));
        match job.window {
            None => self.data.set(0, turned.skip(job.skip)),
            Some(w) => {
                self.dft.run(turned);
                self.data.set(0, self.dft.bins(&w));
            }
        }
    }

    /// The start: the shift and broadening whose complex linear fit leaves the least, and its
    /// coefficients under one phase. Leaves the rows of the data unturned and returns the energy a
    /// fit can explain.
    pub(super) fn start(&mut self, job: &Lcm, t: &LcmTable, x: &mut [f64]) -> f64 {
        let (k, c, r) = (job.k, job.columns(), job.rows());
        let size = 2 * c * (r + c);
        let mut best = (-1.0, 0.0, 0, vec![C64::ZERO; c]);
        for i in 0..job.shifts() {
            let shift = job.shift(i);
            self.load(job, shift);
            for start in 0..STARTS.len() {
                let v = &t.starts[start * size..][..2 * c * r];
                let q: Vec<C64> = v
                    .chunks(2 * r)
                    .map(|row| project(row, &self.data))
                    .collect();
                let score: f64 = q.iter().map(C64::norm_sqr).sum();
                if score > best.0 {
                    best = (score, shift, start, q);
                }
            }
        }
        let (_, shift, start, q) = best;
        let back = &t.starts[start * size + 2 * c * r..][..2 * c * c];
        let solved: Vec<C64> = (back.chunks(2 * c))
            .map(|row| {
                let row = row.as_chunks::<2>().0;
                row.iter()
                    .zip(&q)
                    .map(|(b, q)| C64::new(b[0], b[1]) * q)
                    .sum()
            })
            .collect();
        let phase = solved[..k].iter().sum::<C64>().arg();
        let turn = C64::from_polar(1.0, -phase);
        for m in 0..k {
            x[m] = (solved[m] * turn).re.max(0.0);
            x[k + m] = shift;
            x[2 * k + m] = STARTS[start] * job.widest;
        }
        x[3 * k] = phase;
        for j in 0..job.splines() {
            x[3 * k + 2 + j] = (solved[k + j] * turn).re;
        }
        self.load(job, 0.0);
        let energy = sums(r, |i| [self.data.re[i].powi(2) + self.data.im[i].powi(2)])[0];
        if job.window.is_some() {
            0.5 * energy
        } else {
            energy
        }
    }

    /// The residual and the normal equations at `x`, without the penalties.
    pub(super) fn assemble(&mut self, job: &Lcm, t: &LcmTable, x: &[f64], out: &mut Normal) {
        let (k, r, n) = (job.k, job.rows(), job.n);
        out.a.fill(0.0);
        for m in 0..k {
            let wave = &t.basis[2 * n * m..][..2 * n];
            broaden(wave, (x[k + m], x[2 * k + m], job.dt), &mut self.wave);
            let s = &self.wave;
            let Some(w) = job.window else {
                self.u.re[m * r..][..r].copy_from_slice(&s.re[job.skip..]);
                self.u.im[m * r..][..r].copy_from_slice(&s.im[job.skip..]);
                continue;
            };
            let wave = s.re.iter().zip(&s.im).map(|(re, im)| C64::new(*re, *im));
            self.dft.run(wave.clone());
            self.u.set(m * r, self.dft.bins(&w));
            self.dft
                .run(wave.enumerate().map(|(i, v)| v * (job.dt * i as f64)));
            self.tu.set(m * r, self.dft.bins(&w));
        }
        for i in 0..r {
            let slope = if job.window.is_some() {
                x[3 * k + 1] * self.axis[i]
            } else {
                0.0
            };
            let z = C64::new(self.data.re[i], self.data.im[i])
                * C64::from_polar(1.0, -x[3 * k] - slope);
            (self.z.re[i], self.z.im[i]) = (z.re, z.im);
        }
        match job.window {
            None => self.in_time(k, x, out),
            Some(_) => self.in_window(k, t.splines, x, out),
        }
    }

    fn in_time(&mut self, k: usize, x: &[f64], out: &mut Normal) {
        let Rows {
            u, z, res, axis, ..
        } = self;
        time_normal(k, x, (u, z, axis), res, out);
    }

    fn in_window(&mut self, k: usize, splines: &[f64], x: &[f64], out: &mut Normal) {
        let Rows {
            u,
            tu,
            z,
            res,
            axis,
            ..
        } = self;
        window_normal(k, x, (u, tu, z, axis, splines), res, out);
    }

    /// The curve of the fit in the unit of the data at unit peak: the signal over every sample, or
    /// the baseline over the bins of the `n`-point orthonormal spectrum, 0 outside the window.
    pub(super) fn curve(&mut self, job: &Lcm, t: &LcmTable, x: &[f64], out: &mut [C64]) {
        let (k, n) = (job.k, job.n);
        out.fill(C64::ZERO);
        let Some(w) = job.window else {
            let turn = C64::from_polar(1.0, x[3 * k]);
            for m in 0..k {
                let wave = &t.basis[2 * n * m..][..2 * n];
                broaden(wave, (x[k + m], x[2 * k + m], job.dt), &mut self.wave);
                for (i, o) in out.iter_mut().enumerate() {
                    *o += turn * x[m] * C64::new(self.wave.re[i], self.wave.im[i]);
                }
            }
            return;
        };
        let scale = (w.m as f64 / (2 * n) as f64).sqrt();
        for (i, o) in out.iter_mut().enumerate() {
            let bin = (i as f64 - (n / 2) as f64) * w.m as f64 / n as f64 - w.first as f64;
            let at = bin / (w.rows - 1) as f64;
            if (0.0..=1.0).contains(&at) {
                let s = super::table::spline(w.splines, at);
                let beta = &x[3 * k + 2 + s[0] as usize..][..4];
                o.re = scale * beta.iter().zip(&s[1..]).map(|(b, v)| b * v).sum::<f64>();
            }
        }
    }
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn broaden(b: &[f64], at: (f64, f64, f64), out: &mut Split) {
    turn(b, at, out);
}

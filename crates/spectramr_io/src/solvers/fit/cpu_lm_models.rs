//! The models of [`super::cpu_lm`]; `fit_lm.cu` holds the same rows.

use super::super::space::C32;
use super::cpu_lm::{Carry, Model, Theta, wide};
use super::jobs::{MAX_E, MAX_LM, MAX_P};
use std::f64::consts::TAU;

/// `s(t) = c exp((-r2 + i 2 pi f) t)`, the rows alternating real and imaginary.
#[derive(Clone, Copy)]
pub struct R2StarB0<'a> {
    pub t: &'a [f64],
    /// Of `f`, cycles/ms; 0 when the echo times have none that the search needs.
    pub period: f64,
    /// Of `f`, the aliases of unequal echo spacings.
    pub shifts: &'a [f64],
}

impl R2StarB0<'_> {
    /// `c` by least squares for given `r2` and `f`.
    fn amplitude(&self, z: &[f64], r2: f64, f: f64) -> (f64, f64) {
        let (mut cr, mut ci, mut power) = (0.0, 0.0, 0.0);
        for (e, &te) in self.t.iter().enumerate() {
            let (r, i, a) = (z[2 * e], z[2 * e + 1], (-r2 * te).exp());
            let (sin, cos) = (TAU * f * te).sin_cos();
            cr += a * (r * cos + i * sin);
            ci += a * (i * cos - r * sin);
            power += a * a;
        }
        (cr / power, ci / power)
    }

    /// `f` from the phase steps of the closest echoes plus `shift`, unwrapped outwards over the
    /// others; `r2` from the weighted log-linear fit of the magnitude; `c` by least squares.
    fn start_from(&self, z: &[f64], shift: f64, theta: &mut Theta) -> bool {
        let t = self.t;
        let at = |e: usize| (z[2 * e], z[2 * e + 1]);
        let step = (1..t.len()).fold(f64::INFINITY, |m, e| m.min(t[e] - t[e - 1]));
        let (mut re, mut im) = (0.0, 0.0);
        for e in 1..t.len() {
            if t[e] - t[e - 1] <= step * 1.001 {
                let ((ar, ai), (br, bi)) = (at(e - 1), at(e));
                re += br * ar + bi * ai;
                im += bi * ar - br * ai;
            }
        }
        let mut f = im.atan2(re) / (TAU * step) + shift;
        let (r0, i0) = at(0);
        let (mut num, mut den) = (0.0, 0.0);
        for e in 1..t.len() {
            let ((r, i), gap) = (at(e), t[e] - t[0]);
            let (x, y) = (r * r0 + i * i0, i * r0 - r * i0);
            let (sin, cos) = (-TAU * f * gap).sin_cos();
            let left = (x * sin + y * cos).atan2(x * cos - y * sin);
            let w = (r * r + i * i) * (r0 * r0 + i0 * i0);
            num += w * gap * left;
            den += w * gap * gap;
            if den > 0.0 {
                f += num / (TAU * den);
                // What was explained is removed from the next echo's residual.
                num = 0.0;
            }
        }
        let mut n = [0.0; 5];
        for (e, &te) in t.iter().enumerate() {
            let (r, i) = at(e);
            let w = r * r + i * i;
            if w > 0.0 {
                let y = 0.5 * w.ln();
                for (n, v) in n
                    .iter_mut()
                    .zip([w, w * te, w * te * te, w * y, w * y * te])
                {
                    *n += v;
                }
            }
        }
        let det = n[0] * n[2] - n[1] * n[1];
        let fitted = det > 1e-12 * n[0] * n[2];
        let r2 = if fitted {
            (n[1] * n[3] - n[0] * n[4]) / det
        } else {
            0.0
        };
        let (cr, ci) = self.amplitude(z, r2, f);
        *theta = wide([cr, ci, r2, f]);
        if !theta.iter().all(|v| v.is_finite()) {
            *theta = [0.0; MAX_LM];
            return false;
        }
        fitted
    }
}

impl Model for R2StarB0<'_> {
    const P: usize = 4;
    const R: usize = 2;

    fn rows(&self) -> usize {
        2 * self.t.len()
    }

    fn data<F: Fn(usize) -> C32>(&self, sample: F, z: &mut [f64]) {
        for (e, pair) in z.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let v = sample(e);
            (pair[0], pair[1]) = (f64::from(v.re), f64::from(v.im));
        }
    }

    fn start(&mut self, z: &[f64], theta: &mut Theta) -> bool {
        self.start_from(z, 0.0, theta)
    }

    #[inline(always)]
    fn sample(&self, th: &Theta, k: usize, _: &mut Carry, jac: &mut [Theta; 2]) -> [f64; 2] {
        let t = self.t[k];
        let a = (-th[2] * t).exp();
        let (sin, cos) = (TAU * th[3] * t).sin_cos();
        let (br, bi) = (a * cos, a * sin);
        let (sr, si) = (th[0] * br - th[1] * bi, th[0] * bi + th[1] * br);
        jac[0] = wide([br, -bi, -t * sr, TAU * t * -si]);
        jac[1] = wide([bi, br, -t * si, TAU * t * sr]);
        [sr, si]
    }

    fn aliases(&self) -> usize {
        self.shifts.len()
    }

    fn alias(&self, z: &[f64], i: usize) -> Theta {
        let mut theta = [0.0; MAX_LM];
        self.start_from(z, self.shifts[i], &mut theta);
        theta
    }

    /// Frequencies within a tenth of a cycle over the echoes, modulo the period.
    fn same(&self, a: &Theta, b: &Theta) -> bool {
        let mut d = a[3] - b[3];
        if self.period > 0.0 {
            d -= self.period * (d / self.period).round();
        }
        d.abs() * (self.t[self.t.len() - 1] - self.t[0]) <= 0.1
    }

    /// `f` into `(-period / 2, period / 2]`, `c` turned to leave the echoes as they were.
    fn canonical(&self, th: &mut Theta) {
        if self.shifts.is_empty() || self.period <= 0.0 {
            return;
        }
        let f = th[3] - self.period * (th[3] / self.period).round();
        let (sin, cos) = (TAU * (th[3] - f) * self.t[0]).sin_cos();
        (th[0], th[1]) = (th[0] * cos - th[1] * sin, th[0] * sin + th[1] * cos);
        th[3] = f;
    }

    /// `r2` (1/ms), `f` (Hz), `|c|`, `angle c` (rad).
    fn maps(&self, th: &Theta, scale: f64, maps: &mut Theta) {
        let size = th[0].hypot(th[1]);
        *maps = wide([th[2], 1e3 * th[3], scale * size, th[1].atan2(th[0])]);
    }

    fn variances(&self, th: &Theta, cov: &[[f64; MAX_P]; MAX_LM], scale: f64, var: &mut Theta) {
        let size = th[0].hypot(th[1]);
        let (u, v) = (th[0] / size, th[1] / size);
        let along =
            |x: f64, y: f64| x * x * cov[0][0] + 2.0 * x * y * cov[1][0] + y * y * cov[1][1];
        *var = wide([
            cov[2][2],
            1e6 * cov[3][3],
            scale * scale * along(u, v),
            along(-v, u) / (size * size),
        ]);
    }
}

/// `s(a) = A sin a' / (1 - E cos a')`, `E = exp(-TR r1)`, `a' = b1 a`, `A = m0 (1 - E)`.
#[derive(Clone, Copy)]
pub struct Vfa<'a> {
    /// ms.
    tr: f64,
    /// rad.
    angles: &'a [f64],
    /// The transmit ratio of the voxel, and the sine and cosine of each angle it gives.
    b1: f64,
    sin: [f64; MAX_E],
    cos: [f64; MAX_E],
}

impl<'a> Vfa<'a> {
    pub fn new(tr: f64, angles: &'a [f64]) -> Self {
        Self {
            tr,
            angles,
            b1: 1.0,
            sin: [0.0; MAX_E],
            cos: [0.0; MAX_E],
        }
    }
}

impl Model for Vfa<'_> {
    const P: usize = 2;
    const R: usize = 1;

    fn rows(&self) -> usize {
        self.angles.len()
    }

    fn data<F: Fn(usize) -> C32>(&self, sample: F, z: &mut [f64]) {
        for (e, z) in z.iter_mut().enumerate() {
            let v = sample(e);
            *z = f64::from(v.re).hypot(f64::from(v.im));
        }
    }

    /// `r1` may be slightly below 0, but not as far as the pole `E cos a = 1` of the least angle.
    fn bounds(&self, lo: &mut Theta) {
        let least = self.angles.iter().fold(f64::INFINITY, |m, &a| m.min(a));
        lo[1] = lo[1].max(0.5 * (self.b1 * least).cos().max(1e-300).ln() / self.tr);
    }

    /// DESPOT1: `s / sin a = E s / tan a + A`, a straight line.
    fn at_voxel(&mut self, b1: f64) {
        self.b1 = b1;
        for (k, &a) in self.angles.iter().enumerate() {
            (self.sin[k], self.cos[k]) = (b1 * a).sin_cos();
        }
    }

    fn start(&mut self, z: &[f64], theta: &mut Theta) -> bool {
        let mut n = [0.0; 5];
        for ((&s, &sin), &cos) in z.iter().zip(&self.sin).zip(&self.cos) {
            let (x, y) = (s * cos / sin, s / sin);
            for (n, v) in n.iter_mut().zip([1.0, x, x * x, y, x * y]) {
                *n += v;
            }
        }
        let det = n[0] * n[2] - n[1] * n[1];
        let e1 = (n[0] * n[4] - n[1] * n[3]) / det;
        let amplitude = (n[3] - e1 * n[1]) / n[0];
        let good = det > 1e-12 * n[0] * n[2] && e1 > 0.0 && amplitude > 0.0;
        *theta = [0.0; MAX_LM];
        if good {
            theta[0] = amplitude;
            theta[1] = -e1.ln() / self.tr;
        } else {
            // T1 = 1 s and the amplitude that fits it.
            theta[1] = 1e-3;
            let (mut top, mut bottom) = (0.0, 0.0);
            for (m, &s) in z.iter().enumerate() {
                let unit = self.sample(
                    &wide([1.0, theta[1], 0.0, 0.0]),
                    m,
                    &mut Carry::default(),
                    &mut [[0.0; MAX_LM]; 2],
                )[0];
                top += unit * s;
                bottom += unit * unit;
            }
            theta[0] = if bottom > 0.0 { top / bottom } else { 1.0 };
        }
        good
    }

    #[inline(always)]
    fn sample(&self, th: &Theta, k: usize, _: &mut Carry, jac: &mut [Theta; 2]) -> [f64; 2] {
        let e = (-self.tr * th[1]).exp();
        let (sin, cos) = (self.sin[k], self.cos[k]);
        let below = 1.0 - e * cos;
        let unit = sin / below;
        let value = th[0] * unit;
        jac[0] = wide([unit, -self.tr * e * value * cos / below, 0.0, 0.0]);
        [value, 0.0]
    }

    /// `t1` (ms), `m0`, `r1` (1/ms); `t1` and `m0` are infinite where `r1 <= 0`.
    fn maps(&self, th: &Theta, scale: f64, maps: &mut Theta) {
        let (t1, m0) = match th[1] > 0.0 {
            true => (1.0 / th[1], scale * th[0] / -(-self.tr * th[1]).exp_m1()),
            false => (f64::INFINITY, f64::INFINITY),
        };
        *maps = wide([t1, m0, th[1], 0.0]);
    }

    fn variances(&self, th: &Theta, cov: &[[f64; MAX_P]; MAX_LM], scale: f64, var: &mut Theta) {
        let below = -(-self.tr * th[1]).exp_m1();
        let (da, dr) = (
            1.0 / below,
            -th[0] * self.tr * (-self.tr * th[1]).exp() / (below * below),
        );
        let m0 = da * da * cov[0][0] + 2.0 * da * dr * cov[1][0] + dr * dr * cov[1][1];
        let beyond = |v: f64| if th[1] > 0.0 { v } else { f64::INFINITY };
        *var = wide([
            beyond(cov[1][1] / th[1].powi(4)),
            beyond(scale * scale * m0),
            cov[1][1],
            0.0,
        ]);
    }
}

//! The models of [`super::cpu_lm`]; `fit_lm.cu` holds the same rows.

use super::super::space::C32;
use super::cpu_lm::{Model, Theta};
use super::jobs::{MAX_LM, MAX_P};
use std::f64::consts::TAU;

/// `s(t) = c exp((-r2 + i 2 pi f) t)`, the rows alternating real and imaginary.
pub struct R2StarB0<'a> {
    pub t: &'a [f64],
}

impl Model for R2StarB0<'_> {
    const P: usize = 4;

    fn rows(&self) -> usize {
        2 * self.t.len()
    }

    fn data<F: Fn(usize) -> C32>(&self, sample: F, z: &mut [f64]) {
        for (e, pair) in z.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let v = sample(e);
            (pair[0], pair[1]) = (f64::from(v.re), f64::from(v.im));
        }
    }

    /// `f` from the phase steps of the closest echoes, unwrapped outwards over the others; `r2`
    /// from the weighted log-linear fit of the magnitude; `c` by least squares.
    fn start(&self, z: &[f64], _: f64, theta: &mut Theta) -> bool {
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
        let mut f = im.atan2(re) / (TAU * step);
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
        let (mut cr, mut ci, mut power) = (0.0, 0.0, 0.0);
        for (e, &te) in t.iter().enumerate() {
            let ((r, i), a) = (at(e), (-r2 * te).exp());
            let (sin, cos) = (TAU * f * te).sin_cos();
            cr += a * (r * cos + i * sin);
            ci += a * (i * cos - r * sin);
            power += a * a;
        }
        *theta = [cr / power, ci / power, r2, f];
        if !theta.iter().all(|v| v.is_finite()) {
            *theta = [0.0; MAX_LM];
            return false;
        }
        fitted
    }

    #[inline(always)]
    fn row(&self, th: &Theta, m: usize, _: f64, jac: &mut Theta) -> f64 {
        let t = self.t[m / 2];
        let a = (-th[2] * t).exp();
        let (sin, cos) = (TAU * th[3] * t).sin_cos();
        let (br, bi) = (a * cos, a * sin);
        let (sr, si) = (th[0] * br - th[1] * bi, th[0] * bi + th[1] * br);
        let (value, other, d0, d1) = match m % 2 {
            0 => (sr, -si, br, -bi),
            _ => (si, sr, bi, br),
        };
        *jac = [d0, d1, -t * value, TAU * t * other];
        value
    }

    /// `r2` (1/ms), `f` (Hz), `|c|`, `angle c` (rad).
    fn finish(
        &self,
        th: &Theta,
        cov: &[[f64; MAX_P]; MAX_LM],
        scale: f64,
        maps: &mut Theta,
        var: &mut Theta,
    ) {
        let size = th[0].hypot(th[1]);
        let (u, v) = (th[0] / size, th[1] / size);
        let along =
            |x: f64, y: f64| x * x * cov[0][0] + 2.0 * x * y * cov[1][0] + y * y * cov[1][1];
        *maps = [th[2], 1e3 * th[3], scale * size, th[1].atan2(th[0])];
        *var = [
            cov[2][2],
            1e6 * cov[3][3],
            scale * scale * along(u, v),
            along(-v, u) / (size * size),
        ];
    }
}

/// `s(a) = m0 sin a' (1 - E) / (1 - E cos a')`, `E = exp(-TR r1)`, `a' = b1 a`.
pub struct Vfa<'a> {
    /// ms.
    pub tr: f64,
    /// rad.
    pub angles: &'a [f64],
}

impl Model for Vfa<'_> {
    const P: usize = 2;

    fn rows(&self) -> usize {
        self.angles.len()
    }

    fn data<F: Fn(usize) -> C32>(&self, sample: F, z: &mut [f64]) {
        for (e, z) in z.iter_mut().enumerate() {
            let v = sample(e);
            *z = f64::from(v.re).hypot(f64::from(v.im));
        }
    }

    /// DESPOT1: `s / sin a = E s / tan a + m0 (1 - E)`, a straight line.
    fn start(&self, z: &[f64], b1: f64, theta: &mut Theta) -> bool {
        let mut n = [0.0; 5];
        for (&s, &a) in z.iter().zip(self.angles) {
            let (sin, cos) = (b1 * a).sin_cos();
            let (x, y) = (s * cos / sin, s / sin);
            for (n, v) in n.iter_mut().zip([1.0, x, x * x, y, x * y]) {
                *n += v;
            }
        }
        let det = n[0] * n[2] - n[1] * n[1];
        let e1 = (n[0] * n[4] - n[1] * n[3]) / det;
        let m0 = (n[3] - e1 * n[1]) / n[0] / (1.0 - e1);
        let good = det > 1e-12 * n[0] * n[2] && e1 > 0.0 && e1 < 1.0 && m0 > 0.0;
        *theta = [0.0; MAX_LM];
        if good {
            theta[0] = m0;
            theta[1] = -e1.ln() / self.tr;
        } else {
            // T1 = 1 s and the amplitude that fits it.
            theta[1] = 1e-3;
            let (mut top, mut bottom) = (0.0, 0.0);
            for (m, &s) in z.iter().enumerate() {
                let unit = self.row(&[1.0, theta[1], 0.0, 0.0], m, b1, &mut [0.0; MAX_LM]);
                top += unit * s;
                bottom += unit * unit;
            }
            theta[0] = if bottom > 0.0 { top / bottom } else { 1.0 };
        }
        good
    }

    #[inline(always)]
    fn row(&self, th: &Theta, m: usize, b1: f64, jac: &mut Theta) -> f64 {
        let e = (-self.tr * th[1]).exp();
        let (sin, cos) = (b1 * self.angles[m]).sin_cos();
        let below = 1.0 - e * cos;
        let unit = sin * (1.0 - e) / below;
        let slope = th[0] * sin * (cos - 1.0) / (below * below);
        *jac = [unit, slope * -self.tr * e, 0.0, 0.0];
        th[0] * unit
    }

    /// `t1` (ms), `m0`.
    fn finish(
        &self,
        th: &Theta,
        cov: &[[f64; MAX_P]; MAX_LM],
        scale: f64,
        maps: &mut Theta,
        var: &mut Theta,
    ) {
        *maps = [1.0 / th[1], scale * th[0], 0.0, 0.0];
        *var = [
            cov[1][1] / th[1].powi(4),
            scale * scale * cov[0][0],
            0.0,
            0.0,
        ];
    }
}

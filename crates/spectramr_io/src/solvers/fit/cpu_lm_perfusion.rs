//! The diffusion and perfusion rows of the Levenberg-Marquardt engine; `fit_lm_perfusion.cu`
//! holds the same arithmetic.

use super::super::space::C32;
use super::cpu::{PIVOT, factor, substitute};
use super::cpu_lm::{Carry, Model, Theta};
use super::jobs::{GAMMA_STARTS, MAX_LM, MAX_P};

/// Grid points and golden steps of the search for `d_star`.
const GRID: usize = 48;
const GOLDEN: usize = 24;

fn magnitudes<F: Fn(usize) -> C32>(sample: F, z: &mut [f64]) {
    for (e, z) in z.iter_mut().enumerate() {
        let v = sample(e);
        *z = f64::from(v.re).hypot(f64::from(v.im));
    }
}

/// Concentrations are real and may be negative from noise.
fn reals<F: Fn(usize) -> C32>(sample: F, z: &mut [f64]) {
    for (e, z) in z.iter_mut().enumerate() {
        *z = f64::from(sample(e).re);
    }
}

#[derive(Clone, Copy)]
pub struct Ivim<'a> {
    split: f64,
    d_star: (f64, f64),
    b: &'a [f64],
}

impl<'a> Ivim<'a> {
    pub fn new(consts: &'a [f64]) -> Self {
        Self {
            split: consts[0],
            d_star: (consts[1], consts[2]),
            b: &consts[3..],
        }
    }

    /// The residual, `s0 f` and `s0 (1 - f)` of the linear fit with both rates fixed.
    fn amplitudes(&self, z: &[f64], d: f64, d_star: f64) -> (f64, f64, f64) {
        let mut n = [0.0; 6];
        for (&s, &b) in z.iter().zip(self.b) {
            let (u, v) = ((-b * d_star).exp(), (-b * d).exp());
            for (n, x) in n.iter_mut().zip([u * u, u * v, v * v, u * s, v * s, s * s]) {
                *n += x;
            }
        }
        let [uu, uv, vv, us, vs, ss] = n;
        let det = uu * vv - uv * uv;
        if det <= 1e-12 * uu * vv {
            return (f64::INFINITY, 0.0, 0.0);
        }
        let (p, q) = ((vv * us - uv * vs) / det, (uu * vs - uv * us) / det);
        (ss - p * us - q * vs, p, q)
    }
}

impl Model for Ivim<'_> {
    const P: usize = 4;
    const R: usize = 1;

    fn rows(&self) -> usize {
        self.b.len()
    }

    fn data<F: Fn(usize) -> C32>(&self, sample: F, z: &mut [f64]) {
        magnitudes(sample, z)
    }

    /// Segmented: `d` from the line through `ln s` above the split, then `d_star` by a grid and
    /// golden sections with `s0` and `f` linear.
    fn start(&mut self, z: &[f64], theta: &mut Theta) -> bool {
        let mut n = [0.0; 5];
        for (&s, &b) in z.iter().zip(self.b) {
            if b >= self.split && s > 0.0 {
                let (w, y) = (s * s, s.ln());
                for (n, x) in n.iter_mut().zip([w, w * b, w * b * b, w * y, w * y * b]) {
                    *n += x;
                }
            }
        }
        let det = n[0] * n[2] - n[1] * n[1];
        let fitted = det > 1e-12 * n[0] * n[2];
        let d = match fitted {
            true => ((n[1] * n[3] - n[0] * n[4]) / det).max(0.0),
            false => 1e-3,
        };
        let (lo, hi) = (self.d_star.0.ln(), self.d_star.1.ln());
        let step = (hi - lo) / (GRID - 1) as f64;
        let cost = |x: f64| self.amplitudes(z, d, x.exp()).0;
        let mut best = (f64::INFINITY, lo);
        for i in 0..GRID {
            let x = lo + step * i as f64;
            let c = cost(x);
            if c < best.0 {
                best = (c, x);
            }
        }
        const RATIO: f64 = 0.618_033_988_749_894_9;
        let (mut a, mut b) = ((best.1 - step).max(lo), (best.1 + step).min(hi));
        for _ in 0..GOLDEN {
            let (x1, x2) = (b - RATIO * (b - a), a + RATIO * (b - a));
            if cost(x1) < cost(x2) {
                b = x2;
            } else {
                a = x1;
            }
        }
        let d_star = (0.5 * (a + b)).exp();
        let (_, p, q) = self.amplitudes(z, d, d_star);
        let good = fitted && p + q > 0.0;
        *theta = match good {
            true => [p + q, p / (p + q), d, d_star],
            false => [1.0, 0.1, d, d_star],
        };
        good
    }

    #[inline(always)]
    fn sample(&self, th: &Theta, k: usize, _: &mut Carry, jac: &mut [Theta; 2]) -> [f64; 2] {
        let b = self.b[k];
        let (u, v) = ((-b * th[3]).exp(), (-b * th[2]).exp());
        let unit = th[1] * u + (1.0 - th[1]) * v;
        jac[0] = [
            unit,
            th[0] * (u - v),
            -b * th[0] * (1.0 - th[1]) * v,
            -b * th[0] * th[1] * u,
        ];
        [th[0] * unit, 0.0]
    }

    /// `f`, `d`, `d_star`, `s0`.
    fn maps(&self, th: &Theta, scale: f64, maps: &mut Theta) {
        *maps = [th[1], th[2], th[3], scale * th[0]];
    }

    fn variances(&self, _: &Theta, cov: &[[f64; MAX_P]; MAX_LM], scale: f64, var: &mut Theta) {
        *var = [cov[1][1], cov[2][2], cov[3][3], scale * scale * cov[0][0]];
    }
}

/// `c = ktrans (cp * exp(-kep t)) + vp cp` by the trapezoid rule, `kep = ktrans / ve`.
#[derive(Clone, Copy)]
pub struct Tofts<'a, const VP: bool> {
    dt: f64,
    cp: &'a [f64],
}

impl<'a, const VP: bool> Tofts<'a, VP> {
    pub fn new(consts: &'a [f64]) -> Self {
        Self {
            dt: consts[0],
            cp: &consts[1..],
        }
    }
}

impl<const VP: bool> Model for Tofts<'_, VP> {
    const P: usize = if VP { 3 } else { 2 };
    const R: usize = 1;
    const NORMALISE: bool = false;

    fn rows(&self) -> usize {
        self.cp.len()
    }

    fn data<F: Fn(usize) -> C32>(&self, sample: F, z: &mut [f64]) {
        reals(sample, z)
    }

    /// Murase's linear form `c = (ktrans + kep vp) I[cp] - kep I[c] + vp cp`.
    fn start(&mut self, z: &[f64], theta: &mut Theta) -> bool {
        let p = Self::P;
        let mut n = [[0.0; MAX_P]; MAX_P];
        let mut rhs = [0.0; MAX_P];
        let (mut icp, mut ic) = (0.0, 0.0);
        for k in 0..z.len() {
            if k > 0 {
                icp += 0.5 * self.dt * (self.cp[k] + self.cp[k - 1]);
                ic += 0.5 * self.dt * (z[k] + z[k - 1]);
            }
            let x = [icp, -ic, self.cp[k]];
            for j in 0..p {
                for l in 0..=j {
                    n[j][l] += x[j] * x[l];
                }
                rhs[j] += x[j] * z[k];
            }
        }
        *theta = [0.002, 0.2, if VP { 0.05 } else { 0.0 }, 0.0];
        let Some(d) = factor(&mut n, p, PIVOT) else {
            return false;
        };
        substitute(&n, &d, &mut rhs, p);
        let (kep, vp) = (rhs[1], if VP { rhs[2] } else { 0.0 });
        let ktrans = rhs[0] - kep * vp;
        if !(kep > 0.0 && ktrans.is_finite() && vp.is_finite()) {
            return false;
        }
        *theta = [ktrans, ktrans / kep, vp, 0.0];
        true
    }

    /// `carry` holds `sum_j cp_j q^(k - j)` and its derivative in `kep`.
    #[inline(always)]
    fn sample(&self, th: &Theta, k: usize, carry: &mut Carry, jac: &mut [Theta; 2]) -> [f64; 2] {
        let (ktrans, ve, vp) = (th[0], th[1], if VP { th[2] } else { 0.0 });
        let kep = ktrans / ve;
        let q = (-kep * self.dt).exp();
        let cp = self.cp[k];
        carry[1] = q * (carry[1] - self.dt * carry[0]);
        carry[0] = q * carry[0] + cp;
        let t = self.dt * k as f64;
        let first = self.cp[0] * (-kep * t).exp();
        let conv = self.dt * (carry[0] - 0.5 * first - 0.5 * cp);
        let slope = self.dt * (carry[1] + 0.5 * t * first);
        jac[0] = [
            conv + kep * slope,
            -kep * kep * slope,
            if VP { cp } else { 0.0 },
            0.0,
        ];
        [ktrans * conv + vp * cp, 0.0]
    }

    /// `ktrans`, `ve`, `vp`, `kep`.
    fn maps(&self, th: &Theta, _: f64, maps: &mut Theta) {
        *maps = [th[0], th[1], if VP { th[2] } else { 0.0 }, th[0] / th[1]];
    }

    fn variances(&self, th: &Theta, cov: &[[f64; MAX_P]; MAX_LM], _: f64, var: &mut Theta) {
        let (a, b) = (1.0 / th[1], -th[0] / (th[1] * th[1]));
        *var = [
            cov[0][0],
            cov[1][1],
            if VP { cov[2][2] } else { 0.0 },
            a * a * cov[0][0] + 2.0 * a * b * cov[1][0] + b * b * cov[1][1],
        ];
    }
}

/// The gamma variate by its peak, which decouples the height from the shape.
#[derive(Clone, Copy)]
pub struct Gamma<'a> {
    t: &'a [f64],
    /// Rows `t0, alpha, beta, norm, unit curve`.
    atoms: &'a [f64],
    /// The starts after the best one.
    others: [Theta; GAMMA_STARTS - 1],
}

impl<'a> Gamma<'a> {
    pub fn new(consts: &'a [f64], e: usize) -> Self {
        let (t, atoms) = consts.split_at(e);
        Self {
            t,
            atoms,
            others: [[0.0; MAX_LM]; GAMMA_STARTS - 1],
        }
    }
}

#[inline(always)]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let ((a8, a1), (b8, b1)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut sum = [0.0; 8];
    for (a, b) in a8.iter().zip(b8) {
        (0..8).for_each(|i| sum[i] += a[i] * b[i]);
    }
    let tail: f64 = a1.iter().zip(b1).map(|(a, b)| a * b).sum();
    sum.iter().sum::<f64>() + tail
}

impl Model for Gamma<'_> {
    const P: usize = 4;
    const R: usize = 1;

    fn rows(&self) -> usize {
        self.t.len()
    }

    fn data<F: Fn(usize) -> C32>(&self, sample: F, z: &mut [f64]) {
        reals(sample, z)
    }

    /// The curves of the table that match the data best, no two alike: the residual of a gamma
    /// variate has minima at several arrival times.
    #[inline(always)]
    fn start(&mut self, z: &[f64], theta: &mut Theta) -> bool {
        let e = z.len();
        let dt = (self.t[e - 1] - self.t[0]) / (e - 1) as f64;
        let mut best = [(0.0, 0usize); GAMMA_STARTS];
        let rows = self.atoms.chunks_exact(4 + e);
        let row = |i: usize| &self.atoms[i * (4 + e)..][..4];
        for (i, atom) in rows.enumerate() {
            let score = dot(&atom[4..], z);
            if score <= best.iter().fold(f64::INFINITY, |m, b| m.min(b.0)) {
                continue;
            }
            let alike = |b: &(f64, usize)| {
                let other = row(b.1);
                let near = (atom[0] - other[0]).abs() < 2.0 * dt;
                b.0 > 0.0 && near && atom[1] < 1.6 * other[1] && other[1] < 1.6 * atom[1]
            };
            let mut at = best.iter().position(alike);
            if at.is_none() {
                at = (0..GAMMA_STARTS).min_by(|&a, &b| best[a].0.total_cmp(&best[b].0));
            }
            if let Some(at) = at
                && score > best[at].0
            {
                best[at] = (score, i);
            }
        }
        best.sort_by(|a, b| b.0.total_cmp(&a.0));
        let of = |(score, i): (f64, usize)| {
            let a = row(i);
            [score / a[3], a[0], a[1], a[2]]
        };
        if best[0].0 <= 0.0 {
            *theta = [1.0, self.t[0], 3.0, dt];
            self.others = [*theta; GAMMA_STARTS - 1];
            return false;
        }
        *theta = of(best[0]);
        for (other, &b) in self.others.iter_mut().zip(&best[1..]) {
            *other = if b.0 > 0.0 { of(b) } else { *theta };
        }
        true
    }

    fn aliases(&self) -> usize {
        GAMMA_STARTS - 1
    }

    fn alias(&self, _: &[f64], i: usize) -> Theta {
        self.others[i]
    }

    #[inline(always)]
    fn sample(&self, th: &Theta, k: usize, _: &mut Carry, jac: &mut [Theta; 2]) -> [f64; 2] {
        let [peak, t0, alpha, beta] = *th;
        let d = self.t[k] - t0;
        if d <= 0.0 {
            jac[0] = [0.0; MAX_LM];
            return [0.0, 0.0];
        }
        let tau = alpha * beta;
        let u = d / tau;
        let unit = (alpha * (1.0 + u.ln() - u)).exp();
        let f = peak * unit;
        jac[0] = [
            unit,
            f * (1.0 / beta - alpha / d),
            f * u.ln(),
            f * (d - tau) / (beta * beta),
        ];
        [f, 0.0]
    }

    /// `amplitude` of `A d^alpha e^(-d / beta)`, `t0`, `alpha`, `beta`.
    fn maps(&self, th: &Theta, scale: f64, maps: &mut Theta) {
        let [peak, t0, alpha, beta] = *th;
        let amplitude = scale * peak * (alpha * (1.0 - (alpha * beta).ln())).exp();
        *maps = [amplitude, t0, alpha, beta];
    }

    fn variances(&self, th: &Theta, cov: &[[f64; MAX_P]; MAX_LM], scale: f64, var: &mut Theta) {
        let mut maps = [0.0; MAX_LM];
        self.maps(th, scale, &mut maps);
        let [peak, _, alpha, beta] = *th;
        let g = [1.0 / peak, 0.0, -(alpha * beta).ln(), -alpha / beta];
        let mut a = 0.0;
        for j in 0..4 {
            for l in 0..4 {
                a += g[j] * g[l] * cov[j.max(l)][j.min(l)];
            }
        }
        *var = [maps[0] * maps[0] * a, cov[1][1], cov[2][2], cov[3][3]];
    }
}

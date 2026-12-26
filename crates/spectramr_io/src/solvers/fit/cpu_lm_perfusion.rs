//! The perfusion rows of the Levenberg-Marquardt engine. `fit_lm_perfusion.cu` fits the same
//! model; its Gamma uses libm, the CPU curve the branch-free `exp_f64` and `ln_f64`.

use super::super::space::C32;
use super::cpu::{PIVOT, accumulate, dot, factor, substitute};
use super::cpu_lm::{Carry, Model, Normal, Theta, wide};
use super::jobs::{GAMMA_STARTS, MAX_LM, MAX_P, MAX_ROWS};
use crate::kernels::math::powpos::{exp_f64, ln_f64};

/// Concentrations are real and may be negative from noise.
fn reals<F: Fn(usize) -> C32>(sample: F, z: &mut [f64]) {
    for (e, z) in z.iter_mut().enumerate() {
        *z = f64::from(sample(e).re);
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
    fn start_work(&self) -> usize {
        16 * self.cp.len()
    }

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
        *theta = wide([0.002, 0.2, if VP { 0.05 } else { 0.0 }, 0.0]);
        let Some(d) = factor(&mut n, p, PIVOT) else {
            return false;
        };
        substitute(&n, &d, &mut rhs, p);
        let (kep, vp) = (rhs[1], if VP { rhs[2] } else { 0.0 });
        let ktrans = rhs[0] - kep * vp;
        if !(kep > 0.0 && ktrans.is_finite() && vp.is_finite()) {
            return false;
        }
        *theta = wide([ktrans, ktrans / kep, vp, 0.0]);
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
        jac[0] = wide([
            conv + kep * slope,
            -kep * kep * slope,
            if VP { cp } else { 0.0 },
            0.0,
        ]);
        [ktrans * conv + vp * cp, 0.0]
    }

    /// `ktrans`, `ve`, `vp`, `kep`.
    fn maps(&self, th: &Theta, _: f64, maps: &mut Theta) {
        *maps = wide([th[0], th[1], if VP { th[2] } else { 0.0 }, th[0] / th[1]]);
    }

    fn variances(&self, th: &Theta, cov: &[[f64; MAX_P]; MAX_LM], _: f64, var: &mut Theta) {
        let (a, b) = (1.0 / th[1], -th[0] / (th[1] * th[1]));
        *var = wide([
            cov[0][0],
            cov[1][1],
            if VP { cov[2][2] } else { 0.0 },
            a * a * cov[0][0] + 2.0 * a * b * cov[1][0] + b * b * cov[1][1],
        ]);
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

impl Gamma<'_> {
    /// The value and derivatives at time `t`, without a branch, so that a loop over the frames
    /// vectorises; all 0 up to `t0`.
    #[inline(always)]
    fn curve(&self, th: &Theta, t: f64) -> (f64, Theta) {
        let [peak, t0, alpha, beta, ..] = *th;
        let (tau, since) = (alpha * beta, t - t0);
        let on = since > 1e-300 * tau;
        let d = if on { since } else { tau };
        let u = d / tau;
        let log = ln_f64(u);
        let exp = exp_f64((alpha * (1.0 + log - u)).max(-700.0));
        let unit = if on { exp } else { 0.0 };
        let f = peak * unit;
        let jac = wide([
            unit,
            f * (1.0 / beta - alpha / d),
            f * log,
            f * (d - tau) / (beta * beta),
        ]);
        (f, jac)
    }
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

    fn start_work(&self) -> usize {
        self.atoms.len()
    }

    /// The curves of the table that match the data best, no two alike: the residual of a gamma
    /// variate has minima at several arrival times.
    #[inline(always)]
    fn start(&mut self, z: &[f64], theta: &mut Theta) -> bool {
        let e = z.len();
        let dt = (self.t[e - 1] - self.t[0]) / (e - 1) as f64;
        let mut best = [(0.0, 0usize); GAMMA_STARTS];
        let width = 4 + e;
        let row = |i: usize| &self.atoms[i * width..][..4];
        // The smallest score kept, which a curve has to pass.
        let mut floor = 0.0;
        for (i, atom) in self.atoms.chunks_exact(width).enumerate() {
            let score = dot(&atom[4..], z);
            if score <= floor {
                continue;
            }
            let atom = row(i);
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
                floor = best.iter().fold(f64::INFINITY, |m, b| m.min(b.0));
            }
        }
        best.sort_by(|a, b| b.0.total_cmp(&a.0));
        let of = |(score, i): (f64, usize)| {
            let a = row(i);
            wide([score / a[3], a[0], a[1], a[2]])
        };
        if best[0].0 <= 0.0 {
            *theta = wide([1.0, self.t[0], 3.0, dt]);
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
        let (f, by) = self.curve(th, self.t[k]);
        jac[0] = by;
        [f, 0.0]
    }

    /// All frames at once: the curve in SIMD lanes, then the products column by column.
    #[inline(always)]
    fn normal(&self, th: &Theta, z: &[f64], (a, g): (&mut Normal, &mut [f64; MAX_P])) -> f64 {
        let n = z.len();
        let (mut jac, mut res) = ([[0.0; MAX_ROWS]; 4], [0.0; MAX_ROWS]);
        for ((k, &t), &zk) in self.t.iter().enumerate().zip(z) {
            let (f, by) = self.curve(th, t);
            res[k] = f - zk;
            (0..4).for_each(|j| jac[j][k] = by[j]);
        }
        (*a, *g) = ([[0.0; MAX_P]; MAX_P], [0.0; MAX_P]);
        accumulate(&jac, &res[..n], a, g)
    }

    /// `amplitude` of `A d^alpha e^(-d / beta)`, `t0`, `alpha`, `beta`.
    fn maps(&self, th: &Theta, scale: f64, maps: &mut Theta) {
        let [peak, t0, alpha, beta, ..] = *th;
        let amplitude = scale * peak * (alpha * (1.0 - (alpha * beta).ln())).exp();
        *maps = wide([amplitude, t0, alpha, beta]);
    }

    fn variances(&self, th: &Theta, cov: &[[f64; MAX_P]; MAX_LM], scale: f64, var: &mut Theta) {
        let mut maps = [0.0; MAX_LM];
        self.maps(th, scale, &mut maps);
        let [peak, _, alpha, beta, ..] = *th;
        let g = [1.0 / peak, 0.0, -(alpha * beta).ln(), -alpha / beta];
        let mut a = 0.0;
        for j in 0..4 {
            for l in 0..4 {
                a += g[j] * g[l] * cov[j.max(l)][j.min(l)];
            }
        }
        *var = wide([maps[0] * maps[0] * a, cov[1][1], cov[2][2], cov[3][3]]);
    }
}

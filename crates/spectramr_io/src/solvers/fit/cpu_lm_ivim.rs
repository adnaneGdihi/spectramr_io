//! The IVIM row of the Levenberg-Marquardt engine; `FtIvim` of `fit_lm_perfusion.cu` holds the
//! same arithmetic.

use super::super::space::C32;
use super::cpu_lm::{Carry, Model, Theta, wide};
use super::jobs::{IVIM_GRID, MAX_E, MAX_LM, MAX_P};

/// Golden steps of the search for `d_star`.
const GOLDEN: usize = 24;

fn magnitudes<F: Fn(usize) -> C32>(sample: F, z: &mut [f64]) {
    for (e, z) in z.iter_mut().enumerate() {
        let v = sample(e);
        *z = f64::from(v.re).hypot(f64::from(v.im));
    }
}

#[derive(Clone, Copy)]
pub struct Ivim<'a> {
    split: f64,
    d_star: (f64, f64),
    b: &'a [f64],
    /// Rows of `exp(-b d_star)` over the grid of the search.
    grid: &'a [f64],
}

impl<'a> Ivim<'a> {
    pub fn new(consts: &'a [f64], e: usize) -> Self {
        let (b, grid) = consts[3..].split_at(e);
        Self {
            split: consts[0],
            d_star: (consts[1], consts[2]),
            b,
            grid,
        }
    }

    /// The residual, `s0 f` and `s0 (1 - f)` of the linear fit with both rates fixed: `held` has
    /// what `d` decides and `u` is `exp(-b d_star)`.
    #[inline(always)]
    fn amplitudes(&self, z: &[f64], held: &Held, u: impl Iterator<Item = f64>) -> (f64, f64, f64) {
        let (mut uu, mut uv, mut us) = (0.0, 0.0, 0.0);
        for ((&s, &v), u) in z.iter().zip(&held.v).zip(u) {
            uu += u * u;
            uv += u * v;
            us += u * s;
        }
        let (vv, vs, ss) = (held.vv, held.vs, held.ss);
        let det = uu * vv - uv * uv;
        if det <= 1e-12 * uu * vv {
            return (f64::INFINITY, 0.0, 0.0);
        }
        let (p, q) = ((vv * us - uv * vs) / det, (uu * vs - uv * us) / det);
        (ss - p * us - q * vs, p, q)
    }

    fn held(&self, z: &[f64], d: f64) -> Held {
        let mut held = Held {
            v: [0.0; MAX_E],
            vv: 0.0,
            vs: 0.0,
            ss: 0.0,
        };
        for ((v, &s), &b) in held.v.iter_mut().zip(z).zip(self.b) {
            *v = (-b * d).exp();
            held.vv += *v * *v;
            held.vs += *v * s;
            held.ss += s * s;
        }
        held
    }

    fn curve(&self, d_star: f64) -> impl Iterator<Item = f64> {
        self.b.iter().map(move |&b| (-b * d_star).exp())
    }
}

/// The sums of a voxel's amplitude fit that `d` alone decides.
struct Held {
    v: [f64; MAX_E],
    vv: f64,
    vs: f64,
    ss: f64,
}

impl Model for Ivim<'_> {
    const P: usize = 4;
    const R: usize = 1;

    fn rows(&self) -> usize {
        self.b.len()
    }

    fn start_work(&self) -> usize {
        self.b.len() * (8 * IVIM_GRID + 80 * GOLDEN)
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
        let step = (hi - lo) / (IVIM_GRID - 1) as f64;
        let held = self.held(z, d);
        let cost = |x: f64| self.amplitudes(z, &held, self.curve(x.exp())).0;
        let mut best = (f64::INFINITY, lo);
        for (i, row) in self.grid.chunks_exact(self.b.len()).enumerate() {
            let c = self.amplitudes(z, &held, row.iter().copied()).0;
            if c < best.0 {
                best = (c, lo + step * i as f64);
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
        let (_, p, q) = self.amplitudes(z, &held, self.curve(d_star));
        let good = fitted && p + q > 0.0;
        *theta = match good {
            true => wide([p + q, p / (p + q), d, d_star]),
            false => wide([1.0, 0.1, d, d_star]),
        };
        good
    }

    #[inline(always)]
    fn sample(&self, th: &Theta, k: usize, _: &mut Carry, jac: &mut [Theta; 2]) -> [f64; 2] {
        let b = self.b[k];
        let (u, v) = ((-b * th[3]).exp(), (-b * th[2]).exp());
        let unit = th[1] * u + (1.0 - th[1]) * v;
        jac[0] = wide([
            unit,
            th[0] * (u - v),
            -b * th[0] * (1.0 - th[1]) * v,
            -b * th[0] * th[1] * u,
        ]);
        [th[0] * unit, 0.0]
    }

    /// `f`, `d`, `d_star`, `s0`.
    fn maps(&self, th: &Theta, scale: f64, maps: &mut Theta) {
        *maps = wide([th[1], th[2], th[3], scale * th[0]]);
    }

    fn variances(&self, _: &Theta, cov: &[[f64; MAX_P]; MAX_LM], scale: f64, var: &mut Theta) {
        *var = wide([cov[1][1], cov[2][2], cov[3][3], scale * scale * cov[0][0]]);
    }
}

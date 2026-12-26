//! The ASL and Lorentzian models of [`super::cpu_lm`]; `fit_lm_contrast.cu` holds the same rows.

use super::super::space::C32;
use super::cpu_lm::{Carry, Model, Theta};
use super::jobs::{MAX_LM, MAX_P};

/// Values of the arrival time the Buxton start searches.
pub const ASL_STARTS: usize = 40;

/// The general kinetic model of a single bolus, `theta = (f 1/s, delta s)`, over the delays.
#[derive(Clone, Copy)]
pub struct Buxton<'a> {
    pub pasl: bool,
    /// Label duration (pCASL) or bolus duration TI1 (PASL), s.
    pub tau: f64,
    pub t1_blood: f64,
    pub t1_tissue: f64,
    /// `2 alpha / lambda`.
    pub gain: f64,
    pub delta_max: f64,
    /// PLD (pCASL) or TI (PASL) of each sample, s.
    pub delays: &'a [f64],
    pub m0: f64,
}

impl Buxton<'_> {
    /// `(dM / f, d(dM / f) / d delta)` at delay `d`.
    fn curve(&self, delta: f64, d: f64) -> (f64, f64) {
        let t = if self.pasl { d } else { d + self.tau };
        let k = self.gain * self.m0;
        if t <= delta {
            return (0.0, 0.0);
        }
        let after = t - delta - self.tau;
        if self.pasl {
            let rate = 1.0 / self.t1_blood - 1.0 / self.t1_tissue;
            let g = |s: f64| match rate.abs() < 1e-9 {
                true => s,
                false => (rate * s).exp_m1() / rate,
            };
            let decay = k * (-t / self.t1_blood).exp();
            let mut value = g(t - delta);
            let mut slope = -(rate * (t - delta)).exp();
            if after > 0.0 {
                value -= g(after);
                slope += (rate * after).exp();
            }
            (decay * value, decay * slope)
        } else {
            let (tb, ta) = (self.t1_blood, self.t1_tissue);
            let lead = k * ta * (-delta / tb).exp();
            if after < 0.0 {
                let left = (-(t - delta) / ta).exp();
                (lead * (1.0 - left), lead * (-(1.0 - left) / tb - left / ta))
            } else {
                let value = lead * (-after / ta).exp() * (1.0 - (-self.tau / ta).exp());
                (value, value * (1.0 / ta - 1.0 / tb))
            }
        }
    }
}

impl Model for Buxton<'_> {
    const P: usize = 2;
    const R: usize = 1;
    const NORMALISE: bool = false;

    fn rows(&self) -> usize {
        self.delays.len()
    }

    #[inline(always)]
    fn data<F: Fn(usize) -> C32>(&self, sample: F, z: &mut [f64]) {
        (z.iter_mut().enumerate()).for_each(|(k, z)| *z = f64::from(sample(k).re));
    }

    fn at_voxel(&mut self, m0: f64) {
        self.m0 = m0;
    }

    fn start(&mut self, z: &[f64], theta: &mut Theta) -> bool {
        let mut best = f64::INFINITY;
        theta[..2].copy_from_slice(&[0.01, 0.5 * self.delta_max]);
        for i in 0..ASL_STARTS {
            let delta = self.delta_max * (i as f64 + 0.5) / ASL_STARTS as f64;
            let (mut xz, mut xx) = (0.0, 0.0);
            for (&d, &v) in self.delays.iter().zip(z) {
                let x = self.curve(delta, d).0;
                (xz, xx) = (xz + x * v, xx + x * x);
            }
            if xx > 0.0 {
                let f = xz / xx;
                let miss: f64 = (self.delays.iter().zip(z))
                    .map(|(&d, &v)| (v - f * self.curve(delta, d).0).powi(2))
                    .sum();
                if miss < best {
                    best = miss;
                    theta[..2].copy_from_slice(&[f, delta]);
                }
            }
        }
        best.is_finite()
    }

    fn start_work(&self) -> usize {
        ASL_STARTS * self.delays.len()
    }

    #[inline(always)]
    fn sample(&self, theta: &Theta, k: usize, _: &mut Carry, jac: &mut [Theta; 2]) -> [f64; 2] {
        let (x, slope) = self.curve(theta[1], self.delays[k]);
        jac[0][..2].copy_from_slice(&[x, theta[0] * slope]);
        [theta[0] * x, 0.0]
    }

    fn maps(&self, theta: &Theta, _: f64, maps: &mut Theta) {
        maps[..2].copy_from_slice(&[6000.0 * theta[0], theta[1]]);
    }

    fn variances(&self, _: &Theta, cov: &[[f64; MAX_P]; MAX_LM], _: f64, var: &mut Theta) {
        var[..2].copy_from_slice(&[36e6 * cov[0][0], cov[1][1]]);
    }
}

/// `Z(o) = 1 - sum_k a_k / (1 + 4 (o - d - c_k)^2 / w_k^2)` over `POOLS` lines, the first water:
/// `theta = (d, a_0, w_0, a_1, w_1, ...)`, `w` the full width at half maximum, all in ppm.
#[derive(Clone, Copy)]
pub struct Lorentzians<'a, const POOLS: usize> {
    /// Line centres from water, the first 0.
    pub centres: [f64; 3],
    /// Indices of the S0 references and of the spectrum in the series.
    pub references: &'a [f64],
    pub spectrum: &'a [f64],
    /// Offset of each spectrum sample, ascending.
    pub offsets: &'a [f64],
}

impl<const POOLS: usize> Lorentzians<'_, POOLS> {
    /// The value of pool `k` alone at `o`, without its amplitude.
    #[inline(always)]
    fn line(&self, theta: &Theta, k: usize, o: f64) -> f64 {
        let u = o - theta[0] - self.centres[k];
        let w = theta[2 + 2 * k];
        1.0 / (1.0 + 4.0 * u * u / (w * w))
    }
}

impl<const POOLS: usize> Model for Lorentzians<'_, POOLS> {
    const P: usize = 1 + 2 * POOLS;
    const R: usize = 1;
    const NORMALISE: bool = false;

    fn rows(&self) -> usize {
        self.offsets.len()
    }

    #[inline(always)]
    fn data<F: Fn(usize) -> C32>(&self, sample: F, z: &mut [f64]) {
        let s0 = (self.references.iter())
            .map(|&i| f64::from(sample(i as usize).re))
            .sum::<f64>()
            / self.references.len() as f64;
        for (z, &i) in z.iter_mut().zip(self.spectrum) {
            *z = match s0 > 0.0 {
                true => f64::from(sample(i as usize).re) / s0,
                false => f64::NAN,
            };
        }
    }

    fn start(&mut self, z: &[f64], theta: &mut Theta) -> bool {
        let (mut low, mut at) = (f64::INFINITY, 0);
        for (k, &v) in z.iter().enumerate() {
            if v < low {
                (low, at) = (v, k);
            }
        }
        let (d, depth) = (self.offsets[at], (1.0 - low).clamp(0.05, 1.0));
        // The full width at half depth of the dip around its minimum.
        let half = 1.0 - 0.5 * depth;
        let mut lo = d;
        let mut hi = d;
        for k in (0..at).rev() {
            if z[k] > half {
                break;
            }
            lo = self.offsets[k];
        }
        for k in at + 1..z.len() {
            if z[k] > half {
                break;
            }
            hi = self.offsets[k];
        }
        let step = (self.offsets[z.len() - 1] - self.offsets[0]) / z.len() as f64;
        theta[..3].copy_from_slice(&[d, depth, (hi - lo).max(2.0 * step)]);
        for k in 1..POOLS {
            let centre = d + self.centres[k];
            let mut near = 0;
            for (j, &o) in self.offsets.iter().enumerate() {
                if (o - centre).abs() < (self.offsets[near] - centre).abs() {
                    near = j;
                }
            }
            let left = 1.0 - z[near] - depth * self.line(theta, 0, self.offsets[near]);
            theta[1 + 2 * k..3 + 2 * k].copy_from_slice(&[left.clamp(0.01, 0.5), 2.0]);
        }
        true
    }

    #[inline(always)]
    fn sample(&self, theta: &Theta, k: usize, _: &mut Carry, jac: &mut [Theta; 2]) -> [f64; 2] {
        let o = self.offsets[k];
        let (mut value, mut centre) = (1.0, 0.0);
        for p in 0..POOLS {
            let l = self.line(theta, p, o);
            let (a, w) = (theta[1 + 2 * p], theta[2 + 2 * p]);
            let u = o - theta[0] - self.centres[p];
            value -= a * l;
            jac[0][1 + 2 * p] = -l;
            jac[0][2 + 2 * p] = -a * l * l * 8.0 * u * u / (w * w * w);
            centre -= a * l * l * 8.0 * u / (w * w);
        }
        jac[0][0] = centre;
        [value, 0.0]
    }

    fn maps(&self, theta: &Theta, _: f64, maps: &mut Theta) {
        maps.copy_from_slice(theta);
    }

    fn variances(&self, _: &Theta, cov: &[[f64; MAX_P]; MAX_LM], _: f64, var: &mut Theta) {
        (0..MAX_LM).for_each(|j| var[j] = cov[j][j]);
    }
}

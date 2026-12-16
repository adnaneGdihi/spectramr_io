//! `BurgersDataset` (`pde_synthetic.py`): item `i` is the initial condition `u(x, 0)` (a 1-D
//! Gaussian random field, `kernels::synth::grf`) and the viscous Burgers solution `u(x, T)`
//! (`kernels::synth::burgers`), each served as a `(1, N, 1, 1)` image with `mri` a second image
//! over the solution and the entry's `file_id`. Seeding: item `i` draws from
//! `Grf::seed("burgers_1d", i)` (`pde_item`), keyed on the run seed, the split and the index.
//! Stability: the explicit Heun step needs `dt nu (pi N)^2 <= 2`; `parse` raises past it (N above
//! ~318 at the defaults), and an item whose solution is not finite raises, naming split, seed and
//! resolution. Neither is ever served.
//!
//! Equivalence: the kernels'; bitwise across thread counts (one item runs on one thread).

use super::super::core::error::{Error, Result};
use super::super::kernels::fft::FftReal;
use super::super::kernels::math::Real;
use super::super::kernels::synth::burgers::solve;
use super::super::kernels::synth::grf::grf_1d;
use super::super::sample::precision::PrecisionPlan;
use super::family::{Family, Key};
use super::index::Entry;
use super::item::Item;
use super::options::Options;
use super::pde_item::{Grf, noise, pde_sample};

/// Heun (RK2) is stable on the negative real axis for `dt |lambda| <= 2`.
const HEUN_REAL_LIMIT: f64 = 2.0;

/// `dt nu k_max^2` of the explicit diffusion term; the Nyquist mode is `k = pi N`.
pub fn diffusion_number(n: usize, nu: f64, t_final: f64, n_steps: usize) -> f64 {
    (t_final / n_steps as f64) * nu * (std::f64::consts::PI * n as f64).powi(2)
}

/// The owner's constructor arguments plus the constants it hard-codes (`length_scale`,
/// `smoothness`, `n_steps`), all recorded in the index.
pub struct Burgers {
    grf: Grf,
    nu: f64,
    t_final: f64,
    n_steps: usize,
    plan: PrecisionPlan,
}

impl Burgers {
    /// `(u0, uT)` of the owner's seed `seed` in the compute dtype `T`.
    pub fn pair<T: FftReal>(&self, seed: i64) -> Result<(Vec<T>, Vec<T>)> {
        let z = noise::<T>(seed, "burgers", self.grf.n)?;
        let u0 = grf_1d(&z, self.grf.length_scale, self.grf.smoothness)?;
        let ut = solve(&u0, self.nu, self.t_final, self.n_steps);
        if !ut.iter().all(|v| v.to_f64().is_finite()) {
            return Err(Error::Runtime(format!(
                "BurgersDataset: non-finite solution (split {}, seed {seed}, resolution {}, nu={}, \
                 T={}): the explicit solver diverged on this initial condition",
                self.grf.split, self.grf.n, self.nu, self.t_final
            )));
        }
        Ok((u0, ut))
    }
}

impl Family for Burgers {
    fn parse(o: &Options<'_>) -> Result<Self> {
        let grf = Grf::read(o)?;
        let (nu, t_final, n_steps) = (o.float("nu")?, o.float("final_time")?, o.int("n_steps")?);
        if !(nu.is_finite() && t_final.is_finite() && n_steps >= 1) {
            return Err(Error::Value(format!(
                "BurgersDataset: nu={nu} and T={t_final} must be finite, n_steps={n_steps} >= 1"
            )));
        }
        let z = diffusion_number(grf.n, nu, t_final, n_steps as usize);
        if z > HEUN_REAL_LIMIT {
            return Err(Error::Value(format!(
                "BurgersDataset: resolution {} is beyond the solver's stability limit at nu={nu}, \
                 T={t_final}: dt*nu*(pi*N)^2 = {z:.2} > {HEUN_REAL_LIMIT} with {n_steps} explicit \
                 steps, so every item would diverge",
                grf.n
            )));
        }
        Ok(Burgers {
            grf,
            nu,
            t_final,
            n_steps: n_steps as usize,
            plan: o.precision()?,
        })
    }

    fn item(&self, i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        let shape = [1, self.grf.n, 1, 1];
        let (p32, p64) = (|s| self.pair::<f32>(s), |s| self.pair::<f64>(s));
        pde_sample(e, "burgers_1d", &self.grf, &self.plan, i, &shape, p32, p64)
    }
}

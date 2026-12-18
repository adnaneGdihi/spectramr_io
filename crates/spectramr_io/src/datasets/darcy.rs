//! `DarcyDataset` (`pde_synthetic.py`): item `i` is the log-permeability `a(x, y)` (a 2-D Gaussian
//! random field, `kernels::synth::grf`) and the solution `u` of `-div(exp(a) grad u) = f`
//! (`kernels::synth::darcy`), each served as a `(1, N, N, 1)` image with `mri` a second image over
//! the solution and the entry's `file_id`. Seeding: item `i` draws from the seed of
//! `Grf::seed("darcy_2d", i)` (`pde_item::noise`): the run seed, the split and the index.
//!
//! Equivalence: the kernels'; bitwise across thread counts.

use super::super::core::error::{Error, Result};
use super::super::kernels::fft::FftReal;
use super::super::kernels::synth::darcy::solve;
use super::super::kernels::synth::grf::grf_2d;
use super::super::sample::precision::PrecisionPlan;
use super::family::{Family, Key};
use super::index::Entry;
use super::item::Item;
use super::options::Options;
use super::pde_item::{Grf, noise, pde_sample};

/// The owner's constructor arguments plus its hard-coded smoothness, recorded in the index.
pub struct Darcy {
    grf: Grf,
    f_const: f64,
    plan: PrecisionPlan,
}

impl Darcy {
    /// `(a, u)` of the owner's seed `seed` in the compute dtype `T`.
    pub fn pair<T: FftReal>(&self, seed: i64) -> Result<(Vec<T>, Vec<T>)> {
        let n = self.grf.n;
        let z = noise::<T>(seed, "darcy", n * n)?;
        let a = grf_2d(&z, n, self.grf.length_scale, self.grf.smoothness)?;
        let u = solve(&a, n, self.f_const)?;
        Ok((a, u))
    }
}

impl Family for Darcy {
    fn parse(o: &Options<'_>) -> Result<Self> {
        let grf = Grf::read(o)?;
        let f_const = o.float("f_const")?;
        if grf.n < 3 || !f_const.is_finite() {
            return Err(Error::Value(format!(
                "DarcyDataset: resolution={} must be >= 3 and f_const={f_const} finite",
                grf.n
            )));
        }
        Ok(Darcy {
            grf,
            f_const,
            plan: o.precision()?,
        })
    }

    fn item(&self, i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        let n = self.grf.n;
        let (p32, p64) = (|s| self.pair::<f32>(s), |s| self.pair::<f64>(s));
        pde_sample(
            e,
            "darcy_2d",
            &self.grf,
            &self.plan,
            i,
            &[1, n, n, 1],
            p32,
            p64,
        )
    }
}

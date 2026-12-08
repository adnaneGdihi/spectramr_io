//! `BurgersDataset` (`pde_synthetic.py`): item `i` is the initial condition `u(x, 0)` (a 1-D
//! Gaussian random field, `grf.rs`) and the viscous Burgers solution `u(x, T)`, each served as a
//! `(1, N, 1, 1)` image with `mri` a second image over the solution and the entry's `file_id`.
//!
//! Solve (`_burgers_solve`): Fourier pseudo-spectral derivatives, 2/3-rule dealiasing of the
//! nonlinear term, explicit Heun steps `dt = T / n_steps`, in the owner's dtypes: the first
//! `ifft(uh)` runs in the compute dtype (the owner's `uh` is complex64 until the first update),
//! everything else in complex128. Seeding: item `i` draws from the owner's seed `seed_offset + i`
//! (`grf::noise`), so the data do not depend on the run seed or the pass, as the owner's.
//! The owner's NaN route is kept: the explicit scheme is unstable on fine grids (nu k_max^2 dt
//! past Heun's limit; 12 of 20 owner items at N = 256 are non-finite) and the NaN is served.
//!
//! Equivalence given the owner's initial condition: allclose within the owner's own sensitivity
//! to a one-ulp change of `u0` (measured per case in `gen_pde_golden.py`); bitwise across thread
//! counts (one item runs on one thread). Peak memory: seven length-`N` complex128 buffers.

use super::super::core::error::{Error, Result};
use super::super::kernels::fft::{Conv, Dir, FftReal, Scratch, UnitPlan};
use super::super::kernels::math::Real;
use super::super::sample::precision::PrecisionPlan;
use super::family::{Family, Key};
use super::grf::{fftfreq, grf_1d, noise};
use super::index::Entry;
use super::item::Item;
use super::options::Options;
use super::pde_item::{Grf, arrays, pde_item};
use num_complex::Complex;

type C = Complex<f64>;

/// The spectral operators of one grid: wavenumbers, the 2/3 mask, `nu k^2` and the plans.
struct Ops {
    k: Vec<f64>,
    keep: Vec<f64>,
    visc: Vec<f64>,
    fwd: UnitPlan<f64>,
    inv: UnitPlan<f64>,
}

impl Ops {
    /// `Re ifft(uh)` in complex128.
    fn real_ifft(&self, uh: &[C], b: &mut [C], s: &mut Scratch<f64>) -> Vec<f64> {
        b.copy_from_slice(uh);
        self.inv.run(None, b, s);
        b.iter().map(|z| z.re).collect()
    }

    /// `rhs(uh) = -fft(u * ux) * mask - nu k^2 uh`, `u = Re ifft(uh)`, `ux = Re ifft(i k uh)`.
    fn rhs(&self, uh: &[C], u: &[f64], out: &mut [C], b: &mut [C], s: &mut Scratch<f64>) {
        for ((d, z), &q) in b.iter_mut().zip(uh).zip(&self.k) {
            *d = C::new(-(q * z.im), q * z.re);
        }
        self.inv.run(None, b, s);
        for (d, &a) in b.iter_mut().zip(u) {
            *d = C::new(a * d.re, 0.0);
        }
        self.fwd.run(None, b, s);
        for i in 0..out.len() {
            let (h, v) = (b[i] * self.keep[i], uh[i] * self.visc[i]);
            out[i] = C::new(-h.re - v.re, -h.im - v.im);
        }
    }
}

/// `_burgers_solve(u0, nu, T, n_steps)` in the compute dtype `T`.
pub fn solve<T: FftReal>(u0: &[T], nu: f64, t_final: f64, n_steps: usize) -> Vec<T> {
    let n = u0.len();
    let k: Vec<f64> = fftfreq(n)
        .iter()
        .map(|&f| f * 2.0 * std::f64::consts::PI)
        .collect();
    let cutoff = n / 3;
    let ops = Ops {
        keep: (0..n)
            .map(|i| f64::from(u8::from(!(cutoff..n - cutoff).contains(&i))))
            .collect(),
        visc: k.iter().map(|&q| nu * (q * q)).collect(),
        k,
        fwd: UnitPlan::new(&[n], &[0], Dir::Forward, Conv::Plain),
        inv: UnitPlan::new(&[n], &[0], Dir::Inverse, Conv::Plain),
    };
    let mut s = ops.fwd.scratch();
    // The owner's uh = fft(u0) stays in the compute dtype until the first update; so does ifft(uh).
    let mut first: Vec<Complex<T>> = u0.iter().map(|&x| Complex::new(x, T::ZERO)).collect();
    let single = UnitPlan::<T>::new(&[n], &[0], Dir::Forward, Conv::Plain);
    let mut st = single.scratch();
    single.run(None, &mut first, &mut st);
    let mut uh: Vec<C> = first
        .iter()
        .map(|z| C::new(z.re.to_f64(), z.im.to_f64()))
        .collect();
    UnitPlan::<T>::new(&[n], &[0], Dir::Inverse, Conv::Plain).run(None, &mut first, &mut st);
    let mut u: Vec<f64> = first.iter().map(|z| z.re.to_f64()).collect();
    let dt = t_final / n_steps as f64;
    let half = 0.5 * dt;
    let c0 = C::default();
    let (mut k1, mut k2) = (vec![c0; n], vec![c0; n]);
    let (mut mid, mut b) = (vec![c0; n], vec![c0; n]);
    for step in 0..n_steps {
        if step > 0 {
            u = ops.real_ifft(&uh, &mut b, &mut s);
        }
        ops.rhs(&uh, &u, &mut k1, &mut b, &mut s);
        for i in 0..n {
            mid[i] = uh[i] + k1[i] * dt;
        }
        let um = ops.real_ifft(&mid, &mut b, &mut s);
        ops.rhs(&mid, &um, &mut k2, &mut b, &mut s);
        for i in 0..n {
            uh[i] += (k1[i] + k2[i]) * half;
        }
    }
    let out = ops.real_ifft(&uh, &mut b, &mut s);
    out.into_iter().map(<T as Real>::from_f64).collect()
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
        Ok(Burgers {
            grf,
            nu,
            t_final,
            n_steps: n_steps as usize,
            plan: o.precision()?,
        })
    }

    fn derive(&self, _entries: &mut [Entry]) -> Result<()> {
        Ok(())
    }

    fn item(&self, i: usize, e: &Entry, _key: &Key) -> Result<Item> {
        let seed = self.grf.seed(i)?;
        let shape = [1, self.grf.n, 1, 1];
        let (a, b) = if self.grf.double(&self.plan) {
            arrays(self.pair::<f64>(seed)?, &shape)?
        } else {
            arrays(self.pair::<f32>(seed)?, &shape)?
        };
        pde_item(e, &self.plan, a, b)
    }
}

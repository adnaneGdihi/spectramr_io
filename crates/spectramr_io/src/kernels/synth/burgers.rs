//! `_burgers_solve` (`pde_synthetic.py`): viscous Burgers by Fourier pseudo-spectral derivatives,
//! 2/3-rule dealiasing of the nonlinear term and explicit Heun steps `dt = T / n_steps`, in the
//! owner's dtypes: the first `ifft(uh)` runs in the compute dtype (the owner's `uh` is complex64
//! until the first update), everything else in complex128. The explicit scheme is unstable on fine
//! grids (nu k_max^2 dt past Heun's limit) and returns NaN; `datasets::burgers` refuses that
//! configuration and raises on a non-finite item, so the kernel's NaN is never served. Equivalence given the owner's initial condition: allclose within the owner's own
//! sensitivity to a one-ulp change of `u0` (`gen_pde_golden.py`). One thread. Peak memory: seven
//! length-`N` complex128 buffers.

use super::super::fft::{Conv, Dir, FftReal, Scratch, UnitPlan};
use super::super::math::Real;
use super::grf::fftfreq;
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

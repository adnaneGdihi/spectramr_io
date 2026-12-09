//! `_darcy_solve` (`pde_synthetic.py`): `-div(exp(a) grad u) = f` on `(0, 1)^2`, `u = 0` on the
//! boundary, by the conservative five-point operator on the `(N - 2)^2` interior nodes with edge
//! permeabilities `0.5 (a_P + a_Q)`, assembled in the compute dtype as the owner's float32
//! scalars do (`exp`, the averages and the division by `h^2`), then solved in float64. The
//! operator is symmetric positive definite with `N - 2` sub-diagonals, so the solve is
//! `kernels::linalg`'s band Cholesky (`N p^2 / 2` operations) where the owner calls SuperLU
//! (`scipy.sparse.linalg.spsolve`); the two agree to about `cond(A) eps_64`, far under one ulp of
//! the float32 result. Equivalence given the owner's field: allclose (the float32 `exp` of NumPy
//! and libm differ by an ulp, `gen_pde_golden.py`). Peak memory: the band, `(N - 2)^3` float64.

use super::super::super::core::error::{Error, Result};
use super::super::fft::FftReal;
use super::super::linalg::chol::{cholesky_band, solve_band};
use super::super::math::Real;

/// `_darcy_solve(a, f_const)` of the `(n, n)` field `a` in the compute dtype `T`.
pub fn solve<T: FftReal>(a: &[T], n: usize, f_const: f64) -> Result<Vec<T>> {
    if n < 3 || a.len() != n * n {
        return Err(Error::Value(format!(
            "DarcyDataset: a {n} x {n} grid ({} values) has no interior node",
            a.len()
        )));
    }
    let h = 1.0 / (n - 1) as f64;
    let at = <T as Real>::from_f64;
    let h2 = at(h.powf(2.0));
    let half = at(0.5);
    let ap: Vec<T> = a.iter().map(|&x| x.exp()).collect();
    let (m, p) = (n - 2, n - 2);
    let w = p + 1;
    let mut band = vec![0.0; m * m * w];
    for i in 0..m {
        for j in 0..m {
            let at = |di: isize, dj: isize| {
                ap[(i as isize + 1 + di) as usize * n + (j as isize + 1 + dj) as usize]
            };
            let c = at(0, 0);
            let e = half * (c + at(0, 1));
            let west = half * (c + at(0, -1));
            let north = half * (c + at(1, 0));
            let south = half * (c + at(-1, 0));
            let r = (i * m + j) * w;
            band[r + p] = ((((e + west) + north) + south) / h2).to_f64();
            if j > 0 {
                band[r + p - 1] = (-west / h2).to_f64();
            }
            if i > 0 {
                band[r] = (-south / h2).to_f64();
            }
        }
    }
    let l = cholesky_band(&band, m * m, p)?;
    let mut x = vec![f_const; m * m];
    solve_band(&l, m * m, p, &mut x);
    let mut u = vec![T::ZERO; n * n];
    for i in 0..m {
        for j in 0..m {
            u[(i + 1) * n + j + 1] = at(x[i * m + j]);
        }
    }
    Ok(u)
}

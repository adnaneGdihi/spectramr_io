//! SVD coil compression: `coil_compression.fit_svd_bases` and `apply_svd_bases`, the math under
//! `svd_coil_compression.SVDCoilCompressionOnInput`.
//!
//! The basis of a slice is the leading `K` left-singular vectors of its `(C, N)` coil-by-sample
//! matrix, i.e. the eigenvectors of `x x^H` with the `K` largest eigenvalues: one float64 Gram
//! (`linalg::gram`) and one Hermitian eigendecomposition (`linalg::Eigh`) serve both solvers.
//! The order is the owner's contract: `Solver::Svd` strongest first (`u[..., :K]`),
//! `Solver::Eigh` ascending, strongest last (`eigvecs[..., -K:]`).
//!
//! Phase: a singular vector is defined up to a unit factor. The owners return LAPACK's: `eigh`'s
//! vectors have a real first component (`zhetrd('L')`) of unspecified sign, `svd`'s (`gesdd`) have
//! no stated convention. Here the first component above `1e-12 max|v|` is real and positive. So
//! the eigh basis equals the owner's up to one sign per vector, and the svd basis up to one phase;
//! the subspace projector `B B^H` and the compressed energy per virtual coil do not depend on it.
//! Equivalence (`native/tests/test_linalg.py`): bases after phase alignment, projectors and
//! compressed data at the float32 rounding of the owner's Gram, for well separated spectra.
//! Peak memory: the Gram leaves (`linalg::gram`) and `S (K C)` complex values for `B^H`.

use super::super::core::error::{Error, Result};
use super::super::kernels::linalg::gram::gram_threads;
use super::super::kernels::linalg::mix::mix_threads;
use super::super::kernels::linalg::{C64, Eigh, Planes, PlanesMut, fix_phase};
use super::super::kernels::math::Real;
use super::super::masks::rules::centred;
use num_complex::Complex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Solver {
    Svd,
    Eigh,
}

impl Solver {
    /// The owner's `basis_solver` names, in its order.
    pub const NAMES: [&'static str; 2] = ["svd", "eigh"];
    const ALL: [Solver; 2] = [Solver::Svd, Solver::Eigh];

    /// `NAMES` as the owner's tuple prints: `('svd', 'eigh')`.
    pub fn names() -> String {
        let quoted: Vec<String> = Self::NAMES.iter().map(|n| format!("'{n}'")).collect();
        format!("({})", quoted.join(", "))
    }

    pub fn parse(name: &str) -> Result<Self> {
        match Self::NAMES.iter().position(|&n| n == name) {
            Some(i) => Ok(Self::ALL[i]),
            None => Err(Error::Value(format!(
                "unknown basis solver {name:?}; expected one of {}",
                Self::names()
            ))),
        }
    }
}

/// The centred calibration band's columns of a `(h, w)` slice: rows `h/2 - l/2 ..` when `l < h`.
pub fn band(h: usize, w: usize, lines: Option<usize>) -> std::ops::Range<usize> {
    let rows = centred(h, lines.unwrap_or(h));
    rows.start * w..rows.end * w
}

/// Per-slice bases `(S, C, K)` of `x` `(S, C, H, W)` into `bases`.
#[allow(clippy::too_many_arguments)]
pub fn fit_bases_threads<T: Real>(
    x: Planes<'_, T>,
    shape: (usize, usize, usize, usize),
    k: usize,
    lines: Option<usize>,
    solver: Solver,
    bases: &mut [Complex<T>],
    threads: usize,
) -> Result<()> {
    let (s, c, h, w) = shape;
    if k > c {
        return Err(Error::Value(format!(
            "num_virtual_coils={k} exceeds n_coils={c}"
        )));
    }
    if k == 0 || lines == Some(0) {
        return Err(Error::Value(
            "num_virtual_coils and calibration_lines must be >= 1".into(),
        ));
    }
    if bases.len() != s * c * k {
        return Err(Error::Value(format!(
            "bases has {} values, want ({s}, {c}, {k})",
            bases.len()
        )));
    }
    let mut g = vec![C64::default(); s * c * c];
    gram_threads(
        x,
        (s, c, h * w),
        band(h, w, lines),
        None,
        false,
        &mut g,
        threads,
    )?;
    let mut eigh = Eigh::new(c);
    let (mut lam, mut v) = (vec![0f64; c], vec![C64::default(); c * c]);
    for (gs, out) in g.chunks_exact(c * c).zip(bases.chunks_exact_mut(c * k)) {
        eigh.run(gs, &mut lam, &mut v)?;
        for j in 0..k {
            let col = match solver {
                Solver::Svd => c - 1 - j,
                Solver::Eigh => c - k + j,
            };
            fix_phase(&mut v, c, col, 1e-12);
            for row in 0..c {
                let z = v[row * c + col];
                out[row * k + j] = Complex::new(T::from_f64(z.re), T::from_f64(z.im));
            }
        }
    }
    Ok(())
}

/// `apply_svd_bases`: `y[s] = B[s]^H x[s]`, `x` `(S, C, N)` into `y` `(S, K, N)`, same layout.
pub fn apply_bases_threads<T: Real>(
    x: Planes<'_, T>,
    shape: (usize, usize, usize),
    bases: &[Complex<T>],
    k: usize,
    y: PlanesMut<'_, T>,
    threads: usize,
) -> Result<()> {
    let (s, c, n) = shape;
    if bases.len() != s * c * k {
        return Err(Error::Value(format!(
            "bases shape incompatible with (S={s}, C={c}): {} values for K={k}",
            bases.len()
        )));
    }
    let mut m = vec![Complex::new(T::ZERO, T::ZERO); s * k * c];
    for p in 0..s {
        for kk in 0..k {
            for ch in 0..c {
                let b = bases[(p * c + ch) * k + kk];
                m[(p * k + kk) * c + ch] = Complex::new(b.re, T::ZERO - b.im);
            }
        }
    }
    mix_threads(&m, true, x, (s, c, n), k, y, threads)
}

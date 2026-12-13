//! The calibration half of [`espirit_threads`](super::espirit_threads) for a caller that forms the
//! per-pixel matrices itself (the noise-covariance fit): the `(2k-1)^2 x C x C` correlation of the
//! kept calibration subspace, from the same Gram, eigh and backend as the maps. A child module so
//! the estimate's own private pieces stay private and `espirit.rs` gains one line.

use super::super::super::core::error::Result;
use super::super::super::kernels::backend::use_mkl;
use super::super::super::kernels::linalg::C64;
use super::super::super::kernels::linalg::gram::gram_threads;
use super::{CalibEigh, Espirit, Gram, correlation};
use num_complex::Complex;

/// `(R, keep)` of the ACS window `acs` `(C, ah, aw)`: the owner's kept right singular vectors
/// (above `sigma_threshold` times the largest) as the correlation `R[dy, dx, c, d]` whose 2-D DFT
/// is each pixel's Gram `M_q`.
pub fn calibration_correlation(
    acs: &[Complex<f32>],
    (c, ah, aw): (usize, usize, usize),
    e: &Espirit,
    threads: usize,
) -> Result<(Vec<C64>, usize)> {
    let mkl = use_mkl()?;
    #[cfg(feature = "mkl")]
    let solvers: (Gram, CalibEigh) = if mkl {
        (gram_threads::<f32>, super::subspace_mkl)
    } else {
        (gram_threads::<f32>, super::subspace_native)
    };
    #[cfg(not(feature = "mkl"))]
    let solvers: (Gram, CalibEigh) = {
        let _ = mkl;
        (gram_threads::<f32>, super::subspace_native)
    };
    correlation(acs, c, ah, aw, e, threads, solvers)
}

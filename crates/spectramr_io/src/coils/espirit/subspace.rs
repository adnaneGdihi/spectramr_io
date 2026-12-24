//! The subspace pieces of [`espirit_threads`](super::espirit_threads) as a child module, so the
//! estimate's own private pieces stay private: the calibration correlation for a caller that forms
//! the per-pixel matrices itself (the noise-covariance fit), from the same Gram, eigh and backend
//! as the maps, and one pixel's null-space projector and leading eigenvalues.

use super::super::super::core::error::Result;
use super::super::super::kernels::backend::use_mkl;
use super::super::super::kernels::linalg::gram::gram_threads;
use super::super::super::kernels::linalg::{C64, Eigh};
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

/// The full eigendecomposition of one pixel's `C x C` matrix, for the subspace outputs.
pub(super) struct PixelSubspace {
    eigh: Eigh,
    w: Vec<f64>,
    v: Vec<C64>,
}

impl PixelSubspace {
    pub fn new(c: usize) -> Self {
        Self {
            eigh: Eigh::new(c),
            w: vec![0.0; c],
            v: vec![C64::default(); c * c],
        }
    }

    /// `I - V V^H` of `m`'s eigenvectors at or above `threshold` into `null`; returns the leading
    /// and second eigenvalues.
    pub fn write(
        &mut self,
        m: &[C64],
        threshold: f64,
        null: &mut [Complex<f32>],
    ) -> Result<(f32, f32)> {
        self.eigh.run(m, &mut self.w, &mut self.v)?;
        let c = self.w.len();
        let from = self.w.partition_point(|&l| l < threshold);
        for (i, row) in null.chunks_exact_mut(c).enumerate() {
            for (j, o) in row.iter_mut().enumerate() {
                let mut p = C64::new(f64::from(u8::from(i == j)), 0.0);
                for k in from..c {
                    p -= self.v[i * c + k] * self.v[j * c + k].conj();
                }
                *o = Complex::new(p.re as f32, p.im as f32);
            }
        }
        Ok((self.w[c - 1] as f32, self.w[c - 2] as f32))
    }
}

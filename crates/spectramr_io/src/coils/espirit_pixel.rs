//! The per-pixel leading eigenpair of ESPIRiT's `C x C` matrices: `linalg::Eigh::top` (the
//! hand-written reduction with the top pair alone) or, under the MKL backend at `PIXEL_MKL_MIN`
//! coils or more, MKL `zheevr` for the top pair. The bound is static and measured (Sabine gen9, spike
//! 2026-12-08 and lane L6): MKL loses at 4 coils (0.4x) and wins at 16 (1.9x).

use super::super::core::error::Result;
use super::super::kernels::linalg::{C64, Eigh};

/// Fewest coils at which the per-pixel eigh runs on MKL under the MKL backend.
#[cfg(feature = "mkl")]
pub const PIXEL_MKL_MIN: usize = 8;

pub enum Pixel {
    Rust(Eigh, Vec<C64>),
    #[cfg(feature = "mkl")]
    Mkl(super::super::kernels::mkl::eigh::Top, Vec<C64>),
}

impl Pixel {
    /// The solver for `c` coils: MKL when `mkl` (the backend's answer) and `c >= PIXEL_MKL_MIN`.
    pub fn new(c: usize, mkl: bool) -> Result<Self> {
        #[cfg(feature = "mkl")]
        if mkl && c >= PIXEL_MKL_MIN {
            let t = super::super::kernels::mkl::eigh::Top::new(c, true)?;
            return Ok(Self::Mkl(t, vec![C64::default(); c]));
        }
        let _ = mkl;
        Ok(Self::Rust(Eigh::new(c), vec![C64::default(); c]))
    }

    /// The largest eigenvalue of the row-major Hermitian `m` and its eigenvector.
    pub fn top(&mut self, m: &[C64]) -> Result<(f64, &[C64])> {
        match self {
            Self::Rust(e, top) => {
                let l = e.top(m, top)?;
                Ok((l, top))
            }
            #[cfg(feature = "mkl")]
            Self::Mkl(t, top) => {
                let l = t.largest(m, top)?;
                Ok((l, top))
            }
        }
    }
}

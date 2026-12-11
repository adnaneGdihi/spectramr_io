//! The per-pixel leading eigenpair of ESPIRiT's `C x C` matrices, routed by coil count on a
//! static table measured on Sabine gen9 and gen10 (lane L6, `l6_bench pixel`, 2026-12-11):
//! - `C <= FULL_MAX`: the full decomposition (`linalg::Eigh::run`), which is faster for tiny
//!   matrices (top-only is 0.91-0.96x at 4 coils);
//! - otherwise `linalg::Eigh::top` (1.2x at 6 coils, 2.1-2.2x at 16, 2.9x at 32);
//! - under the MKL backend at `PIXEL_MKL_MIN` coils or more, MKL `zheevr` for the top pair
//!   (1.12-1.14x over `Eigh::top` at 16 coils, 1.6-1.7x at 32; 0.97x at 12).

use super::super::core::error::Result;
use super::super::kernels::linalg::{C64, Eigh};

/// Most coils for which the full decomposition is used.
pub const FULL_MAX: usize = 4;
/// Fewest coils at which the per-pixel eigh runs on MKL under the MKL backend.
#[cfg(feature = "mkl")]
pub const PIXEL_MKL_MIN: usize = 16;

pub enum Pixel {
    Full(Eigh, Vec<f64>, Vec<C64>, Vec<C64>),
    Top(Eigh, Vec<C64>),
    #[cfg(feature = "mkl")]
    Mkl(super::super::kernels::mkl::eigh::Top, Vec<C64>),
}

impl Pixel {
    /// The solver for `c` coils; `mkl` is the backend's answer.
    pub fn new(c: usize, mkl: bool) -> Result<Self> {
        #[cfg(feature = "mkl")]
        if mkl && c >= PIXEL_MKL_MIN {
            let t = super::super::kernels::mkl::eigh::Top::new(c, true)?;
            return Ok(Self::Mkl(t, vec![C64::default(); c]));
        }
        let _ = mkl;
        let z = vec![C64::default(); c];
        Ok(if c <= FULL_MAX {
            Self::Full(Eigh::new(c), vec![0.0; c], vec![C64::default(); c * c], z)
        } else {
            Self::Top(Eigh::new(c), z)
        })
    }

    /// The largest eigenvalue of the row-major Hermitian `m` and its eigenvector.
    pub fn top(&mut self, m: &[C64]) -> Result<(f64, &[C64])> {
        match self {
            Self::Full(e, lam, v, top) => {
                let c = lam.len();
                e.run(m, lam, v)?;
                for (ch, t) in top.iter_mut().enumerate() {
                    *t = v[ch * c + c - 1];
                }
                Ok((lam[c - 1], top))
            }
            Self::Top(e, top) => {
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

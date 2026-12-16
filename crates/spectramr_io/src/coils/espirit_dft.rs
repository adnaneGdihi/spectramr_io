//! ESPIRiT's per-pixel matrices along one image row: `M[qx] = sum_dx wx[qx, dx] T[dx]`, i.e. the
//! row-major product `(QB x span) . (span x C^2)` for a block of `QB` columns. Under the MKL
//! backend it is one sequential `zgemm` per block (1.14x on the whole estimate at 16 coils, 1.08x
//! at 8 on gen9; lane L8, `l8_bench espirit`); the hand-written loop keeps the summation order of
//! the original per-pixel accumulation, so the Rust backend is bitwise unchanged.

use super::super::core::error::{Error, Result};
use super::super::kernels::linalg::C64;

/// Columns per product: `QB C^2` float64 complex values stay in L2 at 16 coils (128 KiB).
pub const QB: usize = 32;

pub enum RowDft {
    Native,
    #[cfg(feature = "mkl")]
    Mkl(super::super::kernels::mkl::ffi::Gemm),
}

impl RowDft {
    /// `mkl` is the backend's answer; MKL must then open (it raises, never falls back).
    pub fn new(mkl: bool) -> Result<Self> {
        #[cfg(feature = "mkl")]
        if mkl {
            return Ok(Self::Mkl(super::super::kernels::mkl::lib()?.zgemm));
        }
        let _ = mkl;
        Ok(Self::Native)
    }

    /// `out[j] = sum_dx wx[j, dx] t[dx]` for the `n = wx.len() / span` columns of this block;
    /// `t` is `span x cc`, `out` `n x cc`, all row-major.
    pub fn apply(
        &self,
        wx: &[C64],
        t: &[C64],
        span: usize,
        cc: usize,
        out: &mut [C64],
    ) -> Result<()> {
        let n = wx.len() / span;
        if wx.len() != n * span || t.len() != span * cc || out.len() != n * cc {
            return Err(Error::Value(format!(
                "espirit row dft: wx {} t {} out {} for span {span}, {cc} entries",
                wx.len(),
                t.len(),
                out.len()
            )));
        }
        match self {
            Self::Native => {
                // A multiversioned planar form of this loop measured 2.5% slower on gen9 (L8).
                for (m, wrow) in out.chunks_exact_mut(cc).zip(wx.chunks_exact(span)) {
                    m.iter_mut().for_each(|z| *z = C64::default());
                    for (dx, &f) in wrow.iter().enumerate() {
                        for (z, &tv) in m.iter_mut().zip(&t[dx * cc..][..cc]) {
                            *z += f * tv;
                        }
                    }
                }
                Ok(())
            }
            #[cfg(feature = "mkl")]
            Self::Mkl(zgemm) => {
                use super::super::kernels::mkl::ffi::{NO_TRANS, ROW_MAJOR};
                let int = |v: usize| {
                    std::ffi::c_int::try_from(v)
                        .map_err(|_| Error::Value(format!("espirit row dft: {v} exceeds LP64")))
                };
                let (nn, kk, ccc) = (int(n)?, int(span)?, int(cc)?);
                let (one, zero) = (C64::new(1.0, 0.0), C64::new(0.0, 0.0));
                // SAFETY: `wx` is `n x span` (lda = span), `t` `span x cc` (ldb = cc), `out`
                // `n x cc` (ldc = cc), all complex128 as zgemm takes; beta = 0 never reads `out`.
                unsafe {
                    zgemm(
                        ROW_MAJOR,
                        NO_TRANS,
                        NO_TRANS,
                        nn,
                        ccc,
                        kk,
                        (&raw const one).cast(),
                        wx.as_ptr().cast(),
                        kk,
                        t.as_ptr().cast(),
                        ccc,
                        (&raw const zero).cast(),
                        out.as_mut_ptr().cast(),
                        ccc,
                    );
                }
                Ok(())
            }
        }
    }
}

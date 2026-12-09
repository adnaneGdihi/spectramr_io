//! The ESPIRiT calibration eigendecomposition by MKL: one sequential float64 `LAPACKE_zheevd`
//! (`jobz='V'`, `uplo='L'`, row-major), the contract of `linalg::Eigh::run`. Eigenvalues ascend
//! and match the hand-written ones to rounding; each eigenvector is LAPACK's up to its phase,
//! which ESPIRiT never reads (it keeps the projector `sum v v^H`). The per-pixel `C x C` eigh
//! stays hand-written: MKL is slower there (spike: 0.35x at 4 x 4).

use super::super::super::core::error::{Error, Result};
use super::super::linalg::C64;
use super::ffi::LAPACK_ROW_MAJOR;
use std::ffi::{c_char, c_int};

/// Eigenvalues of the `n x n` row-major Hermitian `a` (lower triangle read) into `w` ascending,
/// eigenvectors into the columns of `v`. Non-finite input raises, as the hand-written solver does.
pub fn eigh(a: &[C64], n: usize, w: &mut [f64], v: &mut [C64]) -> Result<()> {
    let m = super::lib()?;
    if a.len() != n * n || w.len() != n || v.len() != n * n {
        return Err(Error::Value(format!(
            "eigh of {n}x{n}: a {}, w {}, v {} elements",
            a.len(),
            w.len(),
            v.len()
        )));
    }
    let nn = c_int::try_from(n)
        .map_err(|_| Error::Value(format!("eigh: {n} exceeds MKL's LP64 integers")))?;
    for i in 0..n {
        for j in 0..=i {
            let x = a[i * n + j];
            if !(x.re.is_finite() && x.im.is_finite()) {
                return Err(Error::Value(
                    "eigh: the matrix holds a non-finite value".into(),
                ));
            }
        }
    }
    if n == 0 {
        return Ok(());
    }
    v.copy_from_slice(a);
    // SAFETY: `v` is `n x n` complex128 row-major (lda = n), `w` holds `n` float64; zheevd
    // overwrites `v` with the eigenvectors and allocates its own workspace.
    let info = unsafe {
        (m.zheevd)(
            LAPACK_ROW_MAJOR,
            b'V' as c_char,
            b'L' as c_char,
            nn,
            v.as_mut_ptr().cast(),
            nn,
            w.as_mut_ptr(),
        )
    };
    match info {
        0 => Ok(()),
        i if i > 0 => Err(Error::Value(format!(
            "eigh: MKL zheevd did not converge ({i} off-diagonal elements)"
        ))),
        i => Err(Error::Value(format!(
            "eigh: MKL zheevd refused argument {}",
            -i
        ))),
    }
}

//! Hermitian eigendecompositions by MKL `LAPACKE_zheevr_work` (MRRR, float64, sequential):
//! - [`eigh`]: every pair, the contract of `linalg::Eigh::run` (the ESPIRiT calibration eigh);
//! - [`Top`]: the largest pair only (`range = 'I'`, `il = iu = n`), with its workspace kept, for
//!   the per-pixel ESPIRiT eigh where only the leading vector is read.
//!
//! The row-major input is handed to LAPACK as column-major with `uplo = 'U'`, which reads the
//! same (lower row-major) triangle as the conjugate matrix: eigenvalues are unchanged and each
//! eigenvector comes back conjugated, which is undone on the copy out. Eigenvectors are LAPACK's
//! up to a phase, which ESPIRiT never reads (it keeps projectors, or references the phase to a
//! coil). Spike (Sabine gen9, 2026-12-08): 10x faster than the hand-written Jacobi at 144, 23x at
//! 576, 1.9x for the top pair at 16 x 16, but 0.4x at 4 x 4 (`coils::espirit` routes by size).

use super::super::super::core::error::{Error, Result};
use super::super::linalg::C64;
use super::ffi::HeevrWork;
use std::ffi::{c_char, c_int};

const COL_MAJOR: c_int = 102;

/// One size's `zheevr` with its workspace, for all pairs (`top = false`) or the largest only.
pub struct Top {
    n: usize,
    top: bool,
    f: HeevrWork,
    a: Vec<C64>,
    z: Vec<C64>,
    w: Vec<f64>,
    sup: Vec<c_int>,
    work: Vec<C64>,
    rwork: Vec<f64>,
    iwork: Vec<c_int>,
}

fn int(n: usize) -> Result<c_int> {
    c_int::try_from(n).map_err(|_| Error::Value(format!("eigh: {n} exceeds MKL's LP64 integers")))
}

impl Top {
    pub fn new(n: usize, top: bool) -> Result<Self> {
        let f = super::lib()?.zheevr;
        let cols = if top { 1 } else { n };
        let mut t = Self {
            n,
            top,
            f,
            a: vec![C64::default(); n * n],
            z: vec![C64::default(); n * cols.max(1)],
            w: vec![0.0; n.max(1)],
            sup: vec![0; 2 * n.max(1)],
            work: vec![C64::default(); 1],
            rwork: vec![0.0; 1],
            iwork: vec![0; 1],
        };
        if n > 0 {
            t.call(-1)?;
            t.work = vec![C64::default(); t.work[0].re as usize];
            t.rwork = vec![0.0; t.rwork[0] as usize];
            t.iwork = vec![0; t.iwork[0] as usize];
        }
        Ok(t)
    }

    /// `lwork = -1`: the workspace query.
    fn call(&mut self, lwork: c_int) -> Result<()> {
        let n = int(self.n)?;
        let (range, il) = if self.top { (b'I', n) } else { (b'A', 1) };
        let (lw, lr, li) = if lwork < 0 {
            (-1, -1, -1)
        } else {
            (
                int(self.work.len())?,
                int(self.rwork.len())?,
                int(self.iwork.len())?,
            )
        };
        let mut m: c_int = 0;
        // SAFETY: column-major `n x n` complex128 `a` (lda = n), `z` `n x m` (ldz = n), `w` and
        // `isuppz` sized for every pair; workspaces of the queried lengths (or one element for
        // the query itself).
        let info = unsafe {
            (self.f)(
                COL_MAJOR,
                b'V' as c_char,
                range as c_char,
                b'U' as c_char,
                n,
                self.a.as_mut_ptr().cast(),
                n,
                0.0,
                0.0,
                il,
                n,
                0.0,
                &mut m,
                self.w.as_mut_ptr(),
                self.z.as_mut_ptr().cast(),
                n,
                self.sup.as_mut_ptr(),
                self.work.as_mut_ptr().cast(),
                lw,
                self.rwork.as_mut_ptr(),
                lr,
                self.iwork.as_mut_ptr(),
                li,
            )
        };
        match info {
            0 => Ok(()),
            i if i > 0 => Err(Error::Value(format!(
                "eigh: MKL zheevr failed internally ({i})"
            ))),
            i => Err(Error::Value(format!(
                "eigh: MKL zheevr refused argument {}",
                -i
            ))),
        }
    }

    fn load(&mut self, a: &[C64]) -> Result<()> {
        let n = self.n;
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
        self.a.copy_from_slice(a);
        self.call(0)
    }

    /// The largest eigenvalue of the row-major Hermitian `a` (lower triangle read) and its
    /// eigenvector into `v` (`n` values).
    pub fn largest(&mut self, a: &[C64], v: &mut [C64]) -> Result<f64> {
        debug_assert!(self.top && a.len() == self.n * self.n && v.len() == self.n);
        self.load(a)?;
        for (o, z) in v.iter_mut().zip(&self.z) {
            *o = z.conj();
        }
        Ok(self.w[0])
    }
}

/// Eigenvalues of the `n x n` row-major Hermitian `a` (lower triangle read) into `w` ascending,
/// eigenvectors into the columns of `v`. Non-finite input raises, as the hand-written solver does.
pub fn eigh(a: &[C64], n: usize, w: &mut [f64], v: &mut [C64]) -> Result<()> {
    if a.len() != n * n || w.len() != n || v.len() != n * n {
        return Err(Error::Value(format!(
            "eigh of {n}x{n}: a {}, w {}, v {} elements",
            a.len(),
            w.len(),
            v.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    let mut t = Top::new(n, false)?;
    t.load(a)?;
    w.copy_from_slice(&t.w[..n]);
    for i in 0..n {
        for j in 0..n {
            v[i * n + j] = t.z[j * n + i].conj();
        }
    }
    Ok(())
}

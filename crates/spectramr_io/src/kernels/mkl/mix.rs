//! `linalg::mix` by MKL: per slice and per fixed `BLOCK`-column block, one sequential `cgemm`
//! (`zgemm` for float64), `Y = M X`. Complex data is multiplied in place (`ldb = ldc = post`);
//! the interleaved real layout is packed per block into a complex scratch and unpacked. Blocks do
//! not move with the thread count, so no GEMM call does; the result differs from the hand-written
//! tiles by the summation order over the coils. MKL's non-strict CBWR does not promise
//! independence from the buffers' alignment; `tests_mix` pins it at every 8-byte offset.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par;
use super::super::linalg::{Planes, PlanesMut, Row};
use super::super::math::Real;
use super::ffi::{Gemm, Mkl, NO_TRANS, ROW_MAJOR};
use num_complex::Complex;
use std::any::TypeId;
use std::ffi::c_int;

/// Columns per GEMM; measured flat from 1024 to 16384 on gen10 (`16 x 16` by `16 x 102400`).
pub const BLOCK: usize = 4096;

fn int(v: usize) -> Result<c_int> {
    c_int::try_from(v).map_err(|_| Error::Value(format!("mix: {v} exceeds MKL's LP64 integers")))
}

fn gemm<T: Real>(m: &Mkl) -> Result<Gemm> {
    if TypeId::of::<T>() == TypeId::of::<f32>() {
        Ok(m.cgemm)
    } else if TypeId::of::<T>() == TypeId::of::<f64>() {
        Ok(m.zgemm)
    } else {
        Err(Error::Value(
            "mix: MKL GEMM takes float32 or float64".into(),
        ))
    }
}

/// The output base, written by every thread at disjoint `(row, column block)` ranges.
#[derive(Clone, Copy)]
struct Out<T>(*mut T);
// SAFETY: each block's columns are written by exactly one thread (see `mix`).
unsafe impl<T> Send for Out<T> {}
unsafe impl<T> Sync for Out<T> {}

impl<T> Out<T> {
    /// A method, so a closure captures the `Sync` wrapper and not its raw field.
    fn ptr(&self) -> *mut T {
        self.0
    }
}

/// `y = M x` for `x` `(pre, C, post)` and `y` `(pre, K, post)` of one layout (checked by the
/// caller, as are the sizes, and that `pre`, `K` and `post` are non-zero).
pub(crate) fn mix<T: Real>(
    m: &[Complex<T>],
    per_slice: bool,
    x: Planes<'_, T>,
    (pre, c, post): (usize, usize, usize),
    k: usize,
    y: PlanesMut<'_, T>,
    threads: usize,
) -> Result<()> {
    let lib = super::lib()?;
    let gemm = gemm::<T>(lib)?;
    let (kk, cc, pp) = (int(k)?, int(c)?, int(post)?);
    let (complex, out) = match y {
        PlanesMut::Complex(d) => (true, Out(d.as_mut_ptr().cast::<T>())),
        PlanesMut::Pairs(d) => (false, Out(d.as_mut_ptr())),
    };
    let (one, zero) = (
        Complex::new(T::ONE, T::ZERO),
        Complex::new(T::ZERO, T::ZERO),
    );
    let bytes = pre * (c + k) * post * 2 * size_of::<T>();
    let t = scoped_par::threads_for(bytes, threads);
    let mut blocks = vec![0u8; post.div_ceil(BLOCK)];
    scoped_par::try_for_each_run(&mut blocks, 1, t, |first, run| -> Result<()> {
        let (mut xs, mut ys) = (Vec::new(), Vec::new());
        for b in first..first + run.len() {
            let q0 = b * BLOCK;
            let n = BLOCK.min(post - q0);
            let nn = int(n)?;
            for p in 0..pre {
                let mp = if per_slice {
                    &m[p * k * c..(p + 1) * k * c]
                } else {
                    m
                };
                let call = |xp: *const Complex<T>, ldb: c_int, yp: *mut Complex<T>, ldc: c_int| {
                    // SAFETY: `mp` is `K x C` (lda = C), `xp` `C x n` at stride `ldb`, `yp` `K x n`
                    // at stride `ldc`, all `Complex<T>` of the GEMM's precision; beta = 0 writes
                    // `yp` without reading it.
                    unsafe {
                        gemm(
                            ROW_MAJOR,
                            NO_TRANS,
                            NO_TRANS,
                            kk,
                            nn,
                            cc,
                            (&raw const one).cast(),
                            mp.as_ptr().cast(),
                            cc.max(1),
                            xp.cast(),
                            ldb,
                            (&raw const zero).cast(),
                            yp.cast(),
                            ldc,
                        )
                    }
                };
                match x {
                    Planes::Complex(xv) if complex => {
                        // SAFETY: `y` is `(pre, K, post)` complex; rows `p K..(p + 1) K`, columns
                        // `q0..q0 + n` belong to this block alone.
                        let yp = unsafe { out.ptr().cast::<Complex<T>>().add(p * k * post + q0) };
                        call(xv[p * c * post + q0..].as_ptr(), pp, yp, pp);
                    }
                    _ => {
                        xs.resize(c * n, Complex::new(T::ZERO, T::ZERO));
                        ys.resize(k * n, Complex::new(T::ZERO, T::ZERO));
                        for ch in 0..c {
                            let dst = &mut xs[ch * n..(ch + 1) * n];
                            match x.row(p, ch, c, post) {
                                Row::Pairs(re, im) => {
                                    for (d, (&a, &b)) in
                                        dst.iter_mut().zip(re[q0..].iter().zip(&im[q0..]))
                                    {
                                        *d = Complex::new(a, b);
                                    }
                                }
                                Row::Complex(_) => unreachable!("one layout per call"),
                            }
                        }
                        call(xs.as_ptr(), nn, ys.as_mut_ptr(), nn);
                        for r in 0..k {
                            let s = (p * 2 * k + 2 * r) * post + q0;
                            for (j, z) in ys[r * n..(r + 1) * n].iter().enumerate() {
                                // SAFETY: the re/im planes of output row `(p, r)` at this block's
                                // columns, written by this thread alone.
                                unsafe {
                                    *out.ptr().add(s + j) = z.re;
                                    *out.ptr().add(s + post + j) = z.im;
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    })
}

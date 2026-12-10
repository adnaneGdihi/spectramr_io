//! One `(slice, leaf)` unit of `linalg::gram` by MKL: the leaf's coil rows, masked columns kept,
//! widened to complex128, then one sequential `cblas_zherk` in float64 (owner decision: never
//! `cherk`). Leaves and their reduction order stay `linalg::gram`'s, so the result does not depend
//! on the thread count. It differs from the hand-written leaf by the summation order inside a leaf.

use super::super::super::core::error::{Error, Result};
use super::super::linalg::{C64, Planes, Row};
use super::super::math::Real;
use super::ffi::{LOWER, NO_TRANS, ROW_MAJOR};
use std::ffi::c_int;
use std::ops::Range;

fn int(v: usize) -> Result<c_int> {
    c_int::try_from(v).map_err(|_| Error::Value(format!("gram: {v} exceeds MKL's LP64 integers")))
}

/// The packed lower triangle (row `i`, `j <= i`) of `X X^H` over `span` of slice `p` into `slot`.
/// `scratch` grows to `C k + C^2` complex128 for `k` kept columns and is reused across leaves.
#[allow(clippy::too_many_arguments)]
pub fn leaf<T: Real>(
    x: Planes<'_, T>,
    p: usize,
    c: usize,
    post: usize,
    span: Range<usize>,
    mask: Option<&[u8]>,
    slot: &mut [C64],
    scratch: &mut Vec<C64>,
) -> Result<()> {
    let m = super::lib()?;
    let keep = |q: &usize| mask.is_none_or(|v| v[*q] != 0);
    let k = match mask {
        None => span.len(),
        Some(_) => span.clone().filter(keep).count(),
    };
    let need = c * k + c * c;
    if scratch.len() < need {
        scratch.resize(need, C64::default());
    }
    let (a, g) = scratch[..need].split_at_mut(c * k);
    for i in 0..c {
        let dst = &mut a[i * k..(i + 1) * k];
        match x.row(p, i, c, post) {
            Row::Complex(r) => {
                for (d, q) in dst.iter_mut().zip(span.clone().filter(keep)) {
                    *d = C64::new(r[q].re.to_f64(), r[q].im.to_f64());
                }
            }
            Row::Pairs(re, im) => {
                for (d, q) in dst.iter_mut().zip(span.clone().filter(keep)) {
                    *d = C64::new(re[q].to_f64(), im[q].to_f64());
                }
            }
        }
    }
    if k == 0 {
        g.fill(C64::default());
    } else {
        let (n, kk) = (int(c)?, int(k)?);
        // SAFETY: `a` is `c x k` row-major (lda = k), `g` is `c x c` (ldc = c), both complex128;
        // beta = 0 writes the lower triangle of `g` without reading it.
        unsafe {
            (m.zherk)(
                ROW_MAJOR,
                LOWER,
                NO_TRANS,
                n,
                kk,
                1.0,
                a.as_ptr().cast(),
                kk,
                0.0,
                g.as_mut_ptr().cast(),
                n,
            );
        }
    }
    let mut s = 0;
    for i in 0..c {
        slot[s..s + i + 1].copy_from_slice(&g[i * c..i * c + i + 1]);
        s += i + 1;
    }
    Ok(())
}

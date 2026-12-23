//! A coil mixing `y[p, k, q] = sum_c M[k, c] x[p, c, q]`: `coil_basis.whiten_coils` (one `C x C`
//! whitener, `einsum("ij,...jhw->...ihw")`) and `coil_compression.apply_svd_bases` (one `K x C`
//! matrix per slice, `bmm(bases^H, x)`).
//!
//! The owners run complex64 GEMM (MKL `cgemm`) with float32 accumulation; this sums the coils in
//! coil order in the data dtype, so it agrees with them to the rounding of a `C`-term sum, not
//! bitwise (`native/tests/test_linalg.py` bounds it). Each output element is computed by the same
//! sequence whatever the thread count or the split. The columns are processed in [`TILE`]-wide
//! tiles split into real and imaginary arrays; within a tile, blocks of 4 output rows by [`W`]
//! columns accumulate in registers over every coil (`block`), so each input value is loaded once
//! per 4 outputs. Scratch per thread: `(C + K) x TILE` complex values (16 KiB at 16 coils).

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par;
use super::super::math::Real;
use super::{Planes, PlanesMut};
use multiversion::multiversion;
use num_complex::Complex;

pub const TILE: usize = 64;
const W: usize = 16;

/// `R` output rows by `W` columns over all `c` coils: `m` `(R, c)`, `x` coil `ch` at `ch * TILE`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn block<T: Real, const R: usize>(m: &[Complex<T>], c: usize, xr: &[T], xi: &[T], out: &mut [T]) {
    let (mut ar, mut ai) = ([[T::ZERO; W]; R], [[T::ZERO; W]; R]);
    for ch in 0..c {
        let (r, i) = (&xr[ch * TILE..][..W], &xi[ch * TILE..][..W]);
        for row in 0..R {
            let z = m[row * c + ch];
            for j in 0..W {
                ar[row][j] = ar[row][j] + (z.re * r[j] - z.im * i[j]);
                ai[row][j] = ai[row][j] + (z.re * i[j] + z.im * r[j]);
            }
        }
    }
    for row in 0..R {
        out[2 * row * TILE..][..W].copy_from_slice(&ar[row]);
        out[(2 * row + 1) * TILE..][..W].copy_from_slice(&ai[row]);
    }
}

/// One output row segment: its real and imaginary destination.
enum Seg<'a, T> {
    Complex(&'a mut [Complex<T>]),
    Pairs(&'a mut [T], &'a mut [T]),
}

/// `y = M x` for `x` `(pre, C, post)`, `m` `(K, C)` shared or `(pre, K, C)` per slice
/// (`per_slice`), into `y` `(pre, K, post)` of the same layout as `x`. Under the MKL backend
/// (`kernels::backend`) each fixed column block is one MKL `cgemm` (`zgemm` for float64,
/// `mkl::mix`), and a required MKL that cannot open raises.
pub fn mix_threads<T: Real>(
    m: &[Complex<T>],
    per_slice: bool,
    x: Planes<'_, T>,
    shape: (usize, usize, usize),
    k: usize,
    y: PlanesMut<'_, T>,
    threads: usize,
) -> Result<()> {
    #[cfg(feature = "mkl")]
    if super::super::backend::use_mkl()? {
        if !check(m, per_slice, &x, shape, k, &y)? {
            return Ok(());
        }
        return super::super::mkl::mix::mix(m, per_slice, x, shape, k, y, threads);
    }
    #[cfg(not(feature = "mkl"))]
    super::super::backend::use_mkl()?;
    mix_native(m, per_slice, x, shape, k, y, threads)
}

/// [`mix_threads`] on the hand-written tiles: the reference the MKL build is measured against
/// until the owner re-pins its digests.
#[cfg(feature = "mkl")]
pub fn mix_threads_native<T: Real>(
    m: &[Complex<T>],
    per_slice: bool,
    x: Planes<'_, T>,
    shape: (usize, usize, usize),
    k: usize,
    y: PlanesMut<'_, T>,
    threads: usize,
) -> Result<()> {
    mix_native(m, per_slice, x, shape, k, y, threads)
}

/// Shapes and layouts; `false` when there is nothing to compute.
fn check<T>(
    m: &[Complex<T>],
    per_slice: bool,
    x: &Planes<'_, T>,
    (pre, c, post): (usize, usize, usize),
    k: usize,
    y: &PlanesMut<'_, T>,
) -> Result<bool> {
    x.check(pre, c, post)?;
    y.check(pre, k, post)?;
    if m.len() != if per_slice { pre * k * c } else { k * c } {
        return Err(Error::Value(format!(
            "mix: matrix of {} values is not ({}{k}, {c})",
            m.len(),
            if per_slice {
                format!("{pre}, ")
            } else {
                String::new()
            }
        )));
    }
    if matches!(
        (x, y),
        (Planes::Complex(_), PlanesMut::Pairs(_)) | (Planes::Pairs(_), PlanesMut::Complex(_))
    ) {
        return Err(Error::Value("mix: input and output layouts differ".into()));
    }
    Ok(pre != 0 && k != 0 && post != 0)
}

fn mix_native<T: Real>(
    m: &[Complex<T>],
    per_slice: bool,
    x: Planes<'_, T>,
    shape: (usize, usize, usize),
    k: usize,
    y: PlanesMut<'_, T>,
    threads: usize,
) -> Result<()> {
    if !check(m, per_slice, &x, shape, k, &y)? {
        return Ok(());
    }
    let (pre, c, post) = shape;
    let bytes = pre * (c + k) * post * 2 * std::mem::size_of::<T>();
    let t = scoped_par::threads_for(bytes, threads);
    let span = post.div_ceil(t).div_ceil(TILE).max(1) * TILE;
    let parts = post.div_ceil(span);
    // Every output row cut at the same column boundaries; part `j` gets segment `j` of every row.
    let mut work: Vec<Vec<(usize, Seg<'_, T>)>> = (0..parts).map(|_| Vec::new()).collect();
    match y {
        PlanesMut::Complex(d) => {
            for mut r in d.chunks_exact_mut(post) {
                for (j, w) in work.iter_mut().enumerate() {
                    let n = span.min(r.len());
                    let (head, tail) = std::mem::take(&mut r).split_at_mut(n);
                    w.push((j * span, Seg::Complex(head)));
                    r = tail;
                }
            }
        }
        PlanesMut::Pairs(d) => {
            for pair in d.chunks_exact_mut(2 * post) {
                let (mut re, mut im) = pair.split_at_mut(post);
                for (j, w) in work.iter_mut().enumerate() {
                    let n = span.min(re.len());
                    let (rh, rt) = std::mem::take(&mut re).split_at_mut(n);
                    let (ih, it) = std::mem::take(&mut im).split_at_mut(n);
                    w.push((j * span, Seg::Pairs(rh, ih)));
                    (re, im) = (rt, it);
                }
            }
        }
    }
    scoped_par::try_for_each_run(&mut work, 1, t, |_, run| -> Result<()> {
        let mut acc = vec![T::ZERO; 2 * k * TILE];
        let mut xs = vec![T::ZERO; 2 * c * TILE];
        for segs in run.iter_mut() {
            for p in 0..pre {
                let mrow = if per_slice {
                    &m[p * k * c..(p + 1) * k * c]
                } else {
                    m
                };
                let rows = &mut segs[p * k..(p + 1) * k];
                let (q0, len) = (rows[0].0, seg_len(&rows[0].1));
                for t0 in (0..len).step_by(TILE) {
                    let n = TILE.min(len - t0);
                    let (xr, xi) = xs.split_at_mut(c * TILE);
                    if n < TILE {
                        xr.fill(T::ZERO);
                        xi.fill(T::ZERO);
                    }
                    for ch in 0..c {
                        let (r, i) = (&mut xr[ch * TILE..][..n], &mut xi[ch * TILE..][..n]);
                        load(x.row(p, ch, c, post), q0 + t0, r, i);
                    }
                    for q in (0..n).step_by(W) {
                        let (r, i) = (&xr[q..], &xi[q..]);
                        let mut kk = 0;
                        while kk < k {
                            let (mk, out) = (&mrow[kk * c..], &mut acc[2 * kk * TILE + q..]);
                            if k - kk >= 4 {
                                block::<T, 4>(mk, c, r, i, out);
                                kk += 4;
                            } else {
                                block::<T, 1>(mk, c, r, i, out);
                                kk += 1;
                            }
                        }
                    }
                    for (kk, row) in rows.iter_mut().enumerate() {
                        let (ar, ai) = acc[2 * kk * TILE..2 * (kk + 1) * TILE].split_at(TILE);
                        store(&mut row.1, t0, &ar[..n], &ai[..n]);
                    }
                }
            }
        }
        Ok(())
    })
}

fn seg_len<T>(s: &Seg<'_, T>) -> usize {
    match s {
        Seg::Complex(d) => d.len(),
        Seg::Pairs(r, _) => r.len(),
    }
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn load<T: Real>(r: super::Row<'_, T>, q: usize, xr: &mut [T], xi: &mut [T]) {
    match r {
        super::Row::Complex(x) => {
            for ((a, b), z) in xr.iter_mut().zip(xi.iter_mut()).zip(&x[q..]) {
                (*a, *b) = (z.re, z.im);
            }
        }
        super::Row::Pairs(re, im) => {
            xr.copy_from_slice(&re[q..q + xr.len()]);
            xi.copy_from_slice(&im[q..q + xi.len()]);
        }
    }
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn store<T: Real>(s: &mut Seg<'_, T>, at: usize, ar: &[T], ai: &[T]) {
    match s {
        Seg::Complex(d) => {
            for ((z, &a), &b) in d[at..].iter_mut().zip(ar).zip(ai) {
                *z = Complex::new(a, b);
            }
        }
        Seg::Pairs(re, im) => {
            re[at..at + ar.len()].copy_from_slice(ar);
            im[at..at + ai.len()].copy_from_slice(ai);
        }
    }
}

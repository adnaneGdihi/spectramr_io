//! The power iteration of `power_iter` on a band of rows of one slice: the covariance planes, their
//! box filter, and the steps of one image row at a time over arrays of its pixels.
//!
//! `R = box(x x^H)` is Hermitian and kept as `C^2` real planes: row `i` of its lower triangle starts
//! at plane `i^2`, with `R_ij` at `i^2 + 2j` (real) and `i^2 + 2j + 1` (imaginary) for `j < i`, and
//! `R_ii` at `i^2 + 2i`. The device kernels use the same planes.

use super::super::core::error::Result;
use super::super::kernels::conv::{ExtendMode, correlate1d_threads};
use super::super::kernels::math::Real;
use super::power_iter::{BLIND, PowerIter, Slice, reach};
use multiversion::multiversion;
use num_complex::Complex;
use std::ops::Range;

/// One band: the slice's coil images `(C, H, W)`, its reference, the rows, and each coil's part
/// of the maps.
pub(super) struct Band<'a, T> {
    pub x: &'a [Complex<T>],
    pub slice: &'a Slice,
    pub rows: Range<usize>,
    pub maps: Vec<&'a mut [Complex<T>]>,
}

/// `C` rows of `w` complex values, real and imaginary parts apart.
struct Rows<T> {
    re: Vec<T>,
    im: Vec<T>,
}

impl<T: Real> Rows<T> {
    fn new(n: usize) -> Self {
        Self {
            re: vec![T::ZERO; n],
            im: vec![T::ZERO; n],
        }
    }
}

/// The maps of one band.
pub(super) fn band<T: Real>(b: Band<'_, T>, [c, h, w]: [usize; 3], p: &PowerIter) -> Result<()> {
    let Band {
        x,
        slice,
        rows,
        mut maps,
    } = b;
    let wide = reach(&rows, h, p.kernel_size);
    let plane = wide.len() * w;
    let mut cov = vec![T::ZERO; c * c * plane];
    let part = |i: usize| &x[(i * h + wide.start) * w..][..plane];
    let scale = T::from_f64(slice.scale);
    for i in 0..c {
        let row = &mut cov[i * i * plane..][..(2 * i + 1) * plane];
        let (pairs, own) = row.split_at_mut(2 * i * plane);
        for (j, m) in pairs.chunks_exact_mut(2 * plane).enumerate() {
            let (re, im) = m.split_at_mut(plane);
            products(part(i), part(j), scale, re, im);
        }
        energy(part(i), scale, own);
    }
    let weights = vec![1.0 / p.kernel_size as f64; p.kernel_size];
    let dims = [c * c, wide.len(), w];
    for axis in [2, 1] {
        let zero = ExtendMode::Constant(0.0);
        correlate1d_threads(None, &mut cov, &dims, axis, &weights, zero, 1)?;
    }
    let to_t = |v: f64| T::from_f64(v);
    let r: Vec<Complex<T>> = (slice.reference.iter())
        .map(|z| Complex::new(to_t(z.re), to_t(z.im)))
        .collect();
    let (mut v, mut u) = (Rows::new(c * w), Rows::new(c * w));
    let mut own = Rows::new(w);
    for y in rows.clone() {
        let at = |q: usize| &cov[(q * wide.len() + y - wide.start) * w..][..w];
        for i in 0..c {
            v.re[i * w..][..w].fill(r[i].re);
            v.im[i * w..][..w].fill(r[i].im);
        }
        for it in 0..p.num_iter {
            apply(&at, (c, w), &v, &mut u, &mut own);
            norms(&u, w, &mut own.re);
            if it == 0 {
                restart_blind(&at, (c, w), &mut u, &mut own.re);
            }
            own.re.iter_mut().for_each(|n| *n = inverse_root(*n));
            scaled(&u, &own.re, &mut v);
        }
        turn(&v, &r, w, &mut own);
        let line = (y - rows.start) * w;
        for (i, m) in maps.iter_mut().enumerate() {
            let (vr, vi) = (&v.re[i * w..][..w], &v.im[i * w..][..w]);
            write(vr, vi, &own.re, &own.im, &mut m[line..][..w]);
        }
    }
    Ok(())
}

/// `1 / sqrt(n)`, and 0 for 0: a pixel without signal has no direction.
#[inline(always)]
fn inverse_root<T: Real>(n: T) -> T {
    if n == T::ZERO {
        T::ZERO
    } else {
        T::ONE / n.sqrt()
    }
}

/// `(s a) conj(s b)` per pixel.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2"))]
fn products<T: Real>(a: &[Complex<T>], b: &[Complex<T>], s: T, re: &mut [T], im: &mut [T]) {
    for (((a, b), re), im) in a.iter().zip(b).zip(re).zip(im) {
        let (ar, ai, br, bi) = (a.re * s, a.im * s, b.re * s, b.im * s);
        *re = ar * br + ai * bi;
        *im = ai * br - ar * bi;
    }
}

/// `|s a|^2` per pixel.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2"))]
fn energy<T: Real>(a: &[Complex<T>], s: T, out: &mut [T]) {
    for (a, o) in a.iter().zip(out) {
        let (ar, ai) = (a.re * s, a.im * s);
        *o = ar * ar + ai * ai;
    }
}

/// `u = R v` for one row of `w` pixels; `at(q)` is the row of plane `q`. Row `i` of the lower
/// triangle adds `R_ij v_j` to `u_i` and `conj(R_ij) v_i` to `u_j`; `own` holds `u_i` meanwhile.
fn apply<'a, T: Real>(
    at: &impl Fn(usize) -> &'a [T],
    (c, w): (usize, usize),
    v: &Rows<T>,
    u: &mut Rows<T>,
    own: &mut Rows<T>,
) {
    for i in 0..c {
        own.re.fill(T::ZERO);
        own.im.fill(T::ZERO);
        let vi = (&v.re[i * w..][..w], &v.im[i * w..][..w]);
        for j in 0..i {
            let m = (at(i * i + 2 * j), at(i * i + 2 * j + 1));
            let vj = (&v.re[j * w..][..w], &v.im[j * w..][..w]);
            let uj = (&mut u.re[j * w..][..w], &mut u.im[j * w..][..w]);
            pair(m, vj, vi, (&mut own.re, &mut own.im), uj);
        }
        let ui = (&mut u.re[i * w..][..w], &mut u.im[i * w..][..w]);
        diagonal(at(i * i + 2 * i), vi, (&own.re, &own.im), ui);
    }
}

type Pair<'a, T> = (&'a [T], &'a [T]);
type PairMut<'a, T> = (&'a mut [T], &'a mut [T]);

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2"))]
fn pair<T: Real>(
    m: Pair<'_, T>,
    vj: Pair<'_, T>,
    vi: Pair<'_, T>,
    ui: PairMut<'_, T>,
    uj: PairMut<'_, T>,
) {
    let n = m.0.len();
    let (a, b) = (&m.0[..n], &m.1[..n]);
    let (jr, ji, ir, ii) = (&vj.0[..n], &vj.1[..n], &vi.0[..n], &vi.1[..n]);
    let (oir, oii) = (&mut ui.0[..n], &mut ui.1[..n]);
    let (ojr, oji) = (&mut uj.0[..n], &mut uj.1[..n]);
    for q in 0..n {
        oir[q] = oir[q] + (a[q] * jr[q] - b[q] * ji[q]);
        oii[q] = oii[q] + (a[q] * ji[q] + b[q] * jr[q]);
        ojr[q] = ojr[q] + (a[q] * ir[q] + b[q] * ii[q]);
        oji[q] = oji[q] + (a[q] * ii[q] - b[q] * ir[q]);
    }
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2"))]
fn diagonal<T: Real>(d: &[T], v: Pair<'_, T>, sum: Pair<'_, T>, u: PairMut<'_, T>) {
    let n = d.len();
    let (vr, vi, sr, si) = (&v.0[..n], &v.1[..n], &sum.0[..n], &sum.1[..n]);
    let (ur, ui) = (&mut u.0[..n], &mut u.1[..n]);
    for q in 0..n {
        ur[q] = sr[q] + d[q] * vr[q];
        ui[q] = si[q] + d[q] * vi[q];
    }
}

/// `sum_i |u_i|^2` per pixel.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2"))]
fn norms<T: Real>(u: &Rows<T>, w: usize, out: &mut [T]) {
    out.fill(T::ZERO);
    for (re, im) in u.re.chunks_exact(w).zip(u.im.chunks_exact(w)) {
        for ((o, a), b) in out.iter_mut().zip(re).zip(im) {
            *o = *o + (*a * *a + *b * *b);
        }
    }
}

/// `v_i = u_i inv` per pixel.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2"))]
fn scaled<T: Real>(u: &Rows<T>, inv: &[T], v: &mut Rows<T>) {
    for (from, to) in [(&u.re, &mut v.re), (&u.im, &mut v.im)] {
        for (a, o) in from
            .chunks_exact(inv.len())
            .zip(to.chunks_exact_mut(inv.len()))
        {
            for ((o, a), s) in o.iter_mut().zip(a).zip(inv) {
                *o = *a * *s;
            }
        }
    }
}

/// Where `n = ||R r||^2` is at most `BLIND tr(R)^2`: `u` becomes the column of `R` of the first
/// strongest coil, and `n` its squared norm.
fn restart_blind<'a, T: Real>(
    at: &impl Fn(usize) -> &'a [T],
    (c, w): (usize, usize),
    u: &mut Rows<T>,
    n: &mut [T],
) {
    let blind = T::from_f64(BLIND);
    for q in 0..w {
        let d = |i: usize| at(i * i + 2 * i)[q];
        let trace = (0..c).fold(T::ZERO, |a, i| a + d(i));
        if !(trace > T::ZERO && n[q] <= blind * (trace * trace)) {
            continue;
        }
        let k = (1..c).fold(0, |k, i| if d(i) > d(k) { i } else { k });
        n[q] = T::ZERO;
        for i in 0..c {
            let (hi, lo) = (i.max(k), i.min(k));
            let (a, b) = match i == k {
                true => (d(k), T::ZERO),
                false => (at(hi * hi + 2 * lo)[q], at(hi * hi + 2 * lo + 1)[q]),
            };
            let b = if i < k { T::ZERO - b } else { b };
            (u.re[i * w + q], u.im[i * w + q]) = (a, b);
            n[q] = n[q] + (a * a + b * b);
        }
    }
}

/// The unit phase factor `conj(r^H v) / |r^H v|` per pixel into `out`; 1 where `r^H v = 0`.
fn turn<T: Real>(v: &Rows<T>, r: &[Complex<T>], w: usize, out: &mut Rows<T>) {
    out.re.fill(T::ZERO);
    out.im.fill(T::ZERO);
    for (i, r) in r.iter().enumerate() {
        let (vr, vi) = (&v.re[i * w..][..w], &v.im[i * w..][..w]);
        for q in 0..w {
            out.re[q] = out.re[q] + (vr[q] * r.re + vi[q] * r.im);
            out.im[q] = out.im[q] + (vi[q] * r.re - vr[q] * r.im);
        }
    }
    for (a, b) in out.re.iter_mut().zip(out.im.iter_mut()) {
        let m = *a * *a + *b * *b;
        if m == T::ZERO {
            (*a, *b) = (T::ONE, T::ZERO);
        } else {
            let s = T::ONE / m.sqrt();
            (*a, *b) = (*a * s, T::ZERO - *b * s);
        }
    }
}

fn write<T: Real>(vr: &[T], vi: &[T], a: &[T], b: &[T], out: &mut [Complex<T>]) {
    for q in 0..out.len() {
        out[q] = Complex::new(vr[q] * a[q] - vi[q] * b[q], vr[q] * b[q] + vi[q] * a[q]);
    }
}

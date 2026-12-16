//! The unmasked Gram leaf of [`gram`](super::gram), register-tiled and bitwise equal to the
//! pair-by-pair loop it replaces.
//!
//! Every pair `(i, j)` keeps the reference's arithmetic: four float64 lanes, lane `l` taking the
//! columns `q` with `(q - span.start) % 4 == l` in increasing order, each term added as
//! `p r + q s` (real) and `q r - p s` (imaginary) with no fused multiply-add, the lanes summed
//! `(0 + 1) + (2 + 3)` at the end. Only the loads are shared: the leaf is cut into [`SUB`]-column
//! blocks converted once to planar float64 (exact), and a 2 x 2 block of pairs is accumulated per
//! pass, so each converted value is read by two pairs instead of one. The pad of a last partial
//! quad is `+0`, which leaves a lane that never holds `-0` unchanged. Scratch per thread:
//! `2 C SUB` float64 (32 KiB at 16 coils) and `C (C + 1) / 2` lane accumulators.

use super::super::math::Real;
use super::{C64, Planes, Row};
use multiversion::multiversion;
use std::cell::RefCell;
use std::ops::Range;

/// Columns converted to planar float64 at a time; a multiple of 4 so lanes keep their columns.
pub const SUB: usize = 128;

/// The four real lanes and four imaginary lanes of one pair.
type Lanes = [[f64; 4]; 2];

thread_local! {
    static SCRATCH: RefCell<(Vec<f64>, Vec<Lanes>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

/// Index of pair `(i, j)`, `j <= i`, in the packed lower triangle.
#[inline(always)]
fn tri(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}

/// Columns `a .. a + n` of `row` into `re`, `im` (float64), zero up to `re.len()`.
fn fill<T: Real>(row: Row<'_, T>, a: usize, n: usize, re: &mut [f64], im: &mut [f64]) {
    match row {
        Row::Complex(x) => {
            for ((r, i), z) in re.iter_mut().zip(im.iter_mut()).zip(&x[a..a + n]) {
                *r = z.re.to_f64();
                *i = z.im.to_f64();
            }
        }
        Row::Pairs(xr, xi) => {
            for (r, v) in re.iter_mut().zip(&xr[a..a + n]) {
                *r = v.to_f64();
            }
            for (i, v) in im.iter_mut().zip(&xi[a..a + n]) {
                *i = v.to_f64();
            }
        }
    }
    re[n..].fill(0.0);
    im[n..].fill(0.0);
}

/// Pairs `(i0 + a, j0 + b)` for `a, b < 2` over `nq` columns of `buf`; a pair outside the
/// triangle (`j > i` or `i >= c`) is computed on a clamped row and discarded.
#[inline(always)]
fn tile(buf: &[f64], c: usize, nq: usize, i0: usize, j0: usize, acc: &mut [Lanes]) {
    let ok = |i: usize, j: usize| i < c && j <= i;
    let rows = |r: usize| {
        let r = r.min(c - 1);
        (&buf[2 * r * SUB..][..nq], &buf[(2 * r + 1) * SUB..][..nq])
    };
    let xi = [rows(i0), rows(i0 + 1)];
    let xj = [rows(j0), rows(j0 + 1)];
    let mut a = [[[[0f64; 4]; 2]; 2]; 2];
    for di in 0..2 {
        for dj in 0..2 {
            if ok(i0 + di, j0 + dj) {
                a[di][dj] = acc[tri(i0 + di, j0 + dj)];
            }
        }
    }
    for q in (0..nq).step_by(4) {
        let ld = |s: &[f64]| -> [f64; 4] { [s[q], s[q + 1], s[q + 2], s[q + 3]] };
        let (ir, ii) = ([ld(xi[0].0), ld(xi[1].0)], [ld(xi[0].1), ld(xi[1].1)]);
        let (jr, ji) = ([ld(xj[0].0), ld(xj[1].0)], [ld(xj[0].1), ld(xj[1].1)]);
        for di in 0..2 {
            for dj in 0..2 {
                for l in 0..4 {
                    let (p, s0, r, s) = (ir[di][l], ii[di][l], jr[dj][l], ji[dj][l]);
                    a[di][dj][0][l] += p * r + s0 * s;
                    a[di][dj][1][l] += s0 * r - p * s;
                }
            }
        }
    }
    for di in 0..2 {
        for dj in 0..2 {
            if ok(i0 + di, j0 + dj) {
                acc[tri(i0 + di, j0 + dj)] = a[di][dj];
            }
        }
    }
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn accumulate(buf: &[f64], c: usize, nq: usize, acc: &mut [Lanes]) {
    for i0 in (0..c).step_by(2) {
        for j0 in (0..=i0).step_by(2) {
            tile(buf, c, nq, i0, j0, acc);
        }
    }
}

/// The packed lower triangle of slice `p`'s Gram over `span` into `slot`, no mask.
pub fn leaf<T: Real>(
    x: Planes<'_, T>,
    p: usize,
    c: usize,
    post: usize,
    span: Range<usize>,
    slot: &mut [C64],
) {
    if c == 0 {
        return;
    }
    SCRATCH.with(|s| {
        let (buf, acc) = &mut *s.borrow_mut();
        buf.resize(2 * c * SUB, 0.0);
        acc.clear();
        acc.resize(c * (c + 1) / 2, [[0.0; 4]; 2]);
        let mut a = span.start;
        while a < span.end {
            let n = SUB.min(span.end - a);
            let nq = n.div_ceil(4) * 4;
            for i in 0..c {
                let (re, rest) = buf[2 * i * SUB..].split_at_mut(SUB);
                fill(x.row(p, i, c, post), a, n, &mut re[..nq], &mut rest[..nq]);
            }
            accumulate(buf, c, nq, acc);
            a += n;
        }
        for (o, l) in slot.iter_mut().zip(acc.iter()) {
            *o = C64::new(
                (l[0][0] + l[0][1]) + (l[0][2] + l[0][3]),
                (l[1][0] + l[1][1]) + (l[1][2] + l[1][3]),
            );
        }
    });
}

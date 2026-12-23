//! The host Hankel lift, its pseudo-inverse and `H^H H` from the samples: for coils `c, c'` and taps `d, d'` it is the sum of
//! `conj(x_c[p + d]) x_c'[p + d']` over the window positions `p`, a box of the lag product
//! `conj(x_c[u]) x_c'[u + d' - d]`. One summed table per coil pair and lag gives every box, so the
//! work does not grow with the number of positions.

use super::dense::Hankel;
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_owned, try_for_each_run};
use crate::kernels::linalg::C64;
use crate::solvers::space::C32;

/// The lower block triangle `c' <= c` of one item into `gram (n, n)`, row-major, and the upper
/// one as its conjugate.
pub fn gram(g: &Hankel, x: &[C32], gram: &mut [C64], threads: usize) -> Result<()> {
    let ((kh, kw), (ph, pw)) = (g.kernel, (g.h - g.kernel.0 + 1, g.w - g.kernel.1 + 1));
    let taps = kh * kw;
    let n = g.coils * taps;
    let pairs: Vec<(usize, usize)> = (0..g.coils)
        .flat_map(|a| (0..=a).map(move |b| (a, b)))
        .collect();
    let mut blocks = vec![C64::default(); pairs.len() * taps * taps];
    let work = 8 * pairs.len() * (2 * kh - 1) * (2 * kw - 1) * g.h * g.w;
    let jobs: Vec<_> = blocks.chunks_mut(taps * taps).zip(&pairs).collect();
    try_for_each_owned(jobs, threads_for(16 * work, threads), |(out, &(a, b))| {
        let plane = |c: usize| &x[c * g.h * g.w..][..g.h * g.w];
        block(g, (plane(a), plane(b)), a == b, (ph, pw), out);
        Ok::<_, Error>(())
    })?;
    for (out, &(a, b)) in blocks.chunks(taps * taps).zip(&pairs) {
        for (d, row) in out.chunks(taps).enumerate() {
            for (e, &v) in row.iter().enumerate() {
                let (i, j) = (a * taps + d, b * taps + e);
                gram[i * n + j] = v;
                gram[j * n + i] = v.conj();
            }
        }
    }
    Ok(())
}

/// The `(taps, taps)` block of the coils whose planes are `a` and `b`; of one coil with itself
/// the block is Hermitian, so the negative lags are the conjugates of the positive ones.
fn block(
    g: &Hankel,
    (a, b): (&[C32], &[C32]),
    same: bool,
    (ph, pw): (usize, usize),
    out: &mut [C64],
) {
    let ((kh, kw), (h, w)) = (g.kernel, (g.h, g.w));
    let wide = |z: C32| C64::new(z.re.into(), z.im.into());
    // table[u][v] = the sum of the products above row u and left of column v.
    let mut table = vec![C64::default(); (h + 1) * (w + 1)];
    for down in 1 - kh as isize..kh as isize {
        for across in 1 - kw as isize..kw as isize {
            if same && (down, across) < (0, 0) {
                continue;
            }
            let rows = (-down).max(0) as usize..(h as isize - down.max(0)) as usize;
            let cols = (-across).max(0) as usize..(w as isize - across.max(0)) as usize;
            table.fill(C64::default());
            for u in 0..h {
                let mut run = C64::default();
                for v in 0..w {
                    if rows.contains(&u) && cols.contains(&v) {
                        let at = (u as isize + down) as usize * w + (v as isize + across) as usize;
                        run += wide(a[u * w + v]).conj() * wide(b[at]);
                    }
                    table[(u + 1) * (w + 1) + v + 1] = table[u * (w + 1) + v + 1] + run;
                }
            }
            let sum = |u: usize, v: usize| table[u * (w + 1) + v];
            for r in rows.start..kh.min((kh as isize - down) as usize) {
                for q in cols.start..kw.min((kw as isize - across) as usize) {
                    let v = sum(r + ph, q + pw) - sum(r, q + pw) - sum(r + ph, q) + sum(r, q);
                    let other = (r as isize + down) as usize * kw + (q as isize + across) as usize;
                    out[(r * kw + q) * kh * kw + other] = v;
                    if same {
                        out[other * kh * kw + r * kw + q] = v.conj();
                    }
                }
            }
        }
    }
}

/// The Hankel matrix of `x`, one item's coils, into the head of `lifted`.
pub fn lift(g: &Hankel, x: &[C32], lifted: &mut [C64], threads: usize) -> Result<()> {
    let ((kh, kw), across) = (g.kernel, g.w - g.kernel.1 + 1);
    let threads = threads_for(16 * lifted.len(), threads);
    let out = &mut lifted[..g.rows() * g.cols()];
    try_for_each_run(out, g.cols(), threads, |first, run| {
        for (p, row) in (first..).zip(run.chunks_mut(g.cols())) {
            let (top, left) = (p / across, p % across);
            for (col, o) in row.iter_mut().enumerate() {
                let (c, a, b) = (col / (kh * kw), col / kw % kh, col % kw);
                let v = x[(c * g.h + top + a) * g.w + left + b];
                *o = C64::new(v.re.into(), v.im.into());
            }
        }
        Ok::<_, Error>(())
    })
}

/// `x` = the mean of the entries of `lifted` that hold each sample.
pub fn unlift(g: &Hankel, lifted: &[C64], x: &mut [C32], threads: usize) -> Result<()> {
    let (kh, kw) = g.kernel;
    let (down, across) = (g.h - kh + 1, g.w - kw + 1);
    let threads = threads_for(16 * lifted.len(), threads);
    try_for_each_run(x, g.w, threads, |first, run| {
        for (row, out) in (first..).zip(run.chunks_mut(g.w)) {
            let (c, r) = (row / g.h, row % g.h);
            for (q, o) in out.iter_mut().enumerate() {
                let (mut sum, mut count) = (C64::default(), 0u32);
                for a in 0..kh.min(r + 1) {
                    for b in 0..kw.min(q + 1) {
                        let (top, left) = (r - a, q - b);
                        if top < down && left < across {
                            let col = (c * kh + a) * kw + b;
                            sum += lifted[(top * across + left) * g.cols() + col];
                            count += 1;
                        }
                    }
                }
                let v = sum / f64::from(count);
                *o = C32::new(v.re as f32, v.im as f32);
            }
        }
        Ok::<_, Error>(())
    })
}

//! `H^H H` of a Hankel matrix from the samples: for coils `c, c'` and taps `d, d'` it is the sum of
//! `conj(x_c[p + d]) x_c'[p + d']` over the window positions `p`, a box of the lag product
//! `conj(x_c[u]) x_c'[u + d' - d]`. One summed table per coil pair and lag gives every box, so the
//! work does not grow with the number of positions.

use super::dense::Hankel;
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_owned};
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
        block(g, (plane(a), plane(b)), (ph, pw), out);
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

/// The `(taps, taps)` block of the coils whose planes are `a` and `b`.
fn block(g: &Hankel, (a, b): (&[C32], &[C32]), (ph, pw): (usize, usize), out: &mut [C64]) {
    let ((kh, kw), (h, w)) = (g.kernel, (g.h, g.w));
    let wide = |z: C32| C64::new(z.re.into(), z.im.into());
    // table[u][v] = the sum of the products above row u and left of column v.
    let mut table = vec![C64::default(); (h + 1) * (w + 1)];
    for down in 1 - kh as isize..kh as isize {
        for across in 1 - kw as isize..kw as isize {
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
                }
            }
        }
    }
}

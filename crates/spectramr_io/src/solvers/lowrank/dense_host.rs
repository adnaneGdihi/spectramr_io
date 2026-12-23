//! [`Dense`] on host slices: matrices are independent and every product is the repo's `linalg::mix`
//! in float64.

use super::dense::{Dense, Hankel, Keep, Op};
use super::shared::same;
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_owned, try_for_each_run};
use crate::kernels::linalg::mix::mix_threads;
use crate::kernels::linalg::{C64, Eigh, Planes, PlanesMut};
use crate::solvers::space::{C32, Space};
use crate::solvers::space_cpu::{CpuScalars, CpuSpace, CpuVector};
use std::borrow::Cow;

/// `y <- y D L^-H` with `L L^H = D G D`, `D` the reciprocal square roots of `G`'s diagonal.
fn orthonormalize(k: usize, g: &mut [C64], y: &mut [C64]) {
    let d: Vec<f64> = (0..k).map(|j| g[j * k + j].re.sqrt().recip()).collect();
    // Right-looking Cholesky of D G D in the lower triangle; a bad pivot spreads NaN.
    for x in 0..k * k {
        g[x] *= d[x / k] * d[x % k];
    }
    for j in 0..k {
        let p = g[j * k + j].re.sqrt();
        g[j * k + j] = C64::new(p, 0.0);
        for r in j + 1..k {
            g[r * k + j] /= p;
        }
        for r in j + 1..k {
            for c in j + 1..=r {
                let v = g[r * k + j] * g[c * k + j].conj();
                g[r * k + c] -= v;
            }
        }
    }
    for row in y.chunks_mut(k) {
        for j in 0..k {
            let mut v = row[j] * d[j];
            for c in 0..j {
                v -= row[c] * g[j * k + c].conj();
            }
            row[j] = v / g[j * k + j].re;
        }
    }
}

pub struct HostMat {
    pub(super) data: Vec<C64>,
    rows: usize,
    cols: usize,
}

impl HostMat {
    fn one(&self, at: usize) -> &[C64] {
        &self.data[at * self.rows * self.cols..][..self.rows * self.cols]
    }

    /// `op(self[at])` row-major with its shape.
    fn view(&self, at: usize, adjoint: bool) -> (Cow<'_, [C64]>, usize, usize) {
        let (r, c, a) = (self.rows, self.cols, self.one(at));
        if !adjoint {
            return (Cow::Borrowed(a), r, c);
        }
        let t = (0..c * r).map(|x| a[x % r * c + x / r].conj()).collect();
        (Cow::Owned(t), c, r)
    }
}

pub struct HostReals {
    data: Vec<f64>,
    len: usize,
}

impl Dense for CpuSpace<'_> {
    type Mat = HostMat;
    type Real = HostReals;
    type Work = ();

    fn mat(&self, count: usize, rows: usize, cols: usize) -> Result<HostMat> {
        Ok(HostMat {
            data: vec![C64::default(); count * rows * cols],
            rows,
            cols,
        })
    }

    fn reals(&self, count: usize, len: usize) -> Result<HostReals> {
        Ok(HostReals {
            data: vec![0.0; count * len],
            len,
        })
    }

    fn work(&self, _: usize, _: usize) -> Result<()> {
        Ok(())
    }

    fn gemm(
        &self,
        _: &(),
        alpha: f64,
        a: Op<HostMat>,
        b: Op<HostMat>,
        beta: f64,
        (c, at): (&mut HostMat, usize),
    ) -> Result<()> {
        let (x, m, k) = a.m.view(a.at, a.adjoint);
        let (y, k2, cols) = b.m.view(b.at, b.adjoint);
        same("gemm inner", k, k2)?;
        same("gemm output", c.rows * c.cols, m * cols)?;
        let out = &mut c.data[at * m * cols..][..m * cols];
        // With beta = 0 the product goes straight to the output, without a second matrix.
        let mut z = vec![C64::default(); if beta == 0.0 { 0 } else { m * cols }];
        let threads = threads_for(16 * m * k * cols, self.threads());
        let zv: &mut [C64] = if beta == 0.0 { &mut *out } else { &mut z };
        // `mix` splits the columns only, so a tall product is cut into runs of rows here.
        if m > cols && threads > 1 {
            try_for_each_run(zv, cols, threads, |first, run| {
                let rows = run.len() / cols;
                let (x, out) = (&x[first * k..][..rows * k], PlanesMut::Complex(run));
                mix_threads(x, false, Planes::Complex(&y), (1, k, cols), rows, out, 1)
            })?;
        } else {
            let out = PlanesMut::Complex(zv);
            mix_threads(
                &x,
                false,
                Planes::Complex(&y),
                (1, k, cols),
                m,
                out,
                threads,
            )?;
        }
        if beta != 0.0 {
            out.iter_mut()
                .zip(z)
                .for_each(|(o, v)| *o = *o * beta + v * alpha);
        } else if alpha != 1.0 {
            out.iter_mut().for_each(|o| *o *= alpha);
        }
        Ok(())
    }

    fn eigh(
        &self,
        _: &(),
        a: &HostMat,
        w: &mut HostReals,
        v: &mut HostMat,
        flags: Option<&CpuScalars>,
    ) -> Result<()> {
        let n = a.rows;
        // Matrices are independent: the result does not depend on how many run at once.
        let jobs: Vec<_> = (w.data.chunks_mut(n).zip(v.data.chunks_mut(n * n)))
            .enumerate()
            .filter(|&(i, _)| flags.is_none_or(|f| f.at(i) != 0.0))
            .collect();
        let threads = threads_for(16 * n * a.data.len(), self.threads());
        try_for_each_owned(jobs, threads, |(i, (w, v))| {
            if Eigh::new(n).run(a.one(i), w, v).is_err() {
                w.fill(f64::NAN);
                v.fill(C64::new(f64::NAN, f64::NAN));
            }
            Ok::<_, Error>(())
        })
    }

    fn take_top(
        &self,
        w: &HostReals,
        v: &HostMat,
        flags: &CpuScalars,
        theta: &mut HostReals,
        u: &mut HostMat,
    ) -> Result<()> {
        let (n, k) = (v.cols, u.cols);
        for i in (0..self.items()).filter(|&i| flags.at(i) != 0.0) {
            theta.data[i * k..][..k].copy_from_slice(&w.data[i * n..][..n][n - k..]);
            let out = &mut u.data[i * v.rows * k..][..v.rows * k];
            for (to, from) in out.chunks_mut(k).zip(v.one(i).chunks(n)) {
                to.copy_from_slice(&from[n - k..]);
            }
        }
        Ok(())
    }

    fn copy_mat(&self, a: &HostMat, out: &mut HostMat) -> Result<()> {
        same("copied matrices", out.data.len(), a.data.len())?;
        out.data.copy_from_slice(&a.data);
        Ok(())
    }

    fn scale_cols(
        &self,
        alpha: f64,
        a: &HostMat,
        d: Option<&HostReals>,
        beta: f64,
        out: &mut HostMat,
    ) -> Result<()> {
        same("scaled columns", out.data.len(), a.data.len())?;
        let (cols, item) = (a.cols, a.rows * a.cols);
        let threads = threads_for(16 * out.data.len(), self.threads());
        try_for_each_run(&mut out.data, item, threads, |first, run| {
            for (i, (o, a)) in (first..).zip(
                run.chunks_mut(item)
                    .zip(a.data[first * item..].chunks(item)),
            ) {
                for (x, (o, v)) in o.iter_mut().zip(a).enumerate() {
                    let v = *v * d.map_or(alpha, |d| alpha * d.data[i * d.len + x % cols]);
                    *o = if beta == 0.0 { v } else { *o * beta + v };
                }
            }
            Ok::<_, Error>(())
        })
    }

    fn orthonormalize(&self, gram: &mut HostMat, y: &mut HostMat) -> Result<()> {
        let (k, rows) = (y.cols, y.rows);
        let jobs: Vec<_> = (gram.data.chunks_mut(k * k))
            .zip(y.data.chunks_mut(rows * k))
            .collect();
        let threads = threads_for(16 * jobs.len() * rows * k * k, self.threads());
        try_for_each_owned(jobs, threads, |(g, y)| {
            orthonormalize(k, g, y);
            Ok::<_, Error>(())
        })
    }

    fn entry(&self, d: &HostReals, j: usize, out: &CpuScalars) -> Result<()> {
        (0..self.items()).for_each(|i| out.put(i, d.data[i * d.len + j]));
        Ok(())
    }

    fn gains(&self, theta: &HostReals, keep: Keep, g: &mut HostReals) -> Result<()> {
        let k = theta.len;
        for (t, g) in theta.data.chunks(k).zip(g.data.chunks_mut(k)) {
            for (j, (t_j, g)) in t.iter().zip(g).enumerate() {
                let kept = match keep {
                    Keep::Rank(r) => j + r >= k,
                    Keep::Threshold(c) => *t_j > c * c * t[k - 1],
                };
                *g = f64::from(u8::from(kept));
            }
        }
        Ok(())
    }

    fn tail(&self, a: &HostMat, theta: &HostReals, g: &HostReals, out: &CpuScalars) -> Result<()> {
        let (n, k) = (a.rows, theta.len);
        for i in 0..self.items() {
            let trace: f64 = (0..n).map(|j| a.one(i)[j * n + j].re).sum();
            let kept: f64 = (0..k)
                .map(|j| theta.data[i * k + j] * g.data[i * k + j])
                .sum();
            out.put(i, if trace > 0.0 { 1.0 - kept / trace } else { 0.0 });
        }
        Ok(())
    }

    fn frobenius(&self, a: &HostMat, from: usize, out: &CpuScalars) -> Result<()> {
        for i in 0..self.items() {
            let rows = a.one(i).chunks(a.cols);
            let sum: f64 = rows
                .map(|r| r[from..].iter().map(|z| z.norm_sqr()).sum::<f64>())
                .sum();
            out.put(i, sum.sqrt());
        }
        Ok(())
    }

    fn lift(&self, g: &Hankel, x: &CpuVector, item: usize, lifted: &mut HostMat) -> Result<()> {
        let x = &x.get()[item * g.samples()..][..g.samples()];
        let (k, across) = (g.kernel, g.w - g.kernel + 1);
        let threads = threads_for(16 * lifted.data.len(), self.threads());
        try_for_each_run(
            &mut lifted.data[..g.rows() * g.cols()],
            g.cols(),
            threads,
            |first, run| {
                for (p, row) in (first..).zip(run.chunks_mut(g.cols())) {
                    let (top, left) = (p / across, p % across);
                    for (col, o) in row.iter_mut().enumerate() {
                        let (c, a, b) = (col / (k * k), col / k % k, col % k);
                        let v = x[(c * g.h + top + a) * g.w + left + b];
                        *o = C64::new(v.re.into(), v.im.into());
                    }
                }
                Ok::<_, Error>(())
            },
        )
    }

    fn unlift(&self, g: &Hankel, lifted: &HostMat, item: usize, x: &mut CpuVector) -> Result<()> {
        let x = &mut x.get_mut()?[item * g.samples()..][..g.samples()];
        let (k, down, across) = (g.kernel, g.h - g.kernel + 1, g.w - g.kernel + 1);
        let threads = threads_for(16 * lifted.data.len(), self.threads());
        try_for_each_run(x, g.w, threads, |first, run| {
            for (row, out) in (first..).zip(run.chunks_mut(g.w)) {
                let (c, r) = (row / g.h, row % g.h);
                for (q, o) in out.iter_mut().enumerate() {
                    let (mut sum, mut count) = (C64::default(), 0u32);
                    for a in 0..k.min(r + 1) {
                        for b in 0..k.min(q + 1) {
                            let (top, left) = (r - a, q - b);
                            if top < down && left < across {
                                let col = (c * k + a) * k + b;
                                sum += lifted.data[(top * across + left) * g.cols() + col];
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
}

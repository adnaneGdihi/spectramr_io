//! What the LORAKS `S` matrix needs beyond the Hankel lifting. With `xv(k) = conj x(-k)` the real
//! `S` matrix is unitarily equivalent to `[[H(x), -H(xv)], [-conj H(xv), conj H(x)]]`, so its rank
//! projection is that of `[H(x), H(xv)]` with the Gram `G + conj(swapped G)`. The CUDA half is
//! `backend/cuda/solvers/lowrank_mirror.rs`.

use super::dense::{Dense, Hankel};
use super::shared::same;
use crate::core::error::Result;
use crate::solvers::space::C32;
use crate::solvers::space_cpu::{CpuSpace, CpuVector};

pub trait Mirror: Dense {
    /// `xs` = `x` followed by `xv` in every item; `hankel` describes `x`, centre at `(h/2, w/2)`.
    fn stack(&self, hankel: &Hankel, x: &Self::Vector, xs: &mut Self::Vector) -> Result<()>;
    /// `G[a][b] + conj G[a'][b']` in place, `a' = a` moved by half the side.
    fn symmetrize(&self, gram: &mut Self::Mat) -> Result<()>;
    /// `x` from both halves of `zs`, each sample the mean of the Hankel entries that held it.
    fn fold(&self, hankel: &Hankel, zs: &Self::Vector, x: &mut Self::Vector) -> Result<()>;
}

/// Where `(r, q)` of an `(h, w)` plane lands when k-space is mirrored.
fn opposite(g: &Hankel, r: usize, q: usize) -> (usize, usize) {
    (
        (2 * (g.h / 2) + g.h - r) % g.h,
        (2 * (g.w / 2) + g.w - q) % g.w,
    )
}

/// The window positions that hold `(r, q)`.
fn held(g: &Hankel, r: usize, q: usize) -> usize {
    let one = |r: usize, n: usize, k: usize| (r + 1).min(k).min(n - r).min(n - k + 1);
    one(r, g.h, g.kernel.0) * one(q, g.w, g.kernel.1)
}

impl Mirror for CpuSpace<'_> {
    fn stack(&self, g: &Hankel, x: &CpuVector, xs: &mut CpuVector) -> Result<()> {
        let n = g.samples();
        let (x, xs) = (x.get(), xs.get_mut()?);
        same("mirrored k-space", xs.len(), 2 * x.len())?;
        for (x, xs) in x.chunks(n).zip(xs.chunks_mut(2 * n)) {
            let (own, other) = xs.split_at_mut(n);
            own.copy_from_slice(x);
            for (e, o) in other.iter_mut().enumerate() {
                let (c, r, q) = (e / (g.h * g.w), e / g.w % g.h, e % g.w);
                let (mr, mq) = opposite(g, r, q);
                *o = x[(c * g.h + mr) * g.w + mq].conj();
            }
        }
        Ok(())
    }

    fn symmetrize(&self, gram: &mut Self::Mat) -> Result<()> {
        let n = gram.side();
        let half = n / 2;
        for m in gram.data.chunks_mut(n * n) {
            for a in 0..half {
                for b in 0..n {
                    let other = (a + half) * n + (b + half) % n;
                    let v = m[a * n + b] + m[other].conj();
                    m[a * n + b] = v;
                    m[other] = v.conj();
                }
            }
        }
        Ok(())
    }

    fn fold(&self, g: &Hankel, zs: &CpuVector, x: &mut CpuVector) -> Result<()> {
        let n = g.samples();
        let (zs, x) = (zs.get(), x.get_mut()?);
        same("folded k-space", zs.len(), 2 * x.len())?;
        for (zs, x) in zs.chunks(2 * n).zip(x.chunks_mut(n)) {
            for (e, o) in x.iter_mut().enumerate() {
                let (c, r, q) = (e / (g.h * g.w), e / g.w % g.h, e % g.w);
                let (mr, mq) = opposite(g, r, q);
                let (a, b) = (held(g, r, q) as f32, held(g, mr, mq) as f32);
                let v: C32 = zs[n + (c * g.h + mr) * g.w + mq].conj();
                *o = (zs[e] * a + v * b) / (a + b);
            }
        }
        Ok(())
    }
}

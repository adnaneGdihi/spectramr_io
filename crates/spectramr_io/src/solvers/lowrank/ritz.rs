//! The leading eigenpairs of a batch of Gram matrices that change little between calls: the full
//! eigendecomposition first, then block subspace iteration from the previous vectors, checked per
//! item and replaced by the full one for the items that fail. An item that fails [`PATIENCE`] times
//! in a row is decomposed in full from then on, so that no item depends on the rest of its batch.

use super::Mirror;
use super::dense::{Dense, Keep, h, n};
use crate::core::error::Result;
use crate::solvers::space::{Op, Status, num, per};

/// Vectors kept beyond the rank: the gap that counts is the one past them.
const GUARD: usize = 8;
const STEPS: usize = 4;
/// Largest accepted `||G U - U Theta|| / gap`, a bound of the projector's error.
const TOLERANCE: f64 = 1e-2;
const PATIENCE: f64 = 3.0;

pub struct Ritz<S: Dense> {
    items: usize,
    /// Columns of `u`: `size` when every call is a full decomposition.
    k: usize,
    rank: usize,
    /// Largest accepted `||G U - U Theta|| / gap`.
    pub tolerance: f64,
    full_every_time: bool,
    /// Calls in which the item tried the subspace.
    pub tried: S::Scalars,
    /// 1 for the items that have given up the subspace.
    gone: S::Scalars,
    pub theta: S::Real,
    pub u: S::Mat,
    w: S::Real,
    v: S::Mat,
    sub: Option<Sub<S>>,
    /// 1 for the items the last call decomposed in full.
    pub flags: S::Scalars,
}

struct Sub<S: Dense> {
    q: S::Mat,
    y: S::Mat,
    small: S::Mat,
    wt: S::Real,
    z: S::Mat,
    r: S::Mat,
    c: S::Mat,
    c2: S::Mat,
    ones: S::Real,
    s: [S::Scalars; 4],
    /// Failed checks in a row, per item.
    failed: S::Scalars,
}

impl<S: Dense> Ritz<S> {
    /// `rank` leading pairs of `items` `size x size` matrices; `None` keeps every pair.
    pub fn new(s: &S, size: usize, rank: Option<usize>, full_every_time: bool) -> Result<Self> {
        let items = s.items();
        let k = rank.map_or(size, |r| (r + GUARD).min(size));
        let full_every_time = full_every_time || k == size;
        let sub = if full_every_time {
            None
        } else {
            let mut ones = s.reals(items, size)?;
            let all = s.reals(items, size)?;
            s.gains(&all, Keep::Rank(size), &mut ones)?;
            Some(Sub {
                ones,
                q: s.mat(items, size, k)?,
                y: s.mat(items, size, k)?,
                small: s.mat(items, k, k)?,
                wt: s.reals(items, k)?,
                z: s.mat(items, k, k)?,
                r: s.mat(items, size, k)?,
                c: s.mat(items, size, size)?,
                c2: s.mat(items, size, size)?,
                s: [
                    s.scalars(0.0)?,
                    s.scalars(0.0)?,
                    s.scalars(0.0)?,
                    s.scalars(0.0)?,
                ],
                failed: s.scalars(0.0)?,
            })
        };
        Ok(Ritz {
            items,
            k,
            rank: rank.unwrap_or(size),
            tolerance: TOLERANCE,
            full_every_time,
            tried: s.scalars(0.0)?,
            gone: s.scalars(0.0)?,
            theta: s.reals(items, k)?,
            u: s.mat(items, size, k)?,
            w: s.reals(items, size)?,
            v: s.mat(items, size, size)?,
            sub,
            flags: s.scalars(1.0)?,
        })
    }

    pub fn columns(&self) -> usize {
        self.k
    }

    /// Gives [`Ritz::run`] with `first = false` a start where there are no previous vectors.
    pub fn seed(&mut self, s: &S) -> Result<()>
    where
        S: Mirror,
    {
        match self.full_every_time {
            true => Ok(()),
            false => s.seed(&mut self.u),
        }
    }

    /// Fills `theta` and `u` (ascending, the last column the largest) for `g`.
    pub fn run(&mut self, s: &S, work: &S::Work, g: &S::Mat, first: bool) -> Result<()> {
        match &mut self.sub {
            Some(sub) if !first && !self.full_every_time => {
                for _ in 0..STEPS {
                    for i in 0..self.items {
                        s.gemm(work, 1.0, n(g, i), n(&self.u, i), 0.0, (&mut sub.y, i))?;
                        s.gemm(
                            work,
                            1.0,
                            h(&sub.y, i),
                            n(&sub.y, i),
                            0.0,
                            (&mut sub.small, i),
                        )?;
                    }
                    s.orthonormalize(&mut sub.small, &mut sub.y)?;
                    std::mem::swap(&mut self.u, &mut sub.y);
                }
                // A second pass: the first leaves an error of the order of the conditioning.
                for i in 0..self.items {
                    s.gemm(
                        work,
                        1.0,
                        h(&self.u, i),
                        n(&self.u, i),
                        0.0,
                        (&mut sub.small, i),
                    )?;
                }
                s.orthonormalize(&mut sub.small, &mut self.u)?;
                for i in 0..self.items {
                    s.gemm(work, 1.0, n(g, i), n(&self.u, i), 0.0, (&mut sub.y, i))?;
                    s.gemm(
                        work,
                        1.0,
                        h(&self.u, i),
                        n(&sub.y, i),
                        0.0,
                        (&mut sub.small, i),
                    )?;
                }
                s.eigh(work, &sub.small, &mut sub.wt, &mut sub.z, None)?;
                for i in 0..self.items {
                    s.gemm(work, 1.0, n(&self.u, i), n(&sub.z, i), 0.0, (&mut sub.q, i))?;
                    s.gemm(work, 1.0, n(&sub.y, i), n(&sub.z, i), 0.0, (&mut sub.r, i))?;
                }
                std::mem::swap(&mut self.u, &mut sub.q);
                std::mem::swap(&mut self.theta, &mut sub.wt);
                self.check(s, work, g)?;
                self.count_failures(s)?;
            }
            _ => s.map(Op::Add, num(1.0), num(0.0), &self.flags)?,
        }
        s.eigh(work, g, &mut self.w, &mut self.v, Some(&self.flags))?;
        s.take_top(&self.w, &self.v, &self.flags, &mut self.theta, &mut self.u)
    }

    /// The subspace steps are host-issued, so leaving them out costs one read per call.
    fn count_failures(&mut self, s: &S) -> Result<()> {
        let Some(sub) = &self.sub else {
            return Ok(());
        };
        let (failed, gone, t) = (&sub.failed, &self.gone, &sub.s[0]);
        s.map(Op::Sub, num(1.0), per(gone), t)?;
        s.map(Op::Add, per(&self.tried), per(t), &self.tried)?;
        s.map(Op::Add, per(failed), per(&self.flags), failed)?;
        s.map(Op::Mul, per(failed), per(&self.flags), failed)?;
        // Within is 1 where PATIENCE <= failed.
        s.map(Op::Within, num(PATIENCE), per(failed), t)?;
        s.map(Op::Max, per(gone), per(t), gone)?;
        s.map(Op::Max, per(&self.flags), per(gone), &self.flags)?;
        if let Some(g) = s.read(gone)? {
            self.full_every_time = g.iter().all(|&g| g != 0.0);
        }
        Ok(())
    }

    /// Flags the items whose Ritz pairs are not the leading ones to [`TOLERANCE`]. `sub.r` comes
    /// in as `G U` and `theta`, `u` as the Ritz pairs.
    fn check(&mut self, s: &S, work: &S::Work, g: &S::Mat) -> Result<()> {
        let Some(sub) = &mut self.sub else {
            return Ok(());
        };
        let (k, rank, tolerance) = (self.k, self.rank, self.tolerance);
        // r = G U - U Theta, c = G - (G U) U^H - U R^H: the part of G outside the subspace.
        for i in 0..self.items {
            s.gemm(work, 1.0, n(g, i), n(&self.u, i), 0.0, (&mut sub.y, i))?;
        }
        s.scale_cols(-1.0, &self.u, &self.theta, 1.0, &mut sub.r)?;
        s.scale_cols(1.0, g, &sub.ones, 0.0, &mut sub.c)?;
        for i in 0..self.items {
            s.gemm(
                work,
                -1.0,
                n(&sub.y, i),
                h(&self.u, i),
                1.0,
                (&mut sub.c, i),
            )?;
            s.gemm(
                work,
                -1.0,
                n(&self.u, i),
                h(&sub.r, i),
                1.0,
                (&mut sub.c, i),
            )?;
        }
        // ||C^2||_F^(1/2) bounds the largest eigenvalue outside; ||C||_F is far above it.
        for i in 0..self.items {
            s.gemm(work, 1.0, n(&sub.c, i), n(&sub.c, i), 0.0, (&mut sub.c2, i))?;
        }
        let [cut, outside, residual, gap] = &sub.s;
        s.entry(&self.theta, k - rank, cut)?;
        s.entry(&self.theta, k - rank - 1, gap)?;
        s.frobenius(&sub.c2, 0, outside)?;
        s.map(Op::Sqrt, per(outside), num(0.0), outside)?;
        s.map(Op::Max, per(gap), per(outside), gap)?;
        s.map(Op::Sub, per(cut), per(gap), gap)?;
        s.map(Op::Mul, per(gap), num(tolerance), gap)?;
        s.frobenius(&sub.r, k - rank, residual)?;
        s.map(Op::Within, per(residual), per(gap), gap)?;
        // 1 for a converged item becomes the flag 0, anything else 1.
        s.map(Op::Sub, per(gap), num(Status::Converged.code()), gap)?;
        s.map(Op::IsZero, per(gap), num(0.0), gap)?;
        s.map(Op::Sub, num(1.0), per(gap), &self.flags)
    }
}

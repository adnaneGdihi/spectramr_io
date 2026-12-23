//! The leading eigenpairs of a batch of Gram matrices that change little between calls: the full
//! eigendecomposition first, then block subspace iteration from the previous vectors, checked per
//! item and replaced by the full one for the items that fail. An item that fails [`PATIENCE`] times
//! in a row is decomposed in full from then on, so that no item depends on the rest of its batch.

use super::Mirror;
use super::dense::{Dense, Op as Factor};
use crate::core::error::Result;
use crate::solvers::space::{Op, num, per};

/// Vectors kept beyond the rank: the gap that counts is the one past them.
const GUARD: usize = 8;
const STEPS: usize = 4;
/// Largest accepted `||G U - U Theta|| / gap`, a bound of the projector's error.
pub const TOLERANCE: f64 = 1e-2;
const PATIENCE: f64 = 3.0;

/// What the first call of a [`Ritz`] does: a full decomposition, or subspace iteration from a
/// pseudo-random start.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Start {
    Full,
    Seeded,
}

pub struct Ritz<S: Dense> {
    items: usize,
    /// Columns of `u`: `size` when every call is a full decomposition.
    k: usize,
    rank: usize,
    /// Largest accepted `||G U - U Theta|| / gap`.
    tolerance: f64,
    /// The next call is the first, and decomposes in full.
    first: bool,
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
    s: [S::Scalars; 5],
    /// Failed checks in a row, per item.
    failed: S::Scalars,
}

impl<S: Mirror> Ritz<S> {
    /// `rank` leading pairs of `items` `size x size` matrices; `None` keeps every pair.
    pub fn new(
        s: &S,
        size: usize,
        rank: Option<usize>,
        full_every_time: bool,
        (start, tolerance): (Start, f64),
    ) -> Result<Self> {
        let items = s.items();
        let k = rank.map_or(size, |r| (r + GUARD).min(size));
        let sub = if full_every_time || k == size {
            None
        } else {
            Some(Sub {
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
                    s.scalars(0.0)?,
                ],
                failed: s.scalars(0.0)?,
            })
        };
        let mut u = s.mat(items, size, k)?;
        if sub.is_some() && start == Start::Seeded {
            s.seed_basis(&mut u)?;
        }
        Ok(Ritz {
            items,
            k,
            rank: rank.unwrap_or(size),
            tolerance,
            first: start == Start::Full,
            tried: s.scalars(0.0)?,
            gone: s.scalars(0.0)?,
            theta: s.reals(items, k)?,
            u,
            w: s.reals(items, size)?,
            v: s.mat(items, size, size)?,
            sub,
            flags: s.scalars(1.0)?,
        })
    }

    pub fn columns(&self) -> usize {
        self.k
    }

    /// Fills `theta` and `u` (ascending, the last column the largest) for `g`.
    pub fn run(&mut self, s: &S, work: &S::Work, g: &S::Mat) -> Result<()> {
        let first = std::mem::replace(&mut self.first, false);
        match &mut self.sub {
            Some(sub) if !first => {
                let items = self.items;
                for _ in 0..STEPS {
                    let y = &mut sub.y;
                    products(s, work, items, (1.0, 0.0), (g, false), (&self.u, false), y)?;
                    let small = &mut sub.small;
                    products(s, work, items, (1.0, 0.0), (y, true), (y, false), small)?;
                    s.orthonormalize(small, y)?;
                    std::mem::swap(&mut self.u, y);
                }
                // A second pass: the first leaves an error of the order of the conditioning.
                let small = &mut sub.small;
                products(
                    s,
                    work,
                    items,
                    (1.0, 0.0),
                    (&self.u, true),
                    (&self.u, false),
                    small,
                )?;
                s.orthonormalize(small, &mut self.u)?;
                products(
                    s,
                    work,
                    items,
                    (1.0, 0.0),
                    (g, false),
                    (&self.u, false),
                    &mut sub.y,
                )?;
                products(
                    s,
                    work,
                    items,
                    (1.0, 0.0),
                    (&self.u, true),
                    (&sub.y, false),
                    small,
                )?;
                s.eigh(work, &sub.small, &mut sub.wt, &mut sub.z, None)?;
                products(
                    s,
                    work,
                    items,
                    (1.0, 0.0),
                    (&self.u, false),
                    (&sub.z, false),
                    &mut sub.q,
                )?;
                products(
                    s,
                    work,
                    items,
                    (1.0, 0.0),
                    (&sub.y, false),
                    (&sub.z, false),
                    &mut sub.r,
                )?;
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
        if let Some(g) = s.read(gone)?
            && g.iter().all(|&g| g != 0.0)
        {
            self.sub = None;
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
        let items = self.items;
        products(
            s,
            work,
            items,
            (1.0, 0.0),
            (g, false),
            (&self.u, false),
            &mut sub.y,
        )?;
        s.scale_cols(-1.0, &self.u, Some(&self.theta), 1.0, &mut sub.r)?;
        s.copy_mat(g, &mut sub.c)?;
        products(
            s,
            work,
            items,
            (-1.0, 1.0),
            (&sub.y, false),
            (&self.u, true),
            &mut sub.c,
        )?;
        products(
            s,
            work,
            items,
            (-1.0, 1.0),
            (&self.u, false),
            (&sub.r, true),
            &mut sub.c,
        )?;
        // ||C||_F and ||C^2||_F^(1/2) both bound the largest eigenvalue outside. The second is
        // tighter and costs C*C, so it is formed only when an item fails with the first.
        let [cut, outside, residual, gap, by_norm] = &sub.s;
        let (theta, r, flags) = (&self.theta, &sub.r, &self.flags);
        let judge = || {
            s.entry(theta, k - rank, cut)?;
            s.entry(theta, k - rank - 1, gap)?;
            s.map(Op::Max, per(gap), per(outside), gap)?;
            s.map(Op::Sub, per(cut), per(gap), gap)?;
            s.map(Op::Mul, per(gap), num(tolerance), gap)?;
            s.frobenius(r, k - rank, residual)?;
            s.map(Op::Within, per(residual), per(gap), gap)?;
            // 1 for a converged item becomes the flag 0, anything else 1.
            s.map(Op::Claim, per(gap), num(0.0), gap)?;
            s.map(Op::Sub, num(1.0), per(gap), flags)
        };
        s.frobenius(&sub.c, 0, outside)?;
        judge()?;
        if s.read(flags)?.is_none_or(|f| f.iter().any(|&f| f != 0.0)) {
            s.map(Op::Add, per(flags), num(0.0), by_norm)?;
            let c2 = &mut sub.c2;
            products(
                s,
                work,
                items,
                (1.0, 0.0),
                (&sub.c, false),
                (&sub.c, false),
                c2,
            )?;
            s.frobenius(c2, 0, outside)?;
            s.map(Op::Sqrt, per(outside), num(0.0), outside)?;
            judge()?;
            // An item accepted by either bound stays accepted, whatever its neighbours do.
            s.map(Op::Min, per(flags), per(by_norm), flags)?;
        }
        Ok(())
    }
}

/// `c[i] = alpha op(a[i]) op(b[i]) + beta c[i]` for every item; the flags say which are adjoint.
fn products<S: Dense>(
    s: &S,
    work: &S::Work,
    items: usize,
    (alpha, beta): (f64, f64),
    (a, ah): (&S::Mat, bool),
    (b, bh): (&S::Mat, bool),
    c: &mut S::Mat,
) -> Result<()> {
    for at in 0..items {
        let a = Factor {
            m: a,
            at,
            adjoint: ah,
        };
        let b = Factor {
            m: b,
            at,
            adjoint: bh,
        };
        s.gemm(work, alpha, a, b, beta, (c, at))?;
    }
    Ok(())
}

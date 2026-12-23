//! The leading eigenpairs of a batch of Gram matrices that change little between calls: the full
//! eigendecomposition first, then block subspace iteration from the previous vectors, checked per
//! item and replaced by the full one for the items that fail. What a failure costs the item next is in
//! `check.rs`; it depends on the item alone, not on the rest of its batch.

use super::Mirror;
use super::dense::{Dense, Op as Factor};
use crate::core::error::Result;
use crate::solvers::space::{Op, num};

mod check;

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
    /// Whether the check takes more squarings and a failed item tries again later: where a
    /// product costs far less than a full decomposition ([`Dense::TIGHT`]).
    pub tight: bool,
    /// Calls left in which every item waits.
    rest: usize,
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
    s: [S::Scalars; 6],
    /// Failed checks in a row, per item.
    failed: S::Scalars,
    /// Of a tight item: full steps left, the next wait, and whether this call tries.
    wait: S::Scalars,
    back: S::Scalars,
    active: S::Scalars,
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
                    s.scalars(0.0)?,
                ],
                failed: s.scalars(0.0)?,
                wait: s.scalars(0.0)?,
                back: s.scalars(0.0)?,
                active: s.scalars(0.0)?,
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
            tight: S::TIGHT,
            rest: 0,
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
            Some(sub) if !first && self.rest == 0 => {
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
            _ => {
                self.rest = self.rest.saturating_sub(1);
                s.map(Op::Add, num(1.0), num(0.0), &self.flags)?;
            }
        }
        s.eigh(work, g, &mut self.w, &mut self.v, Some(&self.flags))?;
        s.take_top(&self.w, &self.v, &self.flags, &mut self.theta, &mut self.u)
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

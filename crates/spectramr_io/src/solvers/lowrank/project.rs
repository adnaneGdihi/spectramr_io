//! One Cadzow step: lift every item to its Hankel matrix, project on the leading right singular
//! vectors and average back. Shared by `sake`, `loraks`, `cadzow` and `mussels`.

use super::Ops;
use super::dense::{Hankel, Keep, h, n};
use super::ritz::{Ritz, Start, TOLERANCE};
use crate::core::error::Result;

pub struct Project<S: Ops> {
    keep: Keep,
    /// Of one item of `x`.
    data: Hankel,
    /// Of what is lifted: with twice the coils when mirrored.
    lifts: Hankel,
    pub eig: Ritz<S>,
    work: S::Work,
    lifted: S::Mat,
    product: S::Mat,
    pub gram: S::Mat,
    basis: S::Mat,
    gains: S::Real,
    /// The rank's pairs alone, where `eig` holds guard vectors beyond them, and ones.
    top: Option<(S::Real, S::Mat, S::Scalars)>,
    /// The projected `x` of the last [`Project::apply`].
    pub z: S::Vector,
    /// `[x, xv]` and its projection, for the LORAKS `S` matrix.
    mirror: Option<(S::Vector, S::Vector)>,
}

impl<S: Ops> Project<S> {
    pub fn new(
        s: &S,
        data: Hankel,
        keep: Keep,
        (full, start): (bool, Start),
        mirrored: bool,
    ) -> Result<Self> {
        let lifts = Hankel {
            coils: data.coils * (1 + usize::from(mirrored)),
            ..data
        };
        let rank = match keep {
            Keep::Rank(r) => Some(r),
            Keep::Threshold(_) => None,
        };
        let items = s.items();
        let eig = Ritz::new(s, lifts.cols(), rank, full, (start, TOLERANCE))?;
        let k = eig.columns();
        // Only the rank's vectors are multiplied: the guard vectors have gain 0.
        let top = match keep {
            Keep::Rank(r) if r < k => Some((
                s.reals(items, r)?,
                s.mat(items, lifts.cols(), r)?,
                s.scalars(1.0)?,
            )),
            _ => None,
        };
        let used = rank.map_or(k, |r| r.min(k));
        let mirror = if mirrored {
            Some((s.vector(lifts.samples())?, s.vector(lifts.samples())?))
        } else {
            None
        };
        Ok(Project {
            keep,
            data,
            lifts,
            work: s.work(items, lifts.cols())?,
            lifted: s.mat(1, lifts.rows(), lifts.cols())?,
            product: s.mat(1, lifts.rows(), used)?,
            gram: s.mat(items, lifts.cols(), lifts.cols())?,
            basis: s.mat(items, lifts.cols(), used)?,
            gains: s.reals(items, used)?,
            top,
            z: s.vector(data.samples())?,
            mirror,
            eig,
        })
    }

    pub fn apply(&mut self, s: &S, x: &S::Vector) -> Result<()> {
        if let Some((xs, _)) = &mut self.mirror {
            s.stack(&self.data, x, xs)?;
        }
        let src = self.mirror.as_ref().map_or(x, |m| &m.0);
        let mut held = false;
        for item in 0..s.items() {
            let scratch = (&mut self.lifted, &self.work);
            held = s.hankel_gram(&self.lifts, src, item, scratch, &mut self.gram)?;
        }
        if self.mirror.is_some() {
            s.symmetrize(&mut self.gram)?;
        }
        self.eig.run(s, &self.work, &self.gram)?;
        if let Some((theta, u, all)) = &mut self.top {
            s.take_top(&self.eig.theta, &self.eig.u, all, theta, u)?;
        }
        let (theta, u) = match &self.top {
            Some((theta, u, _)) => (theta, u),
            None => (&self.eig.theta, &self.eig.u),
        };
        s.gains(theta, self.keep, &mut self.gains)?;
        // With a rank every gain is 1: the vectors themselves are the basis.
        let basis = match self.keep {
            Keep::Rank(_) => u,
            Keep::Threshold(_) => {
                s.scale_cols(1.0, u, Some(&self.gains), 0.0, &mut self.basis)?;
                &self.basis
            }
        };
        for item in 0..s.items() {
            let src = self.mirror.as_ref().map_or(x, |m| &m.0);
            // With one item `lifted` may still hold its matrix.
            if !(held && s.items() == 1) {
                s.lift(&self.lifts, src, item, &mut self.lifted)?;
            }
            s.gemm(
                &self.work,
                1.0,
                n(&self.lifted, 0),
                n(basis, item),
                0.0,
                (&mut self.product, 0),
            )?;
            s.gemm(
                &self.work,
                1.0,
                n(&self.product, 0),
                h(u, item),
                0.0,
                (&mut self.lifted, 0),
            )?;
            let out = self.mirror.as_mut().map_or(&mut self.z, |m| &mut m.1);
            s.unlift(&self.lifts, &self.lifted, item, out)?;
        }
        if let Some((_, zs)) = &self.mirror {
            s.fold(&self.data, zs, &mut self.z)?;
        }
        Ok(())
    }

    /// The share of every item's energy that the last [`Project::apply`] left out.
    pub fn tail(&self, s: &S, out: &S::Scalars) -> Result<()> {
        let theta = self.top.as_ref().map_or(&self.eig.theta, |t| &t.0);
        s.tail(&self.gram, theta, &self.gains, out)
    }
}

//! One Cadzow step: lift every item to its Hankel matrix, project on the leading right singular
//! vectors and average back. Shared by `sake`, `loraks`, `cadzow` and `mussels`.

use super::Ops;
use super::dense::{Hankel, Keep, h, n};
use super::ritz::Ritz;
use crate::core::error::Result;

pub struct Project<S: Ops> {
    keep: Keep,
    /// Of one item of `x`.
    data: Hankel,
    /// Of what is lifted: with twice the coils when mirrored.
    lifts: Hankel,
    pub eig: Ritz<S>,
    /// The first step too refines a subspace, from a pseudo-random start.
    pub cold: bool,
    work: S::Work,
    lifted: S::Mat,
    product: S::Mat,
    pub gram: S::Mat,
    basis: S::Mat,
    pub gains: S::Real,
    /// The projected `x` of the last [`Project::apply`].
    pub z: S::Vector,
    /// `[x, xv]` and its projection, for the LORAKS `S` matrix.
    mirror: Option<(S::Vector, S::Vector)>,
}

impl<S: Ops> Project<S> {
    pub fn new(s: &S, data: Hankel, keep: Keep, full: bool, mirrored: bool) -> Result<Self> {
        let lifts = Hankel {
            coils: data.coils * (1 + usize::from(mirrored)),
            ..data
        };
        let rank = match keep {
            Keep::Rank(r) => Some(r),
            Keep::Threshold(_) => None,
        };
        let items = s.items();
        let eig = Ritz::new(s, lifts.cols(), rank, full)?;
        let k = eig.columns();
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
            product: s.mat(1, lifts.rows(), k)?,
            gram: s.mat(items, lifts.cols(), lifts.cols())?,
            basis: s.mat(items, lifts.cols(), k)?,
            gains: s.reals(items, k)?,
            z: s.vector(data.samples())?,
            mirror,
            eig,
            cold: false,
        })
    }

    pub fn apply(&mut self, s: &S, x: &S::Vector, first: bool) -> Result<()> {
        if let Some((xs, _)) = &mut self.mirror {
            s.stack(&self.data, x, xs)?;
        }
        let src = self.mirror.as_ref().map_or(x, |m| &m.0);
        for item in 0..s.items() {
            let scratch = (&mut self.lifted, &self.work);
            s.hankel_gram(&self.lifts, src, item, scratch, &mut self.gram)?;
        }
        if self.mirror.is_some() {
            s.symmetrize(&mut self.gram)?;
        }
        if first && self.cold {
            self.eig.seed(s)?;
        }
        self.eig
            .run(s, &self.work, &self.gram, first && !self.cold)?;
        s.gains(&self.eig.theta, self.keep, &mut self.gains)?;
        s.scale_cols(1.0, &self.eig.u, &self.gains, 0.0, &mut self.basis)?;
        for item in 0..s.items() {
            let src = self.mirror.as_ref().map_or(x, |m| &m.0);
            s.lift(&self.lifts, src, item, &mut self.lifted)?;
            s.gemm(
                &self.work,
                1.0,
                n(&self.lifted, 0),
                n(&self.basis, item),
                0.0,
                (&mut self.product, 0),
            )?;
            s.gemm(
                &self.work,
                1.0,
                n(&self.product, 0),
                h(&self.eig.u, item),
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
}

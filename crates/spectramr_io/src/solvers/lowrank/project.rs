//! One Cadzow step: lift every item to its Hankel matrix, project on the leading right singular
//! vectors and average back. Shared by `sake`, `loraks`, `cadzow` and `mussels`.

use super::Ops;
use super::dense::{Hankel, Keep, h, n};
use super::mirror::{self, Around};
use super::ritz::{Ritz, Start, TOLERANCE};
use crate::core::error::Result;
use crate::solvers::methods::{Inputs, Record, Stat};
use crate::solvers::space::per;

/// What the LORAKS `S` matrix lifts: `[x, xv]`, its projection, whose second half also holds the
/// values of `xv` that no sample gives, and every item's mirror centre.
struct Mirrored<S: Ops> {
    xs: S::Vector,
    zs: S::Vector,
    row: S::Scalars,
    col: S::Scalars,
}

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
    mirror: Option<Mirrored<S>>,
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
            let mut zs = s.vector(lifts.samples())?;
            s.zero(&mut zs)?;
            Some(Mirrored {
                xs: s.vector(lifts.samples())?,
                zs,
                row: s.scalars((data.h / 2) as f64)?,
                col: s.scalars((data.w / 2) as f64)?,
            })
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

    /// Mirrors every item about the peak of its measured samples of `y` ([`mirror::centres`]) and
    /// records it. A run that is not mirrored has nothing to do.
    pub fn mirror_about(
        &mut self,
        s: &S,
        (method, i): (&str, &Inputs<S>),
        y: &S::Vector,
        rec: &Record<S>,
    ) -> Result<()> {
        let Some(m) = &self.mirror else {
            return Ok(());
        };
        let masked = (&i.coils, i.mask.1, i.geometry);
        let at = (&m.row, &m.col);
        mirror::centres(s, method, &self.data, Around::Measured, masked, y, at)?;
        rec.put(s, Stat::MirrorRow, per(&m.row))?;
        rec.put(s, Stat::MirrorColumn, per(&m.col))
    }

    pub fn apply(&mut self, s: &S, x: &S::Vector) -> Result<()> {
        if let Some(m) = &mut self.mirror {
            s.stack(&self.data, (&m.row, &m.col), x, &m.zs, &mut m.xs)?;
        }
        let src = self.mirror.as_ref().map_or(x, |m| &m.xs);
        let mut held = false;
        for item in 0..s.items() {
            let scratch = (&mut self.lifted, &self.work);
            held = s.hankel_gram(&self.lifts, src, item, scratch, &mut self.gram)?;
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
            let src = self.mirror.as_ref().map_or(x, |m| &m.xs);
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
            let out = self.mirror.as_mut().map_or(&mut self.z, |m| &mut m.zs);
            s.unlift(&self.lifts, &self.lifted, item, out)?;
        }
        if let Some(m) = &self.mirror {
            s.fold(&self.data, (&m.row, &m.col), &m.zs, &mut self.z)?;
        }
        Ok(())
    }

    /// The share of every item's energy that the last [`Project::apply`] left out.
    pub fn tail(&self, s: &S, out: &S::Scalars) -> Result<()> {
        let theta = self.top.as_ref().map_or(&self.eig.theta, |t| &t.0);
        s.tail(&self.gram, theta, &self.gains, out)
    }
}

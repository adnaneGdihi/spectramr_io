//! The acceptance test of [`Ritz`] and what a failed one costs the item.

use super::super::Mirror;
use super::super::dense::Op as Factor;
use super::{PATIENCE, Ritz, products};
use crate::core::error::{Error, Result};
use crate::solvers::space::{Op, num, per};

/// Products a tight check spends on its bound: `||C^8||_F^(1/8)` at the last.
const SQUARINGS: usize = 3;
/// Most full steps a tight item waits between two tries.
const WAIT: f64 = 15.0;

impl<S: Mirror> Ritz<S> {
    /// An item that fails [`PATIENCE`] times in a row takes full decompositions to the end. The
    /// subspace steps are host-issued, so leaving them out costs one read per call.
    pub(super) fn count_failures(&mut self, s: &S) -> Result<()> {
        if self.tight {
            return self.back_off(s);
        }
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

    /// An item that fails waits before it tries again: not at all the first time, then 1, 3, 7
    /// and at most [`WAIT`] full steps. While every item waits the host counts the calls itself,
    /// so this reads once per try, as [`Self::count_failures`] does.
    fn back_off(&mut self, s: &S) -> Result<()> {
        let Some(sub) = &self.sub else {
            return Ok(());
        };
        let (wait, back, active) = (&sub.wait, &sub.back, &sub.active);
        let [failed, idle, next, ..] = &sub.s;
        s.map(Op::Within, per(wait), num(0.0), active)?;
        s.map(Op::Add, per(&self.tried), per(active), &self.tried)?;
        s.map(Op::Mul, per(&self.flags), per(active), failed)?;
        s.map(Op::Sub, num(1.0), per(active), idle)?;
        // wait = idle (wait - 1) + failed back
        s.map(Op::Sub, per(wait), num(1.0), next)?;
        s.map(Op::Mul, per(idle), per(next), next)?;
        s.map(Op::Mul, per(failed), per(back), wait)?;
        s.map(Op::Add, per(wait), per(next), wait)?;
        // back = idle back + failed min(2 back + 1, WAIT)
        s.map(Op::Add, per(back), per(back), next)?;
        s.map(Op::Add, per(next), num(1.0), next)?;
        s.map(Op::Min, per(next), num(WAIT), next)?;
        s.map(Op::Mul, per(failed), per(next), next)?;
        s.map(Op::Mul, per(idle), per(back), back)?;
        s.map(Op::Add, per(back), per(next), back)?;
        s.map(Op::Max, per(&self.flags), per(idle), &self.flags)?;
        if let Some(w) = s.read(wait)? {
            let least = w.iter().copied().fold(f64::INFINITY, f64::min);
            if least >= 1.0 && least.is_finite() {
                self.rest = least as usize;
                s.map(Op::Sub, per(wait), num(least), wait)?;
            }
        }
        Ok(())
    }

    /// Flags the items whose Ritz pairs are not the leading ones to [`TOLERANCE`]. `sub.r` comes
    /// in as `G U` and `theta`, `u` as the Ritz pairs.
    pub(super) fn check(&mut self, s: &S, work: &S::Work, g: &S::Mat) -> Result<()> {
        let Some(sub) = &mut self.sub else {
            return Ok(());
        };
        let (k, rank, tolerance) = (self.k, self.rank, self.tolerance);
        let levels = if self.tight { SQUARINGS } else { 1 };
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
        // ||C^p||_F^(1/p), p = 1, 2, 4, ..., bounds the largest eigenvalue outside, the tighter
        // the larger p. A tight check goes to p = 8, the others to p = 2 and only when failing.
        let [cut, outside, residual, gap, best, norm] = &sub.s;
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
        let failing = || Ok::<_, Error>(s.read(flags)?.is_none_or(|f| f.iter().any(|&f| f != 0.0)));
        s.frobenius(&sub.c, 0, outside)?;
        judge()?;
        // A tight check takes every level, so that it reads the host once, here, for the norm
        // by which it scales: unscaled, a high power could underflow to a bound of 0.
        let scales = if self.tight {
            s.map(Op::Add, per(outside), num(0.0), norm)?;
            s.read(norm)?
        } else if failing()? {
            None
        } else {
            return Ok(());
        };
        for level in 1..=levels {
            s.map(Op::Add, per(flags), num(0.0), best)?;
            let (src, dst) = if level % 2 == 1 {
                (&sub.c, &mut sub.c2)
            } else {
                (&sub.c2, &mut sub.c)
            };
            for at in 0..items {
                let factor = || Factor {
                    m: src,
                    at,
                    adjoint: false,
                };
                let f = scales.as_ref().map_or(1.0, |f| f[at]);
                let alpha = if level == 1 && f > 0.0 {
                    1.0 / (f * f)
                } else {
                    1.0
                };
                s.gemm(work, alpha, factor(), factor(), 0.0, (dst, at))?;
            }
            s.frobenius(dst, 0, outside)?;
            for _ in 0..level {
                s.map(Op::Sqrt, per(outside), num(0.0), outside)?;
            }
            if self.tight {
                s.map(Op::Mul, per(outside), per(norm), outside)?;
            }
            judge()?;
            // An item accepted by any bound stays accepted, whatever its neighbours do.
            s.map(Op::Min, per(flags), per(best), flags)?;
        }
        Ok(())
    }
}

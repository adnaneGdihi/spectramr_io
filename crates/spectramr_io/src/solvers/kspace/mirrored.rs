//! PRUNO's kernels on the coils beside their mirrored conjugates, `z = [x, xv]` with
//! `xv(k) = conj x(-k)` (AC-LORAKS), and the normal operator of both forms.

use super::nullspace::Ops;
use super::spirit_op::Spirit;
use crate::core::error::Result;
use crate::solvers::lowrank::dense::Hankel;
use crate::solvers::lowrank::opposite;
use crate::solvers::space::{Coils, Lead};

/// The mask's samples whose mirror sample is in it too: there both halves of `z` are data.
pub(super) fn symmetric(geometry: &[f32], g: &Hankel) -> Vec<f32> {
    let plane = g.h * g.w;
    (geometry.iter().enumerate())
        .map(|(e, &v)| {
            let (r, q) = opposite(g, e % plane / g.w, e % g.w);
            v * geometry[e - e % plane + r * g.w + q]
        })
        .collect()
}

pub(super) struct Mirrored<S: Ops> {
    /// The plane and coils of `x`, with a one-tap window.
    pub g: Hankel,
    pub c: Coils,
    pub free: (S::Weights, Lead),
    pub held: S::Vector,
    pub z: S::Vector,
    pub w: S::Vector,
}

/// `out = P M x`, or `P M P x`. Where the coils are mirrored `M` is `E^H M_z E / 2`, `E x = z`:
/// the mean of the first half of `M_z z` and the mirrored conjugate of the second.
pub(super) struct Normal<S: Ops> {
    pub spirit: Spirit<S>,
    pub mirror: Option<Mirrored<S>>,
}

impl<S: Ops> Normal<S> {
    pub fn apply(
        &mut self,
        s: &S,
        x: &S::Vector,
        (free, whole): (bool, bool),
        out: &mut S::Vector,
    ) -> Result<()> {
        let Some(m) = &mut self.mirror else {
            return self.spirit.normal_matrix(s, x, (free, whole), out);
        };
        s.copy(x, &mut m.held)?;
        if free {
            s.weigh(&m.c, (&m.free.0, m.free.1), &mut m.held)?;
        }
        s.stack(&m.g, &m.held, &mut m.z)?;
        self.spirit
            .normal_matrix(s, &m.z, (false, true), &mut m.w)?;
        s.fold(&m.g, &m.w, out)?;
        if !whole {
            s.weigh(&m.c, (&m.free.0, m.free.1), out)?;
        }
        Ok(())
    }
}

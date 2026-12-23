//! `R(x) + mu/2 ||x||^2` for a 1-homogeneous `R`, the elastic net when `R` is an L1 norm:
//! `prox_t(v) = prox_{t R}(v) / (1 + t mu)`.

use super::super::space::{Op, Space, per};
use super::{Prox, l2::L2};
use crate::core::error::Result;

pub struct Elastic<S: Space, R> {
    r: R,
    l2: Option<(L2<S>, S::Scalars)>,
}

impl<S: Space, R: Prox<S>> Elastic<S, R> {
    /// `None` is `R` alone and costs nothing.
    pub fn new(s: &S, r: R, mu: Option<S::Scalars>) -> Result<Self> {
        let l2 = match mu {
            Some(mu) => Some((L2::new(s, mu)?, s.scalars(0.0)?)),
            None => None,
        };
        Ok(Elastic { r, l2 })
    }
}

impl<S: Space, R: Prox<S>> Prox<S> for Elastic<S, R> {
    fn moving(&self) -> bool {
        self.r.moving()
    }

    fn value(&mut self, s: &S, x: &S::Vector, out: &S::Scalars) -> Result<()> {
        self.r.value(s, x, out)?;
        let Some((l2, part)) = &mut self.l2 else {
            return Ok(());
        };
        l2.value(s, x, part)?;
        s.map(Op::Add, per(out), per(part), out)
    }

    fn prox(&mut self, s: &S, step: &S::Scalars, x: &mut S::Vector) -> Result<()> {
        self.r.prox(s, step, x)?;
        match &mut self.l2 {
            Some((l2, _)) => l2.prox(s, step, x),
            None => Ok(()),
        }
    }
}

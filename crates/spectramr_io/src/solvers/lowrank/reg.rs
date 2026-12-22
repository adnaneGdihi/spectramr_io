//! `lam` times the sum of the nuclear norms of the blocks of the Casorati matrix: global low rank
//! with one block over the plane, locally low rank with small ones.

use super::Ops;
use super::tiles::Tiling;
use crate::core::error::Result;
use crate::rng::Stream;
use crate::solvers::reg::{Pair, Prox};
use crate::solvers::space::{Op, per};

pub const PAIR: Pair = Pair {
    g: "nuclear",
    transform: "blocks_of_casorati",
    exact_prox: true,
    quadratic: false,
};

pub struct LowRank<S: Ops> {
    lam: S::Scalars,
    t: S::Scalars,
    tiles: Tiling,
    work: S::Vector,
    /// The shifts' stream and the proxes taken; `None` keeps the tiling at its shift.
    draws: Option<(Stream, u64)>,
}

impl<S: Ops> LowRank<S> {
    /// With `seed` each prox draws its own tiling shift, the same for every item.
    pub fn new(s: &S, lam: S::Scalars, tiles: Tiling, seed: Option<u64>) -> Result<Self> {
        Ok(LowRank {
            t: s.scalars(0.0)?,
            work: s.vector(s.svt_work(&tiles))?,
            draws: seed.map(|v| (Stream::from_owner_seed(v), 0)),
            lam,
            tiles,
        })
    }
}

impl<S: Ops> Prox<S> for LowRank<S> {
    /// On the fixed tiling: the shifted ones have no objective in common.
    fn value(&mut self, s: &S, x: &S::Vector, out: &S::Scalars) -> Result<()> {
        s.block_nuclear(&self.tiles, &mut self.work, x, out)?;
        s.map(Op::Mul, per(out), per(&self.lam), out)
    }

    fn prox(&mut self, s: &S, step: &S::Scalars, x: &mut S::Vector) -> Result<()> {
        let mut tiles = self.tiles;
        if let Some((stream, k)) = &mut self.draws {
            let mut u = [0u32; 2];
            stream.fill_u32(2 * *k, &mut u)?;
            tiles.shift = (u[0] as usize % tiles.block.0, u[1] as usize % tiles.block.1);
            *k += 1;
        }
        s.map(Op::Mul, per(step), per(&self.lam), &self.t)?;
        s.svt(&tiles, &self.t, &mut self.work, x)
    }
}

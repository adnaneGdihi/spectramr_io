//! The random plane shifts a regulariser draws per prox, the same for every item so that an item
//! does not depend on its batch.

use crate::core::error::{Error, Result};
use crate::rng::Stream;
use crate::rng::seed::{Item, derive_seed};
use crate::solvers::params::Params;

pub struct Shifts {
    stream: Stream,
    taken: u64,
}

/// What the options `shift` and `seed` of `method` ask for: a derived seed for `random`.
pub fn seed(method: &str, p: &Params) -> Result<Option<u64>> {
    match (p.text("shift")?, p.integer("seed")?) {
        ("random", Some(root)) => {
            let path = format!("solvers:{method}:shift");
            derive_seed(Item::Int(root.into()), &path, &[]).map(Some)
        }
        ("random", None) => Err(Error::Value(format!(
            "{method}: shift=\"random\" requires seed"
        ))),
        _ => Ok(None),
    }
}

impl Shifts {
    /// From a derived seed.
    pub fn new(seed: u64) -> Self {
        Shifts {
            stream: Stream::from_owner_seed(seed),
            taken: 0,
        }
    }

    /// The next shift below `period` along each axis: draws `2k` and `2k + 1` for the `k`-th.
    pub fn next(&mut self, period: (usize, usize)) -> Result<(usize, usize)> {
        let mut u = [0u32; 2];
        self.stream.fill_u32(2 * self.taken, &mut u)?;
        self.taken += 1;
        Ok((u[0] as usize % period.0, u[1] as usize % period.1))
    }
}

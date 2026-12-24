//! Cartesian SENSE cut into blocks of coils, `A = (A_1, .., A_B)` with `A_b = M F S_b`: what the
//! block and stochastic methods visit one at a time. The blocks are runs of consecutive coils whose
//! sizes differ by at most one, and one pass over all of them costs one `A^H A`.

use crate::core::error::{Error, Result};
use crate::rng::Stream;
use crate::rng::seed::{Item, derive_seed};
use crate::sample::args::Ty;
use crate::solvers::Backend;
use crate::solvers::ops::Operator;
use crate::solvers::params::{Default, Must, ParamSpec, Params};
use crate::solvers::space::{Coils, Lead, Op, Space, num, per};

/// How many blocks a method cuts the coils into.
pub const BLOCKS: ParamSpec = ParamSpec {
    name: "blocks",
    ty: Ty::Maybe(&Ty::Int),
    default: Default::None,
    must: Must::AtLeast(1.0),
    doc: "Blocks of consecutive coils, at most the coils of the data; None: one per coil.",
};

/// The number of blocks a call asks for.
pub fn count(name: &str, p: &Params, coils: usize) -> Result<usize> {
    match p.integer("blocks")? {
        None => Ok(coils),
        Some(b) if b as usize <= coils => Ok(b as usize),
        Some(b) => Err(Error::Value(format!(
            "{name}: {b} blocks of {coils} coils; a block needs a coil"
        ))),
    }
}

struct Block<S: Space> {
    c: Coils,
    /// The first coil.
    from: usize,
    maps: Option<S::Vector>,
    /// Coil data of the block.
    y: S::Vector,
}

pub struct Blocks<S: Space> {
    blocks: Vec<Block<S>>,
    mask: S::Weights,
    lead: Lead,
    /// `M^2` in the DFT's order.
    power: S::Weights,
    tmp: S::Vector,
    image: S::Vector,
    /// The bound of `||A||^2` of all blocks.
    top: S::Scalars,
    c: Coils,
}

impl<S: Backend> Blocks<S> {
    /// `blocks` blocks of the call's coils; the maps of each item are copied apart.
    pub fn new(
        s: &S,
        c: Coils,
        maps: Option<&S::Vector>,
        (mask, lead): (S::Weights, Lead),
        blocks: usize,
    ) -> Result<Self> {
        if maps.is_none() && (c.coils, c.sets) != (1, 1) || c.grid.frames != 1 {
            return Err(Error::Value(format!(
                "blocks of coils need coil maps and one frame, got {c:?}"
            )));
        }
        let hw = c.grid.n();
        let own = Lead {
            items: c.grid.items,
            frames: c.grid.frames,
        };
        // S 1: the maps of every item, whatever items share them.
        let all = match maps {
            Some(m) => {
                let (mut one, mut all) = (s.vector(c.image())?, s.vector(c.data())?);
                s.fill(1.0, &mut one)?;
                s.expand(&c, m, &one, &mut all)?;
                Some(all)
            }
            None => None,
        };
        let mut list = Vec::with_capacity(blocks);
        for b in 0..blocks {
            let (from, to) = (b * c.coils / blocks, (b + 1) * c.coils / blocks);
            let part = Coils {
                coils: to - from,
                maps: own,
                ..c
            };
            let maps = match &all {
                Some(all) => {
                    let mut v = s.vector(part.data())?;
                    s.part((all, from * hw), (&mut v, 0), part.data())?;
                    Some(v)
                }
                None => None,
            };
            list.push(Block {
                y: s.vector(part.data())?,
                c: part,
                from,
                maps,
            });
        }
        let plane = (c.grid.h, c.grid.w);
        let power = s.dft_order((&mask, lead), plane, true)?;
        let (top, peak) = (s.scalars(1.0)?, s.scalars(1.0)?);
        s.weight_peak((&power, lead), plane, &peak)?;
        if let Some(m) = maps {
            s.map_power(&c, m, &top)?;
        }
        s.map(Op::Mul, per(&top), per(&peak), &top)?;
        Ok(Blocks {
            power,
            top,
            image: s.vector(c.image())?,
            c,
            tmp: s.vector(c.data())?,
            blocks: list,
            mask,
            lead,
        })
    }

    pub fn len(&self) -> usize {
        self.blocks.len()
    }

    /// Elements of the data of block `b`.
    pub fn data_len(&self, b: usize) -> usize {
        self.blocks[b].c.data()
    }

    /// The part of the coil data `y` that belongs to block `b`, times `M`.
    pub fn cut(&mut self, s: &S, b: usize, y: &S::Vector, out: &mut S::Vector) -> Result<()> {
        let k = &self.blocks[b];
        s.part((y, k.from * self.c.grid.n()), (&mut *out, 0), k.c.data())?;
        s.weigh(&k.c, (&self.mask, self.lead), out)
    }

    /// `A_b x`, in the block's own buffer until the next use of the block.
    pub fn forward(&mut self, s: &S, b: usize, x: &S::Vector) -> Result<&mut S::Vector> {
        let k = &mut self.blocks[b];
        match &k.maps {
            Some(m) => s.expand(&k.c, m, x, &mut k.y)?,
            None => s.copy(x, &mut k.y)?,
        }
        s.fft2c((k.c.grid.h, k.c.grid.w), false, &mut k.y, &mut self.tmp)?;
        s.weigh(&k.c, (&self.mask, self.lead), &mut k.y)?;
        Ok(&mut k.y)
    }

    /// `x = A_b^H y`.
    pub fn adjoint(&mut self, s: &S, b: usize, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        s.copy(y, &mut self.blocks[b].y)?;
        self.home(s, b, 1, x)
    }

    /// `x = S_b^H F^H M^power` of the block's own buffer, as [`Blocks::forward`] returns it.
    pub fn home(&mut self, s: &S, b: usize, power: usize, x: &mut S::Vector) -> Result<()> {
        let k = &mut self.blocks[b];
        for _ in 0..power {
            s.weigh(&k.c, (&self.mask, self.lead), &mut k.y)?;
        }
        s.fft2c((k.c.grid.h, k.c.grid.w), true, &mut k.y, &mut self.tmp)?;
        match &k.maps {
            Some(m) => s.combine(&k.c, m, &k.y, x),
            None => s.copy(&k.y, x),
        }
    }

    /// `x = A^H M^(power - 1) y` over all blocks.
    fn whole(&mut self, s: &S, y: &S::Vector, power: usize, x: &mut S::Vector) -> Result<()> {
        let mut part = s.vector(self.c.image())?;
        s.zero(x)?;
        for b in 0..self.len() {
            let k = &mut self.blocks[b];
            s.part((y, k.from * self.c.grid.n()), (&mut k.y, 0), k.c.data())?;
            self.home(s, b, power, &mut part)?;
            s.axpby(num(1.0), &part, num(1.0), x)?;
        }
        Ok(())
    }

    /// `out = A_b^H A_b x`.
    pub fn normal(&mut self, s: &S, b: usize, x: &S::Vector, out: &mut S::Vector) -> Result<()> {
        let k = &mut self.blocks[b];
        let w = (&self.power, self.lead);
        s.gram(&k.c, k.maps.as_ref(), w, x, (&mut k.y, out))
    }

    /// The bound of `||A_b||^2` into the first of the two scalars.
    pub fn bound_of(
        &mut self,
        s: &S,
        b: usize,
        (out, peak): (&S::Scalars, &S::Scalars),
    ) -> Result<()> {
        let k = &self.blocks[b];
        let plane = (k.c.grid.h, k.c.grid.w);
        s.weight_peak((&self.power, self.lead), plane, peak)?;
        match &k.maps {
            Some(m) => s.map_power(&k.c, m, out)?,
            None => s.map(Op::Add, num(1.0), num(0.0), out)?,
        }
        s.map(Op::Mul, per(out), per(peak), out)
    }
}

impl<S: Backend> Operator<S> for Blocks<S> {
    fn image_len(&self) -> usize {
        self.c.image()
    }

    fn data_len(&self) -> usize {
        self.c.data()
    }

    fn forward(&mut self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        for b in 0..self.len() {
            let (at, len) = (self.blocks[b].from * self.c.grid.n(), self.data_len(b));
            s.part((Blocks::forward(self, s, b, x)?, 0), (&mut *y, at), len)?;
        }
        Ok(())
    }

    /// Setup only: it takes a buffer.
    fn adjoint(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.whole(s, y, 1, x)
    }

    /// Setup only: it takes a buffer.
    fn rhs(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.whole(s, y, 2, x)
    }

    fn normal(&mut self, s: &S, x: &S::Vector, out: &mut S::Vector) -> Result<()> {
        s.zero(out)?;
        for k in &mut self.blocks {
            let w = (&self.power, self.lead);
            s.gram(&k.c, k.maps.as_ref(), w, x, (&mut k.y, &mut self.image))?;
            s.axpby(num(1.0), &self.image, num(1.0), out)?;
        }
        Ok(())
    }

    fn misfit(
        &mut self,
        s: &S,
        x: Option<&S::Vector>,
        y: &S::Vector,
        out: &S::Scalars,
    ) -> Result<()> {
        let part = s.scalars(0.0)?;
        s.map(Op::Add, num(0.0), num(0.0), out)?;
        for b in 0..self.len() {
            let mut r = s.vector(self.data_len(b))?;
            self.cut(s, b, y, &mut r)?;
            if let Some(x) = x {
                s.axpby(num(1.0), Blocks::forward(self, s, b, x)?, num(-1.0), &mut r)?;
            }
            s.dot(&r, &r, &part)?;
            s.map(Op::Add, per(out), per(&part), out)?;
        }
        Ok(())
    }

    fn bound(&mut self, s: &S, out: &S::Scalars) -> Result<bool> {
        s.map(Op::Add, per(&self.top), num(0.0), out)?;
        Ok(true)
    }
}

/// The root of a method's random block order.
pub const SEED: ParamSpec = ParamSpec {
    name: "seed",
    ty: Ty::Maybe(&Ty::Int),
    default: Default::None,
    must: Must::AtLeast(0.0),
    doc: "Required: the root the block order derives from; every item visits the same blocks.",
};

/// A method's seeded draws, the same on every backend and for every item.
pub struct Draws {
    stream: Stream,
    taken: u64,
}

impl Draws {
    /// From the option [`SEED`] of `method`.
    pub fn new(method: &str, p: &Params) -> Result<Self> {
        let Some(root) = p.integer("seed")? else {
            return Err(Error::Value(format!("{method}: seed is required")));
        };
        let path = format!("solvers:{method}:blocks");
        Ok(Draws {
            stream: Stream::from_owner_seed(derive_seed(Item::Int(root.into()), &path, &[])?),
            taken: 0,
        })
    }

    /// 32 fresh bits.
    pub fn next(&mut self) -> Result<u32> {
        let mut u = [0u32];
        self.stream.fill_u32(self.taken, &mut u)?;
        self.taken += 1;
        Ok(u[0])
    }
}

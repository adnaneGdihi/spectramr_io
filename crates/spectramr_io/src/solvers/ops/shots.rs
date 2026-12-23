//! SENSE of all shots of a multi-shot scan, `A_s x = M_s F S (exp(i phi_s) x)`: their rows are
//! disjoint, so the operator is the sum. The shots share one coil buffer and one transform buffer.

use super::super::space::{Coils, Lead, Op, num, per};
use super::Operator;
use crate::core::error::Result;
use crate::solvers::Backend;

pub struct Shot<S: Backend> {
    /// The sampled rows, `(lead, h, w)`.
    pub mask: S::Weights,
    /// `M^2` in the DFT's order.
    pub power: S::Weights,
    /// `exp(i phi_s)`, one image per item, once it is known.
    pub phasor: Option<S::Vector>,
}

pub struct Shots<S: Backend> {
    c: Coils,
    maps: S::Vector,
    lead: Lead,
    pub shots: Vec<Shot<S>>,
    /// Restricts the operator to one shot.
    pub alone: Option<usize>,
    y: S::Vector,
    tmp: S::Vector,
    image: S::Vector,
    turned: S::Vector,
    part: S::Scalars,
}

impl<S: Backend> Shots<S> {
    pub fn new(
        s: &S,
        c: Coils,
        maps: S::Vector,
        (lead, shots): (Lead, Vec<Shot<S>>),
    ) -> Result<Self> {
        Ok(Shots {
            y: s.vector(c.data())?,
            tmp: s.vector(c.data())?,
            image: s.vector(c.image())?,
            turned: s.vector(c.image())?,
            part: s.scalars(0.0)?,
            c,
            maps,
            lead,
            shots,
            alone: None,
        })
    }

    fn plane(&self) -> (usize, usize) {
        (self.c.grid.h, self.c.grid.w)
    }

    fn range(&self) -> std::ops::Range<usize> {
        match self.alone {
            Some(n) => n..n + 1,
            None => 0..self.shots.len(),
        }
    }

    /// `y = M_n F S (phi_n x)` into the coil buffer.
    fn encode(&mut self, s: &S, n: usize, x: &S::Vector) -> Result<()> {
        let plane = self.plane();
        let x = match &self.shots[n].phasor {
            Some(p) => {
                s.times(self.c.grid, p, x, &mut self.turned)?;
                &self.turned
            }
            None => x,
        };
        s.expand(&self.c, &self.maps, x, &mut self.y)?;
        s.fft2c(plane, false, &mut self.y, &mut self.tmp)
    }

    /// `x += conj(phi_n) v` of the image buffer `v`.
    fn turn_back(&mut self, s: &S, n: usize, x: &mut S::Vector) -> Result<()> {
        match &self.shots[n].phasor {
            Some(p) => {
                let g = self.c.grid;
                let one = Coils {
                    grid: g,
                    sets: 1,
                    coils: 1,
                    maps: Lead {
                        items: g.items,
                        frames: g.frames,
                    },
                };
                s.combine(&one, p, &self.image, &mut self.turned)?;
                s.axpby(num(1.0), &self.turned, num(1.0), x)
            }
            None => s.axpby(num(1.0), &self.image, num(1.0), x),
        }
    }

    /// `x = sum_n conj(phi_n) S^H F^H M_n^power y`.
    fn back(&mut self, s: &S, y: &S::Vector, power: usize, x: &mut S::Vector) -> Result<()> {
        s.zero(x)?;
        for n in self.range() {
            s.copy(y, &mut self.y)?;
            for _ in 0..power {
                s.weigh(&self.c, (&self.shots[n].mask, self.lead), &mut self.y)?;
            }
            s.fft2c(self.plane(), true, &mut self.y, &mut self.tmp)?;
            s.combine(&self.c, &self.maps, &self.y, &mut self.image)?;
            self.turn_back(s, n, x)?;
        }
        Ok(())
    }
}

impl<S: Backend> Operator<S> for Shots<S> {
    fn image_len(&self) -> usize {
        self.c.image()
    }

    fn data_len(&self) -> usize {
        self.c.data()
    }

    fn forward(&mut self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        s.zero(y)?;
        for n in self.range() {
            self.encode(s, n, x)?;
            s.weigh(&self.c, (&self.shots[n].mask, self.lead), &mut self.y)?;
            s.axpby(num(1.0), &self.y, num(1.0), y)?;
        }
        Ok(())
    }

    fn adjoint(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.back(s, y, 1, x)
    }

    fn rhs(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.back(s, y, 2, x)
    }

    fn normal(&mut self, s: &S, x: &S::Vector, out: &mut S::Vector) -> Result<()> {
        s.zero(out)?;
        for n in self.range() {
            let shot = &self.shots[n];
            let x = match &shot.phasor {
                Some(p) => {
                    s.times(self.c.grid, p, x, &mut self.turned)?;
                    &self.turned
                }
                None => x,
            };
            let w = (&shot.power, self.lead);
            s.gram(
                &self.c,
                Some(&self.maps),
                w,
                x,
                (&mut self.y, &mut self.image),
            )?;
            self.turn_back(s, n, out)?;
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
        s.map(Op::Add, num(0.0), num(0.0), out)?;
        for n in self.range() {
            match x {
                Some(x) => {
                    self.encode(s, n, x)?;
                    s.axpby(num(-1.0), y, num(1.0), &mut self.y)?;
                }
                None => s.copy(y, &mut self.y)?,
            }
            s.weigh(&self.c, (&self.shots[n].mask, self.lead), &mut self.y)?;
            s.dot(&self.y, &self.y, &self.part)?;
            s.map(Op::Add, per(out), per(&self.part), out)?;
        }
        Ok(())
    }

    /// Of one shot alone, `||S||^2 max |M|^2`; none is known for the sum.
    fn bound(&mut self, s: &S, out: &S::Scalars) -> Result<bool> {
        let Some(n) = self.alone else {
            return Ok(false);
        };
        let peak = s.scalars(1.0)?;
        s.weight_peak((&self.shots[n].power, self.lead), self.plane(), &peak)?;
        s.map_power(&self.c, &self.maps, out)?;
        s.map(Op::Mul, per(out), per(&peak), out)?;
        Ok(true)
    }
}

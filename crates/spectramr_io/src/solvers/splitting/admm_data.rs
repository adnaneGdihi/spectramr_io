//! The data term of SDMM (Setzer, Steidl and Teuber 2010; Combettes and Pesquet 2011) as one more
//! split of [`super::admm`]: `z_0 = A x` with its own penalty `r`, `q = A x + w_0`,
//! `z_0+ = (y + r q) / (1 + r)` and `w_0+ = q - z_0+ = (q - y) / (1 + r)`.
//!
//! From `z_0 = A x_0` and `w_0 = 0` both stay `A p - c y` for an image `p` and a number `c`, so
//! they are held as `(p, c)` and an iteration takes `A^H A` once more and `A` only to test.

use super::super::ops::Operator;
use super::super::space::{Coef, Op, Space, num, per};
use crate::core::error::Result;

/// `A p - c y`.
struct Held<S: Space> {
    p: S::Vector,
    c: f64,
}

pub struct DataSplit<S: Space> {
    r: f64,
    z: Held<S>,
    w: Held<S>,
    /// `z_0+ - z_0`.
    moved: Held<S>,
    image: S::Vector,
    /// `A` of something, and `y` as `A` weighs it.
    ax: S::Vector,
    my: S::Vector,
}

impl<S: Space> DataSplit<S> {
    /// With the penalty `r > 0`, from the image `x0`.
    pub fn new(s: &S, r: f64, a: &impl Operator<S>, my: S::Vector, x0: &S::Vector) -> Result<Self> {
        let n = a.image_len();
        let held = || -> Result<Held<S>> {
            Ok(Held {
                p: s.vector(n)?,
                c: 0.0,
            })
        };
        let mut d = DataSplit {
            r,
            z: held()?,
            w: held()?,
            moved: held()?,
            image: s.vector(n)?,
            ax: s.vector(a.data_len())?,
            my,
        };
        s.copy(x0, &mut d.z.p)?;
        Ok(d)
    }

    pub fn penalty(&self) -> f64 {
        self.r
    }

    /// `rhs = r A^H (z_0 - w_0)`, in place of ADMM's `A^H y`.
    pub fn target(
        &mut self,
        s: &S,
        a: &mut impl Operator<S>,
        b: &S::Vector,
        rhs: &mut S::Vector,
    ) -> Result<()> {
        s.axpbz(num(-1.0), &self.w.p, num(1.0), &self.z.p, &mut self.image)?;
        a.normal(s, &self.image, rhs)?;
        s.axpby(num(-self.r * (self.z.c - self.w.c)), b, num(self.r), rhs)
    }

    /// The updates at the new `x`, over-relaxed by `alpha`.
    pub fn update(&mut self, s: &S, alpha: f64, x: &S::Vector) -> Result<()> {
        let (rest, part) = (1.0 - alpha, 1.0 / (1.0 + self.r));
        let (z, w) = (&mut self.z, &mut self.w);
        // q in w's place, w+ = (q - y) / (1 + r), z+ - z = q - w+ - z.
        s.axpby(num(alpha), x, num(1.0), &mut w.p)?;
        s.axpby(num(rest), &z.p, num(1.0), &mut w.p)?;
        let c = rest * z.c + w.c;
        s.axpbz(num(1.0 - part), &w.p, num(-1.0), &z.p, &mut self.moved.p)?;
        s.scale(num(part), &mut w.p)?;
        w.c = part * (c + 1.0);
        self.moved.c = c - w.c - z.c;
        s.axpby(num(1.0), &self.moved.p, num(1.0), &mut z.p)?;
        z.c += self.moved.c;
        Ok(())
    }

    /// Adds `L ||A x - z_0+||^2` to `size`, `L` the bound of `||A||^2` that puts it in the units of
    /// `A^H y`, and `r A^H (z_0+ - z_0 - (alpha - 1) (A x - z_0))` to `sum`.
    pub fn residual(
        &mut self,
        s: &S,
        a: &mut impl Operator<S>,
        (b, x, alpha): (&S::Vector, &S::Vector, f64),
        sum: &mut S::Vector,
        (size, part, lipschitz): (&S::Scalars, &S::Scalars, Coef<S::Scalars>),
    ) -> Result<()> {
        s.axpbz(num(-1.0), &self.z.p, num(1.0), x, &mut self.image)?;
        a.forward(s, &self.image, &mut self.ax)?;
        s.axpby(num(self.z.c), &self.my, num(1.0), &mut self.ax)?;
        s.dot(&self.ax, &self.ax, part)?;
        s.map(Op::Mul, per(part), lipschitz, part)?;
        s.map(Op::Add, per(size), per(part), size)?;
        if alpha != 1.0 {
            let moved = &mut self.moved;
            s.axpby(num(alpha - 1.0), &self.z.p, num(2.0 - alpha), &mut moved.p)?;
            s.axpby(num(1.0 - alpha), x, num(1.0), &mut moved.p)?;
            moved.c = (2.0 - alpha) * moved.c + (alpha - 1.0) * self.z.c;
        }
        a.normal(s, &self.moved.p, &mut self.image)?;
        s.axpby(num(-self.moved.c), b, num(1.0), &mut self.image)?;
        s.axpby(num(self.r), &self.image, num(1.0), sum)
    }
}

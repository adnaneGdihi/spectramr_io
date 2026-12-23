//! `A x = M sum_s P_s F S_s x_s`: SENSE of slices collapsed into one plane, `P_s` the CAIPI phase of
//! slice `s` ([`super::sms`]), for shifts of any size. A transform for each slice and coil; the normal
//! operator is that of SENSE ([`Space::gram`]) where the mask allows it ([`Ops::turned`]).

use super::super::lowrank;
use super::super::ops::Operator;
use super::super::space::{Coils, Grid, Lead, Op, Space, num, per};
use super::sms::{Ops, Sms, Turned};
use crate::core::error::{Error, Result};

/// The coil images of every slice: the slices as frames, each with its own maps.
fn slices(c: Coils) -> Coils {
    Coils {
        grid: Grid {
            frames: c.sets,
            ..c.grid
        },
        sets: 1,
        coils: c.coils,
        maps: Lead {
            items: c.maps.items,
            frames: c.sets,
        },
    }
}

/// `S max_s ||S_s||^2 max |M|^2 >= ||A||^2`, whatever the shifts:
/// `||sum_s A_s x_s|| <= max_s ||A_s|| sum_s ||x_s||`.
pub fn bound<S: Space>(
    s: &S,
    c: Coils,
    maps: &S::Vector,
    (mask, lead): (&S::Weights, Lead),
) -> Result<S::Scalars> {
    let (top, peak) = (s.scalars(0.0)?, s.scalars(1.0)?);
    s.weight_peak((mask, lead), (c.grid.h, c.grid.w), &peak)?;
    s.map_power(&slices(c), maps, &top)?;
    s.map(Op::Mul, per(&top), num(c.sets as f64), &top)?;
    for _ in 0..2 {
        s.map(Op::Mul, per(&top), per(&peak), &top)?;
    }
    Ok(top)
}

/// `A` with one coil image per slice and coil in the scratch.
pub struct SmsSense<'a, S: Space> {
    /// The data: one plane per coil.
    c: Coils,
    /// The slices as frames, each with its own maps.
    each: Coils,
    m: Sms,
    maps: S::Vector,
    /// The shifts, and their negatives: [`Ops::unshift`] applies `conj(P)`.
    shifts: &'a S::Weights,
    back: S::Weights,
    /// `S` complex ones.
    ones: S::Weights,
    mask: (S::Weights, Lead),
    turned: Turned<S::Weights>,
    /// One plane per coil; taken while an operation borrows the rest.
    y: Option<S::Vector>,
    z: S::Vector,
    tmp: S::Vector,
    top: S::Scalars,
}

impl<'a, S: Ops + lowrank::Ops> SmsSense<'a, S> {
    /// `shifts` on the backend and on the host; `top` a [`bound`].
    pub fn new(
        s: &S,
        (c, m): (Coils, Sms),
        maps: S::Vector,
        (shifts, values): (&'a S::Weights, &[f32]),
        mask: (S::Weights, Lead),
        top: S::Scalars,
    ) -> Result<Self> {
        let all = c.sets * c.data();
        Ok(SmsSense {
            c,
            each: slices(c),
            m,
            maps,
            shifts,
            back: s.weights(&values.iter().map(|d| -d).collect::<Vec<_>>())?,
            ones: s.weights(&[1.0, 0.0].repeat(m.slices))?,
            turned: s.turned(values, m, (c.grid.h, c.grid.w), (&mask.0, mask.1))?,
            mask,
            y: Some(s.vector(c.data())?),
            z: s.vector(all)?,
            tmp: s.vector(all)?,
            top,
        })
    }

    fn plane(&self) -> (usize, usize) {
        (self.c.grid.h, self.c.grid.w)
    }

    /// The coil data as one plane, whose frames are the slices.
    fn coil_planes(&self) -> (usize, usize) {
        (self.c.coils * self.c.grid.h, self.c.grid.w)
    }

    /// `y = M^power sum_s P_s F S_s x_s`.
    fn model(&mut self, s: &S, x: &S::Vector, power: usize, y: &mut S::Vector) -> Result<()> {
        s.expand(&self.each, &self.maps, x, &mut self.z)?;
        s.fft2c(self.plane(), false, &mut self.z, &mut self.tmp)?;
        s.unshift(&self.back, self.m, self.plane(), &mut self.z)?;
        let shape = (1, self.m.slices);
        s.mix_frames(&self.ones, shape, self.coil_planes(), &self.z, y)?;
        self.weigh(s, power, y)
    }

    fn weigh(&self, s: &S, power: usize, y: &mut S::Vector) -> Result<()> {
        (0..power).try_for_each(|_| s.weigh(&self.c, (&self.mask.0, self.mask.1), y))
    }

    /// `x_s = S_s^H F^H conj(P_s) y`.
    fn split(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        let shape = (self.m.slices, 1);
        s.mix_frames(&self.ones, shape, self.coil_planes(), y, &mut self.z)?;
        s.unshift(self.shifts, self.m, self.plane(), &mut self.z)?;
        s.fft2c(self.plane(), true, &mut self.z, &mut self.tmp)?;
        s.combine(&self.each, &self.maps, &self.z, x)
    }

    /// `f` with the coil data of the scratch out of `self`.
    fn with_data(&mut self, f: impl FnOnce(&mut Self, &mut S::Vector) -> Result<()>) -> Result<()> {
        let Some(mut y) = self.y.take() else {
            return Err(Error::Value("sms_sense: its coil data are in use".into()));
        };
        let done = f(self, &mut y);
        self.y = Some(y);
        done
    }
}

impl<S: Ops + lowrank::Ops> Operator<S> for SmsSense<'_, S> {
    fn image_len(&self) -> usize {
        self.c.image()
    }

    fn data_len(&self) -> usize {
        self.c.data()
    }

    fn forward(&mut self, s: &S, x: &S::Vector, y: &mut S::Vector) -> Result<()> {
        self.model(s, x, 1, y)
    }

    fn adjoint(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.with_data(|a, d| {
            s.copy(y, d)?;
            a.weigh(s, 1, d)?;
            a.split(s, d, x)
        })
    }

    fn rhs(&mut self, s: &S, y: &S::Vector, x: &mut S::Vector) -> Result<()> {
        self.with_data(|a, d| {
            s.copy(y, d)?;
            a.weigh(s, 2, d)?;
            a.split(s, d, x)
        })
    }

    fn normal(&mut self, s: &S, x: &S::Vector, out: &mut S::Vector) -> Result<()> {
        self.with_data(|a, d| {
            if !matches!(a.turned, Turned::All(_)) {
                a.model(s, x, 2, d)?;
                a.split(s, d, out)?;
            }
            let (Turned::Some(w) | Turned::All(w)) = &a.turned else {
                return Ok(());
            };
            s.gram(&a.c, Some(&a.maps), (w, a.mask.1), x, (d, out))
        })
    }

    fn misfit(
        &mut self,
        s: &S,
        x: Option<&S::Vector>,
        y: &S::Vector,
        out: &S::Scalars,
    ) -> Result<()> {
        self.with_data(|a, d| {
            match x {
                Some(x) => {
                    a.model(s, x, 0, d)?;
                    s.axpby(num(-1.0), y, num(1.0), d)?;
                }
                None => s.copy(y, d)?,
            }
            a.weigh(s, 1, d)?;
            s.dot(d, d, out)
        })
    }

    fn bound(&mut self, s: &S, out: &S::Scalars) -> Result<bool> {
        s.map(Op::Add, per(&self.top), num(0.0), out)?;
        Ok(true)
    }
}

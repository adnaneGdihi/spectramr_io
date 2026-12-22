//! Decided once for every method before it runs: what is refused, and which items have no signal
//! (all-zero data or maps). Such an item ends as `no_signal` with zero outputs.

use super::{Inputs, Record, Stat};
use crate::core::error::{Error, Result};
use crate::solvers::space::{Given, Norm, Op, Space, num, per, status};

/// The items without signal, and their zeroed start and reference.
pub(super) struct Screen<S: Space> {
    /// 1 for an item without signal, and 1 for the others.
    none: S::Scalars,
    keep: S::Scalars,
    pub x_init: Option<S::Vector>,
    pub x_ref: Option<S::Vector>,
}

impl<S: Space> Screen<S> {
    /// Raises when an array holds a NaN or an infinity: the one host read before a solve.
    pub fn new(s: &S, name: &str, i: &Inputs<S>) -> Result<Self> {
        let plane = (i.coils.grid.h, i.coils.grid.w);
        let (peak, other) = (s.scalars(0.0)?, s.scalars(0.0)?);
        let (none, keep) = (s.scalars(0.0)?, s.scalars(0.0)?);
        let check = |what: &str| match s.read(&peak)? {
            Some(v) if v.iter().any(|v| !v.is_finite()) => Err(Error::Value(format!(
                "{name}: {what} holds a NaN or an infinity"
            ))),
            _ => Ok(()),
        };
        let (what, y) = match i.y {
            Given::Kspace(y) => ("kspace", y),
            Given::Adjoint(b) => ("adjoint", b),
        };
        s.measure(Norm::Peak, plane, (0, 0), y, &peak)?;
        check(what)?;
        s.map(Op::IsZero, per(&peak), num(0.0), &none)?;
        for (what, v) in [("x_init", i.x_init), ("x_ref", i.x_ref)] {
            if let Some(v) = v {
                s.measure(Norm::Peak, plane, (0, 0), v, &peak)?;
                check(what)?;
            }
        }
        if let Some(m) = &i.maps {
            s.map_power(&i.coils, m, &peak)?;
            check("maps")?;
            s.map(Op::IsZero, per(&peak), num(0.0), &other)?;
            s.map(Op::Max, per(&none), per(&other), &none)?;
        }
        s.map(Op::IsZero, per(&none), num(0.0), &keep)?;
        // Solved from zero about zero, the record of such an item is that of its zero image.
        let blank = |v: Option<&S::Vector>| {
            v.map(|v| {
                let mut c = s.vector(i.coils.image())?;
                s.copy(v, &mut c)?;
                s.scale(per(&keep), &mut c)?;
                Ok::<_, Error>(c)
            })
            .transpose()
        };
        let (x_init, x_ref) = (blank(i.x_init)?, blank(i.x_ref)?);
        Ok(Screen {
            none,
            keep,
            x_init,
            x_ref,
        })
    }

    /// Gives the items without signal their status and zero outputs, over whatever the method said.
    pub fn close(&self, s: &S, out: &mut [S::Vector], rec: &Record<S>) -> Result<()> {
        let status = rec.at(Stat::Status);
        let mark = s.scalars(0.0)?;
        s.map(Op::Mul, per(&self.none), num(status::NO_SIGNAL), &mark)?;
        s.map(Op::First, per(&mark), per(status), status)?;
        out.iter_mut()
            .try_for_each(|x| s.scale(per(&self.keep), x))
    }
}

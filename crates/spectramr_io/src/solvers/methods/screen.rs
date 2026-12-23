//! Decided once for every method before it runs: what is refused, and which items have no signal
//! (all-zero data or maps). Such an item ends as `no_signal` with zero outputs.

use super::{Inputs, Record, Stat};
use crate::core::error::{Error, Result};
use crate::solvers::check::{self, solver};
use crate::solvers::space::{Given, Norm, Op, Space, Status, num, per};

/// The items without signal, and their zeroed start and reference.
pub(in crate::solvers) struct Screen<S: Space> {
    /// 1 for an item without signal, and 1 for the others.
    none: S::Scalars,
    keep: S::Scalars,
    voxelwise: bool,
    pub x_init: Option<S::Vector>,
    pub x_ref: Option<S::Vector>,
}

impl<S: Space> Screen<S> {
    /// Raises when an array holds a NaN or an infinity and when an item's mask is 0 everywhere,
    /// in the host reads the finite check makes anyway.
    pub fn new(s: &S, name: &str, i: &Inputs<S>) -> Result<Self> {
        let plane = (i.coils.grid.h, i.coils.grid.w);
        // Samples off the grid, and their weights, are planes of one row.
        let off = check::samples(solver(name)?, i.real("trajectory").map(|t| t.1));
        let samples = off.map_or(plane, |m| (1, m));
        let (peak, other) = (s.scalars(0.0)?, s.scalars(0.0)?);
        let (none, keep) = (s.scalars(0.0)?, s.scalars(0.0)?);
        let check = |what: &str| match s.read(&peak)? {
            Some(v) if v.iter().any(|v| !v.is_finite()) => Err(Error::Value(format!(
                "{name}: {what} holds a NaN or an infinity"
            ))),
            v => Ok(v),
        };
        let (what, y, of) = match i.y {
            Given::Kspace(y) => ("kspace", y, samples),
            Given::Adjoint(b) => ("adjoint", b, plane),
        };
        s.measure(Norm::Peak, of, (0, 0), y, &peak)?;
        // An empty mask marks the data's peak with -1, so one read serves both checks.
        s.weight_peak((&i.mask.0, i.mask.1), samples, &other)?;
        s.map(Op::Gate, per(&peak), per(&other), &peak)?;
        // A blank item keeps its gated peak of 0 and ends as `no_signal`.
        if !solver(name)?.blank_items() {
            s.map(Op::IsZero, per(&other), num(0.0), &other)?;
            s.map(Op::Sub, per(&peak), per(&other), &peak)?;
        }
        if let Some(e) = check(what)?.and_then(|v| v.iter().position(|v| *v < 0.0)) {
            return Err(Error::Value(format!(
                "{name}: item {e} has no sample: its mask times any weights is 0 everywhere"
            )));
        }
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
            voxelwise: solver(name)?.voxelwise,
            x_init,
            x_ref,
        })
    }

    /// Gives the items without signal their status and zero outputs, over whatever the method said.
    pub fn close(&self, s: &S, out: &mut [S::Vector], rec: &Record<S>) -> Result<()> {
        let status = rec.at(Stat::Status);
        let mark = s.scalars(0.0)?;
        s.map(
            Op::Mul,
            per(&self.none),
            num(Status::NoSignal.code()),
            &mark,
        )?;
        s.map(Op::First, per(&mark), per(status), status)?;
        // A voxelwise method marks what it cannot determine with NaN, which a product with 0 keeps.
        out.iter_mut().try_for_each(|x| {
            if self.voxelwise {
                s.scale(per(&self.keep), x)
            } else {
                s.blank(&self.keep, x)
            }
        })
    }
}

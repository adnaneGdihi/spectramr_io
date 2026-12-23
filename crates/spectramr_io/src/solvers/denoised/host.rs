//! A stepped solve on the host, which owns its arrays.

use super::{Owned, State};
use crate::core::error::{Error, Result};
use crate::solvers::check::Shape;
use crate::solvers::methods::{Record, STATS};
use crate::solvers::params::Params;
use crate::solvers::run_cpu::{Slices, fits};
use crate::solvers::space::{C32, Given, Space};
use crate::solvers::space_cpu::{CpuSpace, CpuVector, CpuWeights, same, zeros};

pub struct HostSolve {
    state: State<CpuSpace<'static>>,
    s: CpuSpace<'static>,
}

/// `to = from` on the threads of `s`.
fn copy(s: &CpuSpace, from: &[C32], to: &mut [C32]) -> Result<()> {
    same("a copy", to.len(), from.len())?;
    s.each(to, |_, at, c| c.copy_from_slice(&from[at..at + c.len()]))
}

impl HostSolve {
    /// Method `name` up to its first image to denoise; the arrays are copied.
    pub fn start(
        name: &str,
        shape: &Shape,
        p: &Params,
        a: &Slices,
        threads: usize,
    ) -> Result<Self> {
        fits(name, shape, a)?;
        let items = shape.coils.grid.items;
        let s = CpuSpace::new(items, threads);
        let own = |v: &[C32]| {
            let mut to = zeros(v.len());
            copy(&s, v, &mut to).map(|()| CpuVector::Own(to))
        };
        let call = Owned {
            y: match a.y {
                Given::Kspace(v) => Given::Kspace(own(v)?),
                Given::Adjoint(v) => Given::Adjoint(own(v)?),
            },
            maps: a.maps.map(own).transpose()?,
            mask: (CpuWeights::Own(a.mask.to_vec()), shape.mask),
            x_init: a.x_init.map(own).transpose()?,
        };
        let rec = (STATS.iter())
            .map(|_| s.scalars(0.0))
            .collect::<Result<_>>()?;
        Ok(HostSolve {
            state: State::start(&s, name, shape, p, call, Record(rec))?,
            s,
        })
    }

    /// [`HostSolve::point`] into `out`.
    pub fn point_into(&mut self, out: &mut [C32]) -> Result<()> {
        copy(&self.s, self.state.point().get(), out)
    }

    /// The image to denoise.
    pub fn point(&mut self) -> &[C32] {
        self.state.point().get()
    }

    pub fn running(&self) -> bool {
        self.state.running()
    }

    /// The `(STATS, items)` record.
    pub fn record(&self) -> Vec<f64> {
        self.state.rec.0.iter().flat_map(|v| v.get()).collect()
    }

    /// Goes on with `denoised` in place of the point.
    pub fn step(&mut self, denoised: &[C32]) -> Result<bool> {
        let v = self.state.point().get_mut()?;
        if v.len() != denoised.len() {
            return Err(Error::Value(format!(
                "the denoised image holds {} elements, the point {}",
                denoised.len(),
                v.len()
            )));
        }
        copy(&self.s, denoised, v)?;
        self.state.step(&self.s)
    }

    /// [`HostSolve::finish`] into `out`.
    pub fn finish_into(&mut self, out: &mut [C32]) -> Result<()> {
        let x = self.finish()?;
        copy(&self.s, &x, out)
    }

    /// The iterate; the record is complete after it.
    pub fn finish(&mut self) -> Result<Vec<C32>> {
        let mut out = CpuVector::Own(zeros(self.state.point().get().len()));
        self.state.finish(&self.s, &mut out)?;
        let CpuVector::Own(v) = out else {
            unreachable!("made here")
        };
        Ok(v)
    }
}

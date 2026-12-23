//! A stepped solve on the host, which owns its arrays.

use super::{Owned, State};
use crate::core::error::{Error, Result};
use crate::solvers::check::Shape;
use crate::solvers::methods::{Record, STATS};
use crate::solvers::params::Params;
use crate::solvers::run_cpu::{Slices, fits};
use crate::solvers::space::{C32, Space};
use crate::solvers::space_cpu::{CpuSpace, CpuVector, CpuWeights};

pub struct HostSolve {
    state: State<CpuSpace<'static>>,
    items: usize,
    threads: usize,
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
        let own = |v: &[C32]| CpuVector::Own(v.to_vec());
        let call = Owned {
            y: a.y.map(own),
            maps: a.maps.map(own),
            mask: (CpuWeights::Own(a.mask.to_vec()), shape.mask),
            x_init: a.x_init.map(own),
        };
        let rec = (STATS.iter())
            .map(|_| s.scalars(0.0))
            .collect::<Result<_>>()?;
        Ok(HostSolve {
            state: State::start(&s, name, shape, p, call, Record(rec))?,
            items,
            threads,
        })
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
        v.copy_from_slice(denoised);
        self.state.step(&CpuSpace::new(self.items, self.threads))
    }

    /// The iterate; the record is complete after it.
    pub fn finish(&mut self) -> Result<Vec<C32>> {
        let s = CpuSpace::new(self.items, self.threads);
        let n = self.state.point().get().len();
        let mut out = CpuVector::Own(vec![C32::default(); n]);
        self.state.finish(&s, &mut out)?;
        Ok(out.get().to_vec())
    }
}

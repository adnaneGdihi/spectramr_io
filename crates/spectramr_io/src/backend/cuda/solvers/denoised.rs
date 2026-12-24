//! A stepped solve on device tensors (`solvers/denoised`): every call goes on over the workspace the
//! first one measured. The caller keeps the tensors and the workspace alive and in place.

use super::{CudaSpace, DevScalars, DevVector, DevWeights, Need, Tensors};
use crate::core::error::{Error, Result};
use crate::solvers::check::Shape;
use crate::solvers::denoised::{Owned, State};
use crate::solvers::methods::{Record, STATS};
use crate::solvers::params::Params;
use crate::solvers::space::Given;

fn begin(
    s: &CudaSpace,
    name: &str,
    shape: &Shape,
    p: &Params,
    t: &Tensors,
) -> Result<State<CudaSpace>> {
    let (c, items) = (shape.coils, shape.coils.grid.items);
    let image = |ptr| DevVector::at(ptr, items * c.image());
    let mask = shape.mask.items * shape.mask.frames * c.grid.plane();
    let call = Owned {
        y: match t.y {
            Given::Kspace(p) => Given::Kspace(DevVector::at(p, items * c.data())),
            Given::Adjoint(p) => Given::Adjoint(image(p)),
        },
        maps: t.maps.map(|m| DevVector::at(m, c.maps_len())),
        mask: (DevWeights::at(t.mask, mask), shape.mask),
        x_init: t.x_init.map(image),
    };
    let stat = |k| DevScalars::at(t.stats + (8 * k * items) as u64);
    let rec = Record((0..STATS.len()).map(stat).collect());
    State::start(s, name, shape, p, call, rec)
}

/// What a whole solve takes: its setup, one step and its report.
fn measure(ordinal: i32, name: &str, shape: &Shape, p: &Params, t: &Tensors) -> Result<Need> {
    let (items, n) = (shape.coils.grid.items, shape.coils.image());
    let s = CudaSpace::measuring(ordinal, items);
    let mut state = begin(&s, name, shape, p, t)?;
    state.step(&s)?;
    state.finish(&s, &mut DevVector::at(0, items * n))?;
    Ok(s.need())
}

/// Bytes of the 256-aligned workspace [`DeviceSolve::start`] needs; no address is read.
pub fn denoised_bytes(
    ordinal: i32,
    name: &str,
    shape: &Shape,
    p: &Params,
    given: &Tensors,
) -> Result<usize> {
    measure(ordinal, name, shape, p, given).map(|n| n.bytes())
}

pub struct DeviceSolve {
    state: State<CudaSpace>,
    at: (i32, u64),
    items: usize,
    need: Need,
    /// The need of the setup, whose buffers the state holds.
    used: Need,
    work: (u64, usize),
}

impl DeviceSolve {
    /// Method `name` up to its first image to denoise, enqueued on `at`'s stream.
    pub fn start(
        at: (i32, u64),
        name: &str,
        shape: &Shape,
        p: &Params,
        t: &Tensors,
        work: (u64, usize),
    ) -> Result<Self> {
        if t.y.any() == 0 || t.mask == 0 || t.stats == 0 {
            return Err(Error::Value(format!("{name}: a tensor has no address")));
        }
        let items = shape.coils.grid.items;
        let need = measure(at.0, name, shape, p, t)?;
        let s = CudaSpace::running(at, items, need, work)?;
        let state = begin(&s, name, shape, p, t)?;
        Ok(DeviceSolve {
            state,
            at,
            items,
            need,
            used: s.need(),
            work,
        })
    }

    /// The same workspace again. The work must stay in the order of one stream.
    fn space(&self, at: (i32, u64)) -> Result<CudaSpace> {
        if at != self.at {
            return Err(Error::Value(format!(
                "a stepped solve goes on on the device and stream it began on, {:?}, not {at:?}",
                self.at
            )));
        }
        CudaSpace::resuming(at, self.items, (self.need, self.used), self.work)
    }

    /// The address of the image to denoise, in the workspace. It moves from step to step.
    pub fn point(&mut self) -> u64 {
        self.state.point().ptr
    }

    pub fn running(&self) -> bool {
        self.state.running()
    }

    /// Goes on with what the caller left in the point.
    pub fn step(&mut self, at: (i32, u64)) -> Result<bool> {
        let s = self.space(at)?;
        self.state.step(&s)
    }

    /// The iterate into the tensor at `out`; the record is complete after it.
    pub fn finish(&mut self, at: (i32, u64), out: u64) -> Result<()> {
        if out == 0 {
            return Err(Error::Value("the output has no address".into()));
        }
        let s = self.space(at)?;
        let n = self.state.point().len;
        self.state.finish(&s, &mut DevVector::at(out, n))
    }
}

/// How close each method of the lane is to the host, with the test that holds it there.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = {
    use crate::backend::cuda::precision_tests::Class::RelPeak;
    const T: &str = "test_solvers_denoised_cuda.py";
    &[
        ("solver:pnp_admm", RelPeak(1e-4), T),
        ("solver:pnp_fista", RelPeak(1e-4), T),
        ("solver:red", RelPeak(1e-4), T),
    ]
};

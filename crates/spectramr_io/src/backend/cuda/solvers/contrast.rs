//! The device half of `solvers/contrast`: `ct_formula` of `contrast.cu`.

use super::fit::DevTable;
use super::{Arg, CudaSpace, DevVector, DevWeights, Module, u};
use crate::core::error::Result;
use crate::solvers::contrast::{Formula, Ops};

static MODULE: Module = Module {
    name: "solvers_contrast.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("contrast.cu")
    ),
    kernels: &["ct_formula"],
};

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&super::Module] = &[&MODULE];

/// How close each method of the lane is to the host, with the test that holds it there. The fitted
/// rows run the engine of `solvers/fit`.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = {
    use crate::backend::cuda::precision_tests::Class::RelPeak;
    const T: &str = "test_solvers_contrast.py";
    &[
        ("solver:asl_cbf", RelPeak(1e-5), T),
        ("solver:asl_buxton", RelPeak(1e-4), T),
        ("solver:mtr", RelPeak(1e-5), T),
        ("solver:mtsat", RelPeak(1e-5), T),
        // A difference of two values near each other.
        ("solver:cest_asym", RelPeak(5e-5), T),
        ("solver:wassr", RelPeak(1e-4), T),
        ("solver:cest_lorentzian", RelPeak(1e-4), T),
        ("solver:prf_temperature", RelPeak(1e-5), T),
    ]
};

impl Ops for CudaSpace {
    fn formula(
        &self,
        job: &Formula,
        table: &DevTable,
        aux: Option<&DevWeights>,
        y: &DevVector,
        planes: &mut DevVector,
    ) -> Result<()> {
        super::same("series", y.len, self.items * job.e * job.coils * job.h_w)?;
        super::same("table", table.len, job.len)?;
        super::same("planes", planes.len, self.items * job.planes() * job.h_w)?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(table.ptr),
            Arg::P(aux.map_or(0, |w| w.ptr)),
            Arg::L(aux.map_or(1, |w| w.len) as u64),
            Arg::P(planes.ptr),
            u(job.e),
            u(job.coils),
            Arg::L(job.h_w as u64),
            Arg::U(job.rule as u32),
            Arg::D(job.scale),
            Arg::U(job.per_voxel.into()),
            Arg::U(job.magnitude.into()),
            u(job.planes()),
            u(self.items),
        ];
        self.run_in(&MODULE, "ct_formula", (job.h_w, self.items), &mut a)
    }
}

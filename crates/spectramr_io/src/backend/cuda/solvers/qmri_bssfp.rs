//! The device half of `solvers/qmri/bssfp.rs`.

use super::fit::DevTable;
use super::{Arg, CudaSpace, DevVector, DevWeights, Module, u};
use crate::core::error::Result;
use crate::solvers::qmri::{Bssfp, Cycles};

static MODULE: Module = Module {
    name: "solvers_bssfp.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("bssfp.cu")
    ),
    kernels: &["bf_fit"],
};

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&super::Module] = &[&MODULE];

/// How close each method of the file is to the host, with the test that holds it there.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = {
    use crate::backend::cuda::precision_tests::Class::RelPeak;
    &[
        (
            "solver:bssfp_planet",
            RelPeak(1e-6),
            "test_solvers_bssfp.py",
        ),
        (
            "solver:bssfp_oracle",
            RelPeak(1e-6),
            "test_solvers_bssfp.py",
        ),
    ]
};

impl Bssfp for CudaSpace {
    fn bssfp(
        &self,
        job: &Cycles,
        table: &DevTable,
        b1: Option<&DevWeights>,
        y: &DevVector,
        planes: &mut DevVector,
    ) -> Result<()> {
        let hw = job.h_w;
        super::same("series", y.len, self.items * job.n * hw)?;
        super::same("table", table.len, Cycles::table(job.n))?;
        super::same("planes", planes.len, self.items * Cycles::PLANES * hw)?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(table.ptr),
            Arg::P(b1.map_or(0, |b| b.ptr)),
            Arg::L(b1.map_or(1, |b| b.len) as u64),
            Arg::P(planes.ptr),
            Arg::U(job.solver as u32),
            Arg::L(hw as u64),
            u(job.n),
            Arg::D(job.tr),
            Arg::D(job.te),
            Arg::D(job.angle),
            Arg::D(job.t1[0]),
            Arg::D(job.t1[1]),
            Arg::D(job.t2[0]),
            Arg::D(job.t2[1]),
            Arg::D(job.limit),
            Arg::D(job.spread),
            Arg::D(job.variance),
            Arg::D(job.power_min),
            Arg::D(job.change_min),
            u(self.items),
        ];
        self.run_in(&MODULE, "bf_fit", (hw, self.items), &mut a)
    }
}

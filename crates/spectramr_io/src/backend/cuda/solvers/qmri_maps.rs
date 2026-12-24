//! The device half of `solvers/qmri/maps.rs`.

use super::fit::DevTable;
use super::{Arg, CudaSpace, DevVector, Module, u};
use crate::core::error::Result;
use crate::solvers::qmri::{Dixon, Maps, Siegert};

static MODULE: Module = Module {
    name: "solvers_dixon.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("complex.cuh"),
        include_str!("dixon.cu")
    ),
    kernels: &["dx_phasors", "dx_row_sums", "dx_choose", "dx_separate"],
};

static SIEGERT: Module = Module {
    name: "solvers_siegert.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("siegert.cu")
    ),
    kernels: &["bs_field"],
};

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&super::Module] = &[&MODULE, &SIEGERT];

/// How close each method of the file is to the host, with the test that holds it there.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = {
    use crate::backend::cuda::precision_tests::Class::RelPeak;
    // The candidates are the same bits, so both take the same one.
    &[
        (
            "solver:dixon_two_point",
            RelPeak(2e-7),
            "test_solvers_dixon.py",
        ),
        (
            "solver:b1_bloch_siegert",
            RelPeak(2e-7),
            "test_solvers_b1_siegert.py",
        ),
    ]
};

impl Maps for CudaSpace {
    fn dixon_phasors(
        &self,
        job: &Dixon,
        table: &DevTable,
        y: &DevVector,
        both: &mut DevVector,
        chosen: &mut DevVector,
    ) -> Result<()> {
        let hw = job.h * job.w;
        super::same("series", y.len, self.items * 2 * hw)?;
        super::same("phasors", both.len, self.items * 2 * hw)?;
        super::same("chosen", chosen.len, self.items * hw)?;
        super::same("table", table.len, Dixon::TABLE)?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(table.ptr),
            Arg::P(both.ptr),
            Arg::P(chosen.ptr),
            Arg::L(hw as u64),
            Arg::D(1.0 / job.power_min),
            u(self.items),
        ];
        self.run_in(&MODULE, "dx_phasors", (hw, self.items), &mut a)
    }

    fn row_sums(
        &self,
        (h, w): (usize, usize),
        r: usize,
        x: &DevVector,
        out: &mut DevVector,
    ) -> Result<()> {
        super::same("window rows", x.len, self.items * h * w)?;
        super::same("row sums", out.len, x.len)?;
        let mut a = [
            Arg::P(x.ptr),
            Arg::P(out.ptr),
            u(h),
            u(w),
            u(r),
            u(self.items),
        ];
        self.run_in(&MODULE, "dx_row_sums", (h * w, self.items), &mut a)
    }

    fn dixon_choose(
        &self,
        (h, w): (usize, usize),
        r: usize,
        both: &DevVector,
        rows: &DevVector,
        chosen: &mut DevVector,
    ) -> Result<()> {
        super::same("chosen", chosen.len, self.items * h * w)?;
        super::same("row sums", rows.len, chosen.len)?;
        super::same("phasors", both.len, 2 * chosen.len)?;
        let mut a = [
            Arg::P(both.ptr),
            Arg::P(rows.ptr),
            Arg::P(chosen.ptr),
            u(h),
            u(w),
            u(r),
            u(self.items),
        ];
        self.run_in(&MODULE, "dx_choose", (h * w, self.items), &mut a)
    }

    fn dixon_separate(
        &self,
        job: &Dixon,
        table: &DevTable,
        r: usize,
        (y, chosen, rows): (&DevVector, &DevVector, &DevVector),
        planes: &mut DevVector,
    ) -> Result<()> {
        let hw = job.h * job.w;
        super::same("series", y.len, self.items * 2 * hw)?;
        super::same("row sums", rows.len, self.items * hw)?;
        super::same("chosen", chosen.len, rows.len)?;
        super::same("planes", planes.len, self.items * Dixon::PLANES * hw)?;
        super::same("table", table.len, Dixon::TABLE)?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(chosen.ptr),
            Arg::P(rows.ptr),
            Arg::P(table.ptr),
            Arg::P(planes.ptr),
            u(job.h),
            u(job.w),
            u(r),
            Arg::D(job.power_min),
            Arg::D(job.limit),
            u(self.items),
        ];
        self.run_in(&MODULE, "dx_separate", (hw, self.items), &mut a)
    }

    fn bloch_siegert(&self, job: &Siegert, y: &DevVector, planes: &mut DevVector) -> Result<()> {
        let hw = job.h_w;
        super::same("images", y.len, self.items * 2 * job.coils * hw)?;
        super::same("planes", planes.len, self.items * 4 * hw)?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(planes.ptr),
            Arg::L(hw as u64),
            u(job.coils),
            Arg::D(job.k_bs),
            Arg::D(job.nominal),
            Arg::D(job.phase_max),
            Arg::D(job.power_min),
            Arg::D(job.spread),
            u(self.items),
        ];
        self.run_in(&SIEGERT, "bs_field", (hw, self.items), &mut a)
    }
}

//! The device half of `solvers/fit/spectral.rs`.

use super::fit::DevTable;
use super::{Arg, CudaSpace, DevVector, Module, u};
use crate::core::error::Result;
use crate::solvers::fit::{Search, Spectral};

pub(super) static MODULE: Module = Module {
    name: "solvers_fit_spectral.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("fit_spectral.cu"),
        include_str!("fit_separate.cu")
    ),
    kernels: &["sp_search", "sp_pick", "sp_smooth", "sp_separate"],
};

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&super::Module] = &[&MODULE];

/// The nine `SpShape` arguments of the kernels.
fn shape(job: &Spectral) -> [Arg; 9] {
    [
        u(job.e),
        u(job.coils),
        u(job.grid),
        u(job.k),
        u(job.rates),
        u(job.keep),
        Arg::U(job.refine),
        Arg::U(job.newton),
        Arg::U(job.fit_rate.into()),
    ]
}

impl Search for CudaSpace {
    fn search(
        &self,
        job: &Spectral,
        table: &DevTable,
        y: &DevVector,
        planes: &mut DevVector,
    ) -> Result<()> {
        let hw = job.h_w();
        super::same("series", y.len, self.items * job.e * job.coils * hw)?;
        super::same("table", table.len, job.table_len())?;
        super::same("planes", planes.len, self.items * job.planes() * hw)?;
        let mut a = vec![Arg::P(y.ptr), Arg::P(table.ptr), Arg::P(planes.ptr)];
        a.extend(shape(job));
        a.extend([Arg::L(hw as u64), u(self.items)]);
        self.run_in(&MODULE, "sp_search", (hw, self.items), &mut a)
    }

    fn pick(&self, job: &Spectral, candidates: &DevVector, out: &mut DevVector) -> Result<()> {
        let hw = job.h_w();
        super::same("candidates", candidates.len, self.items * job.planes() * hw)?;
        super::same("planes", out.len, self.items * 2 * hw)?;
        let mut a = [
            Arg::P(candidates.ptr),
            Arg::P(out.ptr),
            u(job.keep),
            Arg::L(hw as u64),
            u(self.items),
        ];
        self.run_in(&MODULE, "sp_pick", (hw, self.items), &mut a)
    }

    fn smooth(
        &self,
        job: &Spectral,
        table: &DevTable,
        candidates: &DevVector,
        cur: &DevVector,
        next: &mut DevVector,
    ) -> Result<()> {
        let hw = job.h_w();
        super::same("candidates", candidates.len, self.items * job.planes() * hw)?;
        super::same("current", cur.len, self.items * 2 * hw)?;
        super::same("next", next.len, self.items * 2 * hw)?;
        let mut a = [
            Arg::P(candidates.ptr),
            Arg::P(cur.ptr),
            Arg::P(table.ptr),
            Arg::P(next.ptr),
            u(job.e),
            u(job.keep),
            u(job.h),
            u(job.w),
            u(self.items),
        ];
        self.run_in(&MODULE, "sp_smooth", (hw, self.items), &mut a)
    }

    fn separate(
        &self,
        job: &Spectral,
        table: &DevTable,
        start: &DevVector,
        y: &DevVector,
        planes: &mut DevVector,
    ) -> Result<()> {
        let hw = job.h_w();
        super::same("series", y.len, self.items * job.e * hw)?;
        super::same("start", start.len, self.items * 2 * hw)?;
        super::same("planes", planes.len, self.items * 6 * hw)?;
        let mut a = vec![
            Arg::P(start.ptr),
            Arg::P(y.ptr),
            Arg::P(table.ptr),
            Arg::P(planes.ptr),
        ];
        a.extend(shape(job));
        a.extend([Arg::L(hw as u64), u(self.items)]);
        self.run_in(&MODULE, "sp_separate", (hw, self.items), &mut a)
    }
}

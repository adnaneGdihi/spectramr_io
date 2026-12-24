//! The device half of `solvers/qmri/smooth.rs`.

use super::fit::DevTable;
use super::{Arg, CudaSpace, DevScalars, DevVector, Module, same, u};
use crate::core::error::Result;
use crate::solvers::qmri::{Echoes, Part, Smooth};
use crate::solvers::space::Space;

static MODULE: Module = Module {
    name: "solvers_qmri_smooth.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("qmri_smooth.cu")
    ),
    kernels: &[
        "is_lags",
        "is_votes",
        "is_keep",
        "is_spread",
        "is_surrogate",
        "is_curvature",
        "is_advance",
        "is_guess",
        "is_settle",
    ],
};

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&super::Module] = &[&MODULE];

/// How close each method of the file is to the host, with the test that holds it there.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = {
    use crate::backend::cuda::precision_tests::Class::RelPeak;
    &[(
        "solver:ideal_smooth",
        RelPeak(1e-5),
        "test_solvers_ideal_smooth.py",
    )]
};

impl CudaSpace {
    /// The planes of `job`: the lags and one of each of `one`, per item.
    fn smooth_shapes(&self, job: &Echoes, g: &DevVector, one: &[&DevVector]) -> Result<()> {
        same("lags", g.len, self.items * job.pairs() * job.h_w())?;
        (one.iter()).try_for_each(|x| same("planes", x.len, self.items * job.h_w()))
    }
}

impl Smooth for CudaSpace {
    fn lag_sums(
        &self,
        job: &Echoes,
        table: &DevTable,
        (y, unit): (&DevVector, &DevScalars),
        g: &mut DevVector,
        (field, trust): (&mut DevVector, &mut DevVector),
    ) -> Result<()> {
        let hw = job.h_w();
        same("series", y.len, self.items * job.e * hw)?;
        same("table", table.len, job.table_len())?;
        self.smooth_shapes(job, g, &[field, trust])?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(table.ptr),
            Arg::P(unit.ptr),
            Arg::P(g.ptr),
            Arg::P(field.ptr),
            Arg::P(trust.ptr),
            u(job.e),
            u(job.pairs()),
            Arg::L(hw as u64),
            Arg::D(job.power_min),
            u(self.items),
        ];
        self.run_in(&MODULE, "is_lags", (hw, self.items), &mut a)
    }

    fn start(
        &self,
        job: &Echoes,
        table: &DevTable,
        grid: &[f64],
        (g, forest): (&DevVector, &DevVector),
        [votes, best]: &mut [DevVector; 2],
        field: &mut DevVector,
    ) -> Result<()> {
        let hw = job.h_w();
        same("table", table.len, job.table_len())?;
        self.smooth_shapes(job, g, &[forest, votes, best, field])?;
        let (len, items, shape) = (Arg::L(hw as u64), u(self.items), (hw, self.items));
        let [v, b, o, t] = [votes.ptr, best.ptr, field.ptr, forest.ptr].map(Arg::P);
        let top = grid.iter().fold(0.0, |m: f64, f| m.max(f.abs()));
        self.zero(votes)?;
        for (n, &f) in grid.iter().enumerate() {
            let pay = if top > 0.0 {
                Echoes::TOWARD_ZERO * f.abs() / top
            } else {
                0.0
            };
            let (from, pairs) = ([Arg::P(g.ptr), Arg::P(table.ptr)], u(job.pairs()));
            let at = [Arg::D(f), Arg::D(pay)];
            let mut a = [from[0], from[1], t, o, v, pairs, len, at[0], at[1], items];
            self.run_in(&MODULE, "is_votes", shape, &mut a)?;
            let mut a = [v, b, o, at[0], Arg::U((n == 0).into()), len, items];
            self.run_in(&MODULE, "is_keep", shape, &mut a)?;
        }
        // Voxels read their root's frequency from a copy.
        self.copy(field, best)?;
        let mut a = [t, b, o, len, items];
        self.run_in(&MODULE, "is_spread", shape, &mut a)
    }

    fn surrogate(
        &self,
        part: Part,
        job: &Echoes,
        table: &DevTable,
        lam: f64,
        (g, field): (&DevVector, &DevVector),
        (curve, rhs): (&mut DevVector, &mut DevVector),
    ) -> Result<()> {
        same("table", table.len, job.table_len())?;
        self.smooth_shapes(job, g, &[field, curve, rhs])?;
        let mut a = [
            Arg::U(part as u32),
            Arg::P(g.ptr),
            Arg::P(table.ptr),
            Arg::P(field.ptr),
            Arg::P(curve.ptr),
            Arg::P(rhs.ptr),
            Arg::D(lam),
            u(job.pairs()),
            u(job.h),
            u(job.w),
            u(self.items),
        ];
        self.run_in(&MODULE, "is_surrogate", (job.h_w(), self.items), &mut a)
    }

    fn curvature(
        &self,
        job: &Echoes,
        lam: f64,
        curve: &DevVector,
        x: &DevVector,
        out: &mut DevVector,
    ) -> Result<()> {
        for v in [curve, x, &*out] {
            same("planes", v.len, self.items * job.h_w())?;
        }
        let mut a = [
            Arg::P(curve.ptr),
            Arg::P(x.ptr),
            Arg::P(out.ptr),
            Arg::F(lam as f32),
            u(job.h),
            u(job.w),
            u(self.items),
        ];
        self.run_in(&MODULE, "is_curvature", (job.h_w(), self.items), &mut a)
    }

    fn advance(&self, curve: &DevVector, x: &DevVector, field: &mut DevVector) -> Result<()> {
        same("steps", x.len, curve.len)?;
        same("fields", field.len, curve.len)?;
        let n = self.per_item(field.len)?;
        let [c, x, f] = [curve.ptr, x.ptr, field.ptr].map(Arg::P);
        let mut a = [c, x, f, Arg::L(n as u64), u(self.items)];
        self.run_in(&MODULE, "is_advance", (n, self.items), &mut a)
    }

    fn guess(&self, h_w: usize, field: &DevVector, start: &mut DevVector) -> Result<()> {
        same("fields", field.len, self.items * h_w)?;
        same("start", start.len, 2 * field.len)?;
        let (f, s) = (Arg::P(field.ptr), Arg::P(start.ptr));
        let mut a = [f, s, Arg::L(h_w as u64), u(self.items)];
        self.run_in(&MODULE, "is_guess", (h_w, self.items), &mut a)
    }

    fn settle(
        &self,
        job: &Echoes,
        model: &DevTable,
        limits: [f64; 2],
        (y, start): (&DevVector, &DevVector),
        (maps, out): (&mut DevVector, &mut DevVector),
    ) -> Result<()> {
        let hw = job.h_w();
        same("series", y.len, self.items * job.e * hw)?;
        same("start", start.len, self.items * 2 * hw)?;
        same("maps", maps.len, self.items * 6 * hw)?;
        same("planes", out.len, self.items * hw)?;
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(start.ptr),
            Arg::P(maps.ptr),
            Arg::P(model.ptr),
            Arg::P(model.ptr + 8 * (model.len - 2 * job.e) as u64),
            Arg::P(out.ptr),
            Arg::D(limits[0]),
            Arg::D(limits[1]),
            u(job.e),
            Arg::L(hw as u64),
            u(self.items),
        ];
        self.run_in(&MODULE, "is_settle", (hw, self.items), &mut a)
    }
}

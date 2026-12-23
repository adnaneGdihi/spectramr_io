//! The device half of `solvers/kspace/grog` over `grog.cu`. The operators and the cell lists are
//! fitted on the host from one download of the calibration and trajectory.

use super::{Arg, CudaSpace, DevVector, DevWeights, Module};
use crate::core::error::Result;
use crate::solvers::kspace::grog::{Ops, Plan, Sizes};
use crate::solvers::space::C32;

pub(crate) static MODULE: Module = Module {
    name: "solvers_grog.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("common.cuh"),
        "#define GG_MAXC 32\n",
        include_str!("grog.cu")
    ),
    kernels: &["gg_move", "gg_bin"],
};

impl Ops for CudaSpace {
    fn grog_host(
        &self,
        calibration: &DevVector,
        trajectory: &DevWeights,
    ) -> Result<Option<(Vec<C32>, Vec<f32>)>> {
        let Some(l) = &self.l else {
            return Ok(None);
        };
        let cal: Vec<f32> = l.read(calibration.ptr, 2 * calibration.len)?;
        let cal = cal
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| C32::new(v[0], v[1]))
            .collect();
        Ok(Some((cal, l.read(trajectory.ptr, trajectory.len)?)))
    }

    fn grog(
        &self,
        sizes: &Sizes,
        plan: Option<&Plan>,
        y: &DevVector,
        out: &mut DevVector,
        counts: &mut DevVector,
    ) -> Result<()> {
        let (c, m, hw) = (sizes.coils, sizes.m, sizes.plane.0 * sizes.plane.1);
        let items = self.items;
        super::same("samples", y.len, items * c * m)?;
        super::same("kspace", out.len, items * c * hw)?;
        super::same("counts", counts.len, items * hw)?;
        let offsets = self.take(4 * sizes.patterns * (hw + 1))?;
        let order = self.take(4 * sizes.patterns * m)?;
        let shifts = self.take(8 * sizes.patterns * m)?;
        let operators = self.take(8 * items * sizes.operators())?;
        let moved = self.take(8 * items * m * c)?;
        if let (Some(l), Some(p)) = (&self.l, plan) {
            super::same("offsets", p.offsets.len(), sizes.patterns * (hw + 1))?;
            super::same("order", p.order.len(), sizes.patterns * m)?;
            super::same("operators", p.operators.len(), items * sizes.operators())?;
            l.upload(offsets, &p.offsets)?;
            l.upload(order, &p.order)?;
            l.upload(shifts, &p.shifts)?;
            l.upload(operators, &p.operators)?;
        }
        let int = |v: usize| Arg::U(v as u32);
        let long = |v: usize| Arg::L(v as u64);
        let mut a = [
            Arg::P(y.ptr),
            Arg::P(shifts),
            Arg::P(operators),
            Arg::P(moved),
            int(c),
            long(m),
            int(sizes.patterns),
            long(items * m),
        ];
        self.run_in(&MODULE, "gg_move", (items * m, 1), &mut a)?;
        let mut a = [
            Arg::P(moved),
            Arg::P(offsets),
            Arg::P(order),
            Arg::P(out.ptr),
            Arg::P(counts.ptr),
            int(c),
            long(m),
            long(hw),
            int(sizes.patterns),
            long(items * hw),
        ];
        self.run_in(&MODULE, "gg_bin", (items * hw, 1), &mut a)
    }
}

//! The device half of `solvers/kspace/sms` over `sms.cu`.

use super::kspace::{DevIndices, DevWide};
use super::{Arg, CudaSpace, DevVector, DevWeights, Module, u};
use crate::core::error::Result;
use crate::solvers::kspace::sms::{Ops, Sms, Turned, turns};
use crate::solvers::space::{Lead, Space};
use std::ops::Range;

pub(crate) static MODULE: Module = Module {
    name: "solvers_sms.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("../runtime/cplx.cuh"),
        include_str!("common.cuh"),
        include_str!("sms.cu")
    ),
    kernels: &[
        "sm_channels",
        "sm_unshift",
        "sm_assemble",
        "sm_share",
        "sm_pad",
        "sm_roll",
    ],
};

/// Copies the `n` complex64 of item 0 at `x` to every item.
pub(super) fn share(s: &CudaSpace, x: u64, n: usize) -> Result<()> {
    let mut a = [Arg::P(x), Arg::L(n as u64), u(s.items())];
    s.run_in(&MODULE, "sm_share", (n, s.items()), &mut a)
}

impl Ops for CudaSpace {
    fn slice_channels(
        &self,
        shifts: &DevWeights,
        m: Sms,
        (h, w): (usize, usize),
        lead: usize,
        x: &DevVector,
        out: &mut DevVector,
    ) -> Result<()> {
        let slice = m.coils * h * w;
        super::same("shifts", shifts.len, m.slices)?;
        super::same("calibration", x.len, lead * m.slices * slice)?;
        super::same("channels", out.len, self.items() * (m.slices + 1) * slice)?;
        let mut a = [
            Arg::P(x.ptr),
            Arg::P(shifts.ptr),
            Arg::P(out.ptr),
            u(m.slices),
            u(m.coils),
            u(h),
            u(w),
            u(usize::from(m.along_w)),
            u(lead),
            u(self.items()),
        ];
        let n = (m.slices + 1) * slice;
        self.run_in(&MODULE, "sm_channels", (n, self.items()), &mut a)
    }

    fn unshift(
        &self,
        shifts: &DevWeights,
        m: Sms,
        (h, w): (usize, usize),
        x: &mut DevVector,
    ) -> Result<()> {
        let n = m.slices * m.coils * h * w;
        super::same("shifts", shifts.len, m.slices)?;
        super::same("slices", x.len, self.items() * n)?;
        let mut a = [
            Arg::P(x.ptr),
            Arg::P(shifts.ptr),
            u(m.slices),
            u(m.coils),
            u(h),
            u(w),
            u(usize::from(m.along_w)),
            u(self.items()),
        ];
        self.run_in(&MODULE, "sm_unshift", (n, self.items()), &mut a)
    }

    fn turned(
        &self,
        shifts: &[f32],
        m: Sms,
        plane: (usize, usize),
        mask: (&DevWeights, Lead),
    ) -> Result<Turned<DevWeights>> {
        let mut w = self.dft_order(mask, plane, true)?;
        let done = self.turn(&mut w, &turns(shifts, m, plane), m.along_w)?;
        Ok(Turned::of(w, done.unwrap_or(0), mask.1))
    }

    fn like(&self, x: &DevVector) -> Result<DevVector> {
        Ok(DevVector::at(self.take(8 * x.len)?, x.len))
    }

    fn roll_slices(
        &self,
        by: &DevIndices,
        m: Sms,
        (h, w): (usize, usize),
        x: &DevVector,
        out: &mut DevVector,
    ) -> Result<()> {
        let n = m.slices * m.coils * h * w;
        super::same("shifts", by.len, m.slices)?;
        super::same("moved slices", out.len, x.len)?;
        super::same("slices", x.len % n, 0)?;
        let items = x.len / n;
        let mut a = [
            Arg::P(x.ptr),
            Arg::P(out.ptr),
            Arg::P(by.ptr),
            u(m.slices),
            u(m.coils),
            u(h),
            u(w),
            u(usize::from(m.along_w)),
            u(items),
        ];
        self.run_in(&MODULE, "sm_roll", (n, items), &mut a)
    }

    fn assemble(
        &self,
        map: &DevIndices,
        (parts, n, from): (usize, usize, usize),
        items: Range<usize>,
        gram: &DevWide,
        out: &mut DevWide,
    ) -> Result<()> {
        super::same("assembly table", map.len, parts * n)?;
        super::same("gram", gram.len, self.items() * from * from)?;
        super::same("normal equations", out.len, self.items() * n * n)?;
        let mut a = [
            Arg::P(map.ptr),
            Arg::P(gram.ptr),
            Arg::P(out.ptr),
            u(parts),
            u(n),
            u(from),
            u(items.start),
            u(items.len()),
        ];
        self.run_in(&MODULE, "sm_assemble", (n * n, items.len()), &mut a)
    }

    fn share(&self, x: &mut DevVector) -> Result<()> {
        share(self, x.ptr, self.per_item(x.len)?)
    }

    fn pad(
        &self,
        planes: usize,
        (h, w): (usize, usize),
        (ph, pw): (usize, usize),
        (top, left): (usize, usize),
        x: &DevVector,
        out: &mut DevVector,
    ) -> Result<()> {
        let count = self.items() * planes;
        let (small, large) = (h * w, ph * pw);
        super::same("planes", x.len, count * small)?;
        super::same("padded planes", out.len, count * large)?;
        let mut a = [
            Arg::P(x.ptr),
            Arg::P(out.ptr),
            u(h),
            u(w),
            u(ph),
            u(pw),
            u(top),
            u(left),
            u(count),
        ];
        self.run_in(&MODULE, "sm_pad", (large, count), &mut a)
    }
}

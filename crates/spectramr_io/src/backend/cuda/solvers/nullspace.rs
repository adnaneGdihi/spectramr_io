//! The device half of `solvers/kspace/nullspace` over `nullspace.cu` and the CUDA eigh.

use super::kspace::DevWide;
use super::{Arg, CudaSpace, DevVector, Module, u};
use crate::backend::cuda::{eigh_jacobi, eigh_large};
use crate::core::error::Result;
use crate::solvers::kspace::calib::{Calib, Ops as Calibration};
use crate::solvers::kspace::nullspace::Ops;
use std::ops::Range;

pub(crate) static MODULE: Module = Module {
    name: "solvers_nullspace.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("nullspace.cu")
    ),
    kernels: &["ns_narrow", "ns_projector", "ns_clear", "ns_kernels"],
};

/// Complex128 elements of one item: `a`, `v` and `p` in complex64, `w` in float32 and the
/// eigh's own work.
fn words(n: usize) -> usize {
    let large = if n > eigh_jacobi::MAX_N {
        eigh_large::scratch_bytes(1, n).div_ceil(16)
    } else {
        0
    };
    (3 * n * n).div_ceil(2) + n.div_ceil(4) + 2 + large
}

impl Ops for CudaSpace {
    fn null_scratch(&self, n: usize) -> Result<DevWide> {
        self.wide(words(n))
    }

    fn null_kernels(
        &self,
        c: &Calib,
        rcond: f64,
        range: Range<usize>,
        gram: &DevWide,
        scratch: &mut DevWide,
        out: &mut DevVector,
    ) -> Result<()> {
        let (n, items) = (c.unknowns(), range.len());
        let (h, w) = c.plane;
        let per = c.coils * c.coils * h * w;
        super::same("gram", gram.len, self.items() * n * n)?;
        super::same("kernels", out.len, self.items() * per)?;
        // a, v and p of every item of the range, then w, then the eigh's work, 16-byte aligned.
        let matrix = (8 * items * n * n) as u64;
        let a = scratch.ptr;
        let (v, p) = (a + matrix, a + 2 * matrix);
        let values = a + 3 * matrix;
        let work = (values + (4 * items * n) as u64).next_multiple_of(16);
        let need = (work - a) as usize
            + if n > eigh_jacobi::MAX_N {
                eigh_large::scratch_bytes(items, n)
            } else {
                0
            };
        if need > 16 * scratch.len {
            return Err(crate::core::error::Error::Runtime(format!(
                "null-space scratch of {} bytes, need {need}",
                16 * scratch.len
            )));
        }
        let mut args = [Arg::P(gram.ptr), Arg::P(a), u(n), u(range.start), u(items)];
        self.run_in(&MODULE, "ns_narrow", (n * n, items), &mut args)?;
        if let Some(l) = &self.l {
            let on = (self.ordinal, l.stream());
            if n > eigh_jacobi::MAX_N {
                eigh_large::eigh(on, [a, values, v, work], items, n)?;
            } else {
                eigh_jacobi::eigh(false, on, a, values, v, items, n)?;
            }
        }
        let mut args = [
            Arg::P(values),
            Arg::P(v),
            Arg::P(p),
            u(n),
            Arg::F((rcond * rcond) as f32),
            u(items),
        ];
        self.run_in(&MODULE, "ns_projector", (n * n, items), &mut args)?;
        let mut args = [
            Arg::P(out.ptr),
            Arg::L(per as u64),
            u(range.start),
            u(items),
        ];
        self.run_in(&MODULE, "ns_clear", (per, items), &mut args)?;
        let (dh, dw) = (2 * c.window.0 - 1, 2 * c.window.1 - 1);
        let mut args = [
            Arg::P(p),
            Arg::P(out.ptr),
            u(c.coils),
            u(c.window.0),
            u(c.window.1),
            u(h),
            u(w),
            u(range.start),
            u(items),
        ];
        let grid = (c.coils * c.coils * dh * dw, items);
        self.run_in(&MODULE, "ns_kernels", grid, &mut args)
    }
}

//! The device half of `solvers/kspace/nullspace` over `nullspace.cu` and the CUDA eigh.

use super::kspace::DevWide;
use super::lowrank::dense::{self, DevMat, DevReals, DevWork};
use super::{Arg, CudaSpace, DevScalars, DevVector, Module, u};
use crate::backend::cuda::{eigh_jacobi, eigh_large};
use crate::core::error::Result;
use crate::solvers::kspace::calib::{Calib, Ops as Calibration};
use crate::solvers::kspace::nullspace::Ops;
use crate::solvers::lowrank::dense::{Dense, h, n};

pub(crate) static MODULE: Module = Module {
    name: "solvers_nullspace.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("nullspace.cu")
    ),
    kernels: &[
        "ns_narrow",
        "ns_projector",
        "ns_kernels",
        "ns_circulant",
        "ns_power",
        "ns_shift",
    ],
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

impl CudaSpace {
    /// [`Dense::orthonormalize`] of the first `count` matrices.
    pub(in crate::backend::cuda::solvers) fn orthonormalize_first(
        &self,
        count: usize,
        gram: &mut DevMat,
        y: &mut DevMat,
    ) -> Result<()> {
        if y.cols > dense::MAX_K {
            return Err(crate::core::error::Error::Unsupported(format!(
                "{} vectors exceed the orthonormalisation's {}",
                y.cols,
                dense::MAX_K
            )));
        }
        let mut a = [Arg::P(gram.ptr), Arg::P(y.ptr), u(y.rows), u(y.cols)];
        self.lane(&dense::MODULE, "ds_orth", (count, 1), 256, &mut a)
    }

    /// `out` = the sums of the `(u, u)` matrices at `p` over equal window differences.
    fn spread(&self, c: &Calib, p: u64, out: &mut DevVector) -> Result<()> {
        let (items, (h, w)) = (self.items, c.plane);
        let per = c.coils * c.coils * h * w;
        super::same("kernels", out.len, items * per)?;
        if let Some(l) = &self.l {
            l.zero(out.ptr, 8 * per * items)?;
        }
        let (dh, dw) = (2 * c.window.0 - 1, 2 * c.window.1 - 1);
        let mut args = [
            Arg::P(p),
            Arg::P(out.ptr),
            u(c.coils),
            u(c.window.0),
            u(c.window.1),
            u(h),
            u(w),
            u(items),
        ];
        let grid = (c.coils * c.coils * dh * dw, items);
        self.run_in(&MODULE, "ns_kernels", grid, &mut args)
    }
}

impl Ops for CudaSpace {
    const PARALLEL_INVERSES: bool = true;

    fn null_scratch(&self, n: usize) -> Result<DevWide> {
        self.wide(words(n))
    }

    fn null_kernels(
        &self,
        c: &Calib,
        rcond: f64,
        gram: &DevWide,
        scratch: &mut DevWide,
        out: &mut DevVector,
    ) -> Result<()> {
        let (n, items) = (c.unknowns(), self.items);
        super::same("gram", gram.len, self.items * n * n)?;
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
        let mut args = [Arg::P(gram.ptr), Arg::P(a), u(n), u(items)];
        self.run_in(&MODULE, "ns_narrow", (n * n, items), &mut args)?;
        if let Some(l) = &self.l {
            let on = (self.ordinal, l.stream());
            eigh_large::eigh_any(false, on, [a, values, v, work], 0, items, n)?;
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
        self.spread(c, p, out)
    }

    fn circulant_gram(
        &self,
        c: &Calib,
        scale: f64,
        corr: &DevVector,
        add: bool,
        gram: &mut DevMat,
    ) -> Result<()> {
        let (n, (h, w)) = (c.unknowns(), c.plane);
        super::same(
            "correlations",
            corr.len,
            self.items * c.coils * c.coils * h * w,
        )?;
        super::same("gram", gram.count * gram.size(), self.items * n * n)?;
        let mut args = [
            Arg::P(corr.ptr),
            Arg::P(gram.ptr),
            Arg::D(scale),
            u(usize::from(add)),
            u(c.coils),
            u(c.window.0),
            u(c.window.1),
            u(h),
            u(w),
            u(self.items),
        ];
        self.run_in(&MODULE, "ns_circulant", (n * n, self.items), &mut args)
    }

    fn power_gains(
        &self,
        w: &DevReals,
        top: &DevScalars,
        e: f64,
        q: f64,
        d: &mut DevReals,
    ) -> Result<()> {
        super::same("gains", d.len, w.len)?;
        let mut args = [
            Arg::P(w.ptr),
            Arg::P(top.ptr),
            Arg::P(d.ptr),
            Arg::D(e),
            Arg::D(q),
            u(w.len),
            u(self.items),
        ];
        self.run_in(&MODULE, "ns_power", (w.len, self.items), &mut args)
    }

    fn shifted_inverses(
        &self,
        work: &DevWork,
        gram: &DevMat,
        top: &DevScalars,
        shifts: &[(f64, f64)],
        (shifted, root): (&mut DevMat, &mut DevMat),
        out: &mut DevMat,
    ) -> Result<()> {
        let (size, items) = (gram.size(), self.items);
        super::same("shifted matrix", shifted.size(), size)?;
        super::same("root", root.size(), size)?;
        super::same("roots", root.count, shifted.count)?;
        for (part, shifts) in shifts.chunks((root.count / items).max(1)).enumerate() {
            for (j, (e, _)) in shifts.iter().enumerate() {
                let from = (16 * j * items * size) as u64;
                let mut args = [
                    Arg::P(gram.ptr),
                    Arg::P(top.ptr),
                    Arg::D(*e),
                    u(gram.rows),
                    u(items),
                    Arg::P(shifted.ptr + from),
                    Arg::P(root.ptr + from),
                ];
                self.run_in(&MODULE, "ns_shift", (size, items), &mut args)?;
            }
            // `root root^H` is the inverse after the triangular solve.
            self.orthonormalize_first(shifts.len() * items, shifted, root)?;
            for (at, (_, weight)) in shifts.iter().enumerate() {
                let beta = if part + at == 0 { 0.0 } else { 1.0 };
                for item in 0..items {
                    let of = at * items + item;
                    self.gemm(work, *weight, n(root, of), h(root, of), beta, (out, item))?;
                }
            }
        }
        Ok(())
    }

    fn difference_kernels(
        &self,
        c: &Calib,
        p: &DevMat,
        narrow: &mut DevVector,
        out: &mut DevVector,
    ) -> Result<()> {
        let (n, items) = (c.unknowns(), self.items);
        super::same("weights", p.count * p.size(), items * n * n)?;
        super::same("narrow weights", narrow.len, items * n * n)?;
        let mut args = [Arg::P(p.ptr), Arg::P(narrow.ptr), u(n), u(items)];
        self.run_in(&MODULE, "ns_narrow", (n * n, items), &mut args)?;
        self.spread(c, narrow.ptr, out)
    }
}

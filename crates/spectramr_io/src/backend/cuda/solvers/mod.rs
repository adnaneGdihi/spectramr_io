//! The solver space on CUDA (`crate::solvers::space::Space`): complex64 vectors at device
//! addresses, NVRTC kernels (`vec.cu`, `mri.cu`) and the shared cuFFT plan cache, enqueued on
//! torch's stream over one workspace torch owns.
//!
//! A space is made *measuring* or *running*. Measuring, every operation returns at once and the
//! space only adds up what the method takes from it: its buffers, the largest cuFFT work area and
//! the largest reduction tree. Running, the same method carves the same buffers, in the same
//! order, from a workspace of that size, so nothing allocates and nothing crosses to the host but
//! `Space::read`, the seeded start of the power iteration and the filter taps (uploads in setup).
//!
//! Against the host space: the same float32 products and sums in the same order; the DFTs and the
//! order of the float64 reductions differ, so a solve agrees to rounding (`RelPeak`).

use crate::backend::cuda::runtime::common::{BLOCK, aligned, u};
use crate::backend::cuda::runtime::plan::{self, Precision};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::{Error, Result};
use crate::solvers::space::{Coef, Lead};
use std::cell::Cell;

pub use run::{Tensors, solve, workspace_bytes};

mod planes;
mod run;
mod space;
#[cfg(test)]
mod tests;

pub(crate) static MODULE: Module = Module {
    name: "solvers.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("vec.cu"),
        include_str!("mri.cu")
    ),
    kernels: &[
        "sv_axpby",
        "sv_scale",
        "sv_extra",
        "sv_hold",
        "sv_shrink",
        "sv_dot",
        "sv_diff",
        "sv_norm",
        "sv_wpeak",
        "sv_power",
        "sv_fold",
        "sv_map",
        "sv_shift",
        "sv_order",
        "sv_weigh",
        "sv_expand",
        "sv_combine",
        "sv_dwt2",
        "sv_dwt8",
        "sv_dwt",
    ],
};

/// Values one block reduces (`SV_CHUNK` in `vec.cu`).
const CHUNK: usize = 4096;
/// The driver's limit of a grid's y dimension; the kernels stride past it.
const MAX_Y: usize = 65535;

/// A complex64 vector of `len` elements over all items, at `ptr`.
pub struct DevVector {
    ptr: u64,
    len: usize,
}

impl DevVector {
    /// The caller's tensor. An input is only ever passed to a method by shared reference.
    pub fn at(ptr: u64, len: usize) -> Self {
        DevVector { ptr, len }
    }
}

/// Float32 weights.
pub struct DevWeights {
    ptr: u64,
    len: usize,
}

impl DevWeights {
    pub fn at(ptr: u64, len: usize) -> Self {
        DevWeights { ptr, len }
    }
}

/// `items` float64 values.
pub struct DevScalars {
    ptr: u64,
}

impl DevScalars {
    pub fn at(ptr: u64) -> Self {
        DevScalars { ptr }
    }
}

/// The three regions of a workspace: the method's buffers, one cuFFT work area and one reduction
/// tree, each its largest use.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Need {
    pub buffers: usize,
    pub fft: usize,
    pub tree: usize,
}

impl Need {
    pub fn bytes(&self) -> usize {
        self.buffers + self.fft + self.tree
    }
}

pub struct CudaSpace {
    /// `None` while measuring.
    l: Option<Launch>,
    ordinal: i32,
    items: usize,
    base: u64,
    need: Need,
    used: Cell<Need>,
}

impl CudaSpace {
    /// A space that only adds up what a method takes from it; it makes the method's cuFFT plans.
    pub fn measuring(ordinal: i32, items: usize) -> Self {
        CudaSpace {
            l: None,
            ordinal,
            items,
            base: 0,
            need: Need::default(),
            used: Cell::default(),
        }
    }

    /// What was taken so far.
    pub fn need(&self) -> Need {
        self.used.get()
    }

    /// The space over the 256-aligned workspace `(address, bytes)` for a method that measured
    /// `need`.
    pub fn running(
        (ordinal, stream): (i32, u64),
        items: usize,
        need: Need,
        (base, bytes): (u64, usize),
    ) -> Result<Self> {
        if bytes < need.bytes() || !base.is_multiple_of(256) {
            return Err(Error::Value(format!(
                "solver workspace of {bytes} bytes at {base:#x}, the solve needs {} bytes \
                 256-aligned",
                need.bytes()
            )));
        }
        Ok(CudaSpace {
            l: Some(Launch::new(&MODULE, ordinal, stream)?),
            ordinal,
            items,
            base,
            need,
            used: Cell::default(),
        })
    }

    /// `bytes` of the buffer region.
    fn take(&self, bytes: usize) -> Result<u64> {
        let mut n = self.used.get();
        let at = n.buffers;
        n.buffers += aligned(bytes);
        if self.l.is_some() && n.buffers > self.need.buffers {
            return Err(Error::Runtime(
                "a solver took more buffers running than measuring; allocate in its setup only"
                    .into(),
            ));
        }
        self.used.set(n);
        Ok(self.base + at as u64)
    }

    fn per_item(&self, len: usize) -> Result<usize> {
        if self.items == 0 || !len.is_multiple_of(self.items) {
            return Err(Error::Value(format!(
                "a vector of {len} elements does not hold {} items",
                self.items
            )));
        }
        Ok(len / self.items)
    }

    /// Enqueues `name` over `rows` runs of `n` elements; nothing while measuring.
    fn run(&self, name: &str, (n, rows): (usize, usize), args: &mut [Arg]) -> Result<()> {
        let Some(l) = &self.l else {
            return Ok(());
        };
        if n == 0 || rows == 0 {
            return Ok(());
        }
        let x = u32::try_from(n.div_ceil(BLOCK as usize))
            .map_err(|_| Error::Unsupported(format!("{name}: {n} elements exceed one launch")))?;
        l.run(name, (x, rows.min(MAX_Y) as u32), BLOCK, args)
    }

    /// The reduction `name(args.., out)` over `n` elements per item, then its tree, into `out`.
    fn reduce(
        &self,
        name: &str,
        n: usize,
        peak: bool,
        args: &[Arg],
        out: &DevScalars,
    ) -> Result<()> {
        let mut left = n.div_ceil(CHUNK).max(1);
        let mut levels = vec![left];
        while left > 1 {
            left = left.div_ceil(CHUNK);
            levels.push(left);
        }
        // The last level is `out` itself.
        let tree: usize = levels[..levels.len() - 1]
            .iter()
            .map(|&v| aligned(8 * v * self.items))
            .sum();
        let mut used = self.used.get();
        used.tree = used.tree.max(tree);
        self.used.set(used);
        if self.l.is_none() {
            return Ok(());
        }
        if tree > self.need.tree {
            return Err(Error::Runtime(
                "a reduction outgrew its measured tree".into(),
            ));
        }
        let mut at = self.base + (self.need.buffers + self.need.fft) as u64;
        let mut src = 0;
        for (k, &v) in levels.iter().enumerate() {
            let dst = if k + 1 == levels.len() { out.ptr } else { at };
            let mut a: Vec<Arg> = if k == 0 {
                args.to_vec()
            } else {
                let below = levels[k - 1] as u64;
                vec![
                    Arg::P(src),
                    Arg::U(peak.into()),
                    Arg::L(below),
                    u(self.items),
                ]
            };
            a.push(Arg::P(dst));
            // One block per chunk.
            let name = if k == 0 { name } else { "sv_fold" };
            self.run(name, (v * BLOCK as usize, self.items), &mut a)?;
            src = dst;
            at += aligned(8 * v * self.items) as u64;
        }
        Ok(())
    }

    /// The unnormalised DFT of `planes` planes in place.
    fn dft(&self, (h, w): (usize, usize), planes: usize, x: u64, inverse: bool) -> Result<()> {
        let Some(l) = &self.l else {
            let bytes = plan::work_bytes_at(self.ordinal, &[h, w], planes, Precision::C64)?;
            let mut used = self.used.get();
            used.fft = used.fft.max(aligned(bytes));
            self.used.set(used);
            return Ok(());
        };
        let work = (self.base + self.need.buffers as u64, self.need.fft);
        plan::fft2(l, self.ordinal, (h, w), planes, x, x, work, inverse)
    }
}

/// The two kernel arguments of a coefficient.
fn coef(c: Coef<DevScalars>) -> [Arg; 2] {
    [Arg::P(c.s.map_or(0, |s| s.ptr)), Arg::D(c.k)]
}

/// The two kernel arguments of a sharing.
fn lead(l: Lead) -> [Arg; 2] {
    [u(l.items), u(l.frames)]
}

fn same(what: &str, a: usize, b: usize) -> Result<()> {
    if a != b {
        return Err(Error::Value(format!("{what}: {a} elements against {b}")));
    }
    Ok(())
}

//! The solver space on CUDA (`crate::solvers::space::Space`): complex64 vectors at device
//! addresses, NVRTC kernels (`vec.cu`, `mri.cu`) and the shared cuFFT plan cache, enqueued on
//! torch's stream over one workspace torch owns.
//!
//! A space is made *measuring* or *running*. Measuring, every operation returns at once and only
//! adds up what the method takes: its buffers, the largest cuFFT work area and reduction tree.
//! Running, the method carves the same buffers in the same order from a workspace of that size:
//! nothing allocates, and only `Space::read`, the power iteration's start and the filter taps cross.
//!
//! Against the host space: the same float32 products and sums in the same order; the DFTs and the
//! order of the float64 reductions differ, so a solve agrees to rounding (`RelPeak`).

use crate::backend::cuda::runtime::common::{BLOCK, aligned, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::{Error, Result};
use crate::solvers::space::{Coef, Lead, statuses};
use std::cell::Cell;

pub use denoised::{DeviceSolve, denoised_bytes};
pub use run::{Tensors, solve, workspace_bytes};

mod denoised;
mod dynamic;
mod field;
mod field_regions;
mod fit;
mod fit_lcm;
mod fit_lm;
mod fit_match;
mod fit_spectral;
mod ghost;
mod gmap;
mod gram;
mod grog;
mod krylov;
mod krylov_bands;
mod kspace;
mod launch;
mod lowrank;
mod noncart;
mod nonlinear;
mod nullspace;
mod planes;
mod qmri;
mod qmri_bssfp;
mod qmri_maps;
mod qmri_smooth;
mod run;
mod signal;
mod sms;
mod space;
mod sparsity;
mod splitting;
mod stencil;
#[cfg(test)]
mod tests;
mod unfold;
mod vcc;

/// `SV_MAX_ITER` and the other status codes as the kernels name them.
macro_rules! defines {
    ($($v:ident $code:literal $name:literal $cu:literal,)*) => {
        concat!($("#define ", $cu, " ", $code, ".0\n"),*)
    };
}

pub(crate) static MODULE: Module = Module {
    name: "solvers.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        statuses!(defines),
        include_str!("vec.cu"),
        include_str!("lead.cuh"),
        include_str!("mri.cu")
    ),
    kernels: &[
        "sv_axpby",
        "sv_scale",
        "sv_blank",
        "sv_extra",
        "sv_hold",
        "sv_shrink",
        "sv_dot",
        "sv_relax",
        "sv_gram_kind",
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

#[cfg(test)]
use super::precision_tests::Row;

/// The lanes' own kernel modules.
#[cfg(test)]
pub(super) fn modules() -> impl Iterator<Item = &'static Module> {
    [
        gram::MODULES,
        kspace::MODULES,
        splitting::MODULES,
        lowrank::MODULES,
        noncart::MODULES,
        nonlinear::MODULES,
        signal::MODULES,
        field::MODULES,
        field_regions::MODULES,
        fit::MODULES,
        fit_lcm::MODULES,
        dynamic::MODULES,
        fit_spectral::MODULES,
        qmri::MODULES,
        qmri_maps::MODULES,
        qmri_bssfp::MODULES,
        krylov::MODULES,
        qmri_smooth::MODULES,
        sparsity::MODULES,
    ]
    .into_iter()
    .flatten()
    .copied()
}

/// The lanes' own precision rows.
#[cfg(test)]
pub(super) fn precision() -> impl Iterator<Item = Row> {
    [
        gram::PRECISION,
        kspace::PRECISION,
        splitting::PRECISION,
        lowrank::PRECISION,
        noncart::PRECISION,
        nonlinear::PRECISION,
        signal::PRECISION,
        field::PRECISION,
        field_regions::PRECISION,
        fit::PRECISION,
        fit_lcm::PRECISION,
        dynamic::PRECISION,
        denoised::PRECISION,
        qmri::PRECISION,
        qmri_maps::PRECISION,
        qmri_bssfp::PRECISION,
        krylov::PRECISION,
        qmri_smooth::PRECISION,
        sparsity::PRECISION,
    ]
    .into_iter()
    .flatten()
    .copied()
}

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
    /// Set by `dft_order`.
    gram: Option<Box<gram::Gram>>,
}

impl DevWeights {
    pub fn at(ptr: u64, len: usize) -> Self {
        DevWeights {
            ptr,
            len,
            gram: None,
        }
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
    pub fn running(at: (i32, u64), items: usize, need: Need, work: (u64, usize)) -> Result<Self> {
        Self::resuming(at, items, (need, Need::default()), work)
    }

    /// [`CudaSpace::running`] for a method that stopped and goes on: `used` is [`CudaSpace::need`]
    /// of the space it stopped in, whose buffers its state still holds, and new ones come after
    /// them. The workspace is the same one and has not moved.
    pub fn resuming(
        (ordinal, stream): (i32, u64),
        items: usize,
        (need, used): (Need, Need),
        work: (u64, usize),
    ) -> Result<Self> {
        let mut s = Self::placed((ordinal, items), (need, used), work)?;
        s.l = Some(Launch::new(&MODULE, ordinal, stream)?);
        Ok(s)
    }

    /// Checked, and not launching yet.
    fn placed(
        (ordinal, items): (i32, usize),
        (need, used): (Need, Need),
        (base, bytes): (u64, usize),
    ) -> Result<Self> {
        if bytes < need.bytes() || !base.is_multiple_of(256) {
            return Err(Error::Value(format!(
                "solver workspace of {bytes} bytes at {base:#x}, the solve needs {} bytes \
                 256-aligned",
                need.bytes()
            )));
        }
        if used.buffers > need.buffers {
            return Err(Error::Value(format!(
                "a solve that measured {} bytes of buffers cannot go on after {}",
                need.buffers, used.buffers
            )));
        }
        Ok(CudaSpace {
            l: None,
            ordinal,
            items,
            base,
            need,
            used: Cell::new(used),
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

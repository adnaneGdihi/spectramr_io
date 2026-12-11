//! The CUDA bodies of the coil stages (`transforms::device::{noise_power, whiten, compress,
//! combine, espirit}`): one NVRTC module of their own (`coils.cu`), launched on the caller's
//! stream inside the Subject launcher's context. The dense linear algebra (`la.cu`, `eigh.cu`,
//! `eigh_top.cu`) ports `kernels::linalg` statement for statement in float64, so a device item
//! gives the host's bits.

pub(super) mod noise_power;

use super::Dev;
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::{Error, Result};

static MODULE: Module = Module {
    name: "coils.cu",
    source: concat!(
        include_str!("../../runtime/hypot.cu"),
        include_str!("../../runtime/hypot64.cu"),
        include_str!("la.cu"),
        include_str!("eigh.cu"),
        include_str!("eigh_top.cu"),
        include_str!("noise_power.cu"),
    ),
    kernels: &["np_power_c8", "np_power_c16"],
};

/// This module's launch context on the call's device and stream.
pub(super) struct Coils {
    pub l: Launch,
}

impl Coils {
    pub fn new(dev: &Dev) -> Result<Self> {
        Ok(Self {
            l: Launch::new(&MODULE, dev.ordinal, dev.l.stream())?,
        })
    }

    /// `n` threads in blocks of `block` over a 1-D grid.
    pub fn run(&self, name: &str, n: usize, block: u32, args: &mut [Arg]) -> Result<()> {
        let blocks = u32::try_from(n.div_ceil(block as usize))
            .map_err(|_| Error::Unsupported(format!("{name}: {n} threads exceed one launch")))?;
        self.l.run(name, (blocks.max(1), 1), block, args)
    }
}

pub(super) fn u(v: usize) -> Arg {
    Arg::U(v as u32)
}

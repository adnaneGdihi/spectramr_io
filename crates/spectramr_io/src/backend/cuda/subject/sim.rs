//! The NVRTC module of the simulation stages (L9g: Sim2Rank, the twin, the NUFFT stages, slice
//! profile, resolution, B0, ULF, unwarp), apart from the Subject module so its kernels grow
//! without touching the shared table.

use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::{Error, Result};

pub(crate) static MODULE: Module = Module {
    name: "sim.cu",
    source: include_str!("sim.cu"),
    kernels: &[
        "s2_canon4",
        "s2_canon8",
        "s2_negative",
        "s2_fold",
        "tw_join",
        "tw_split",
        "tw_cut",
        "tw_place",
    ],
};

const BLOCK: u32 = 256;

/// The simulation kernels on `ordinal`, launched on `stream`.
pub(super) struct Sim(pub Launch);

impl Sim {
    pub fn new(ordinal: i32, stream: u64) -> Result<Self> {
        Ok(Sim(Launch::new(&MODULE, ordinal, stream)?))
    }

    /// `name` over `n` threads in blocks of 256.
    pub fn run(&self, name: &str, n: usize, args: &mut [Arg]) -> Result<()> {
        let blocks = u32::try_from(n.div_ceil(BLOCK as usize))
            .map_err(|_| Error::Unsupported(format!("{n} threads exceed one launch")))?;
        self.0.run(name, (blocks.max(1), 1), BLOCK, args)
    }
}

//! Launch of `kernels/parcels.rs` on torch's stream, a block of threads per kind.

use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::{Error, Result};
use crate::kernels::parcels::Scan;

pub(crate) static MODULE: Module = Module {
    name: "parcels.cu",
    source: include_str!("parcels.cu"),
    kernels: &["pa_follow"],
};

/// Device pointers to the arrays of [`Scan`] and the result.
pub struct Buffers {
    pub kinds: u64,
    pub table: u64,
    pub train: u64,
    pub groups: u64,
    pub due: u64,
    pub out: u64,
}

pub fn follow((device, stream): (i32, u64), s: &Scan, b: &Buffers) -> Result<()> {
    s.check()?;
    if s.size() == 0 {
        return Ok(());
    }
    let blocks = u32::try_from(s.nkind())
        .map_err(|_| Error::Unsupported(format!("{} kinds exceed one launch", s.nkind())))?;
    let mut args = [
        Arg::P(b.kinds),
        Arg::P(b.table),
        Arg::P(b.train),
        Arg::P(b.groups),
        Arg::P(b.due),
        Arg::P(b.out),
        u(s.due.len()),
        u(s.parcels()),
        u(s.levels),
        u(s.edges()),
        u(s.ngroup()),
        u(s.bins),
        u(s.nkind()),
        u(s.wanted),
        u(usize::from(s.periodic)),
        Arg::F(s.low),
        Arg::F(s.width),
        Arg::F(s.spoil[0]),
        Arg::F(s.spoil[1]),
        u(usize::from(s.turns())),
    ];
    Launch::new(&MODULE, device, stream)?.run("pa_follow", (blocks, 1), 256, &mut args)
}

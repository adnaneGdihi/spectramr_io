//! Launch of `kernels/streamline.rs` on torch's stream, a thread per streamline.

use crate::backend::cuda::runtime::common::{BLOCK, grid_checked, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::Result;

pub(crate) static MODULE: Module = Module {
    name: "streamline.cu",
    source: concat!(
        include_str!("runtime/fconst.cuh"),
        include_str!("streamline.cu")
    ),
    kernels: &["sl_follow"],
};

/// Device pointers to the arrays of `kernels::streamline::follow` and the result.
pub struct Buffers {
    pub rate: u64,
    pub next: u64,
    pub cell: u64,
    pub place: u64,
    pub out: u64,
}

/// `starts` streamlines over at most `most` cells each.
pub fn follow((device, stream): (i32, u64), b: &Buffers, starts: usize, most: usize) -> Result<()> {
    if starts == 0 {
        return Ok(());
    }
    let mut args = [
        Arg::P(b.rate),
        Arg::P(b.next),
        Arg::P(b.cell),
        Arg::P(b.place),
        Arg::P(b.out),
        u(starts),
        u(most),
    ];
    let grid = grid_checked(starts)?;
    Launch::new(&MODULE, device, stream)?.run("sl_follow", grid, BLOCK, &mut args)
}

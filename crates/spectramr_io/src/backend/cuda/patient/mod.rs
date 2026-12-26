//! The CUDA path of the patient twin: `patient.cu` samples the flat scene and material table of
//! `crate::patient` on torch's stream. The host builds the scene; only the sampling runs here.

pub mod growth;

use crate::backend::cuda::runtime::common::{BLOCK, grid_checked, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::Result;
use crate::patient::render::Grid;

pub(crate) static MODULE: Module = Module {
    name: "patient.cu",
    source: include_str!("patient.cu"),
    kernels: &["pt_render"],
};

/// Device pointers: `rows` float64, `table` float32, `maps` float32 `(6, cells)`, `labels` uint8.
pub struct Buffers {
    pub rows: u64,
    pub table: u64,
    pub maps: u64,
    pub labels: u64,
}

/// Enqueue the sampling of `nrow` scene rows on `grid`; `warp` is `Warp::flat`.
pub fn render(
    (device, stream): (i32, u64),
    nrow: usize,
    warp: [f64; 6],
    grid: &Grid,
    b: &Buffers,
) -> Result<()> {
    let l = Launch::new(&MODULE, device, stream)?;
    let [cx, cy, cz, radius, amp, width] = warp.map(Arg::D);
    let mut args = [
        Arg::P(b.rows),
        u(nrow),
        cx,
        cy,
        cz,
        radius,
        amp,
        width,
        Arg::P(b.table),
        u(grid.cells.0),
        u(grid.cells.1),
        Arg::D(grid.step.0),
        Arg::D(grid.step.1),
        Arg::D(grid.origin.0),
        Arg::D(grid.origin.1),
        Arg::D(grid.z),
        Arg::P(b.maps),
        Arg::P(b.labels),
    ];
    l.run("pt_render", grid_checked(grid.len())?, BLOCK, &mut args)
}

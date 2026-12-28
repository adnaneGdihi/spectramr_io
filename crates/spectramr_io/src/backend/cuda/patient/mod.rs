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

/// Device pointers: `rows` and `heads` (7 per scene: `Warp::flat`, the height) float64, `table`
/// float32, `maps` float32 `(scene, 6, cells)`, `labels` uint8 `(scene, cells)`.
pub struct Buffers {
    pub rows: u64,
    pub heads: u64,
    pub table: u64,
    pub maps: u64,
    pub labels: u64,
}

/// Enqueue the sampling of `scenes` scenes of `nrow` rows each on `grid`, whose `z` is not read.
pub fn render(
    (device, stream): (i32, u64),
    (scenes, nrow): (usize, usize),
    grid: &Grid,
    b: &Buffers,
) -> Result<()> {
    let l = Launch::new(&MODULE, device, stream)?;
    let mut args = [
        Arg::P(b.rows),
        u(nrow),
        Arg::P(b.heads),
        u(scenes),
        Arg::P(b.table),
        u(grid.cells.0),
        u(grid.cells.1),
        Arg::D(grid.step.0),
        Arg::D(grid.step.1),
        Arg::D(grid.origin.0),
        Arg::D(grid.origin.1),
        Arg::P(b.maps),
        Arg::P(b.labels),
    ];
    l.run(
        "pt_render",
        grid_checked(scenes * grid.len())?,
        BLOCK,
        &mut args,
    )
}

#[cfg(test)]
mod tests {
    use crate::patient::{shape, tissue, values};

    #[test]
    fn the_kernel_counts_tissues_columns_and_constraints_as_the_host_does() {
        for (name, value) in [
            ("PT_TISSUES", tissue::N_TISSUE),
            ("PT_COLS", values::COLS),
            ("PT_MAXC", shape::MAXC),
        ] {
            let line = format!("#define {name} {value}\n");
            assert!(super::MODULE.source.contains(&line), "{line}");
        }
    }
}

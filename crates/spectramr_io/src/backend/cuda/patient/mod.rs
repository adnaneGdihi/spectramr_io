//! The CUDA path of the patient twin: `patient.cu` samples the flat scene and material table of
//! `crate::patient` on torch's stream. The host builds the scene; only the sampling runs here.

pub mod growth;

use crate::backend::cuda::runtime::common::{BLOCK, grid_checked, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::Result;

pub(crate) static MODULE: Module = Module {
    name: "patient.cu",
    source: include_str!("patient.cu"),
    kernels: &["pt_render"],
};

/// Numbers of a scene in `heads`: `Warp::flat`, the height, step and origin along `(y, x)`, the first row and their count, `Grid::slope`.
pub const SCENE: usize = 15;

/// Device pointers: `rows` and `heads` ([`SCENE`] each) float64, `table`
/// float32, `maps` float32 `(scene, 6, cells)`, `labels` uint8 `(scene, cells)`.
pub struct Buffers {
    pub rows: u64,
    pub heads: u64,
    pub table: u64,
    pub maps: u64,
    pub labels: u64,
}

/// Enqueue the sampling of `scenes` scenes of `(ny, nx)` cells, whose heads point into `nrow` rows.
pub fn render(
    (device, stream): (i32, u64),
    (scenes, nrow): (usize, usize),
    (ny, nx): (usize, usize),
    b: &Buffers,
) -> Result<()> {
    let l = Launch::new(&MODULE, device, stream)?;
    let mut args = [
        Arg::P(b.rows),
        u(nrow),
        Arg::P(b.heads),
        u(scenes),
        Arg::P(b.table),
        u(ny),
        u(nx),
        Arg::P(b.maps),
        Arg::P(b.labels),
    ];
    l.run(
        "pt_render",
        grid_checked(scenes * ny * nx)?,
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
            ("PT_SCENE", super::SCENE),
        ] {
            let line = format!("#define {name} {value}\n");
            assert!(super::MODULE.source.contains(&line), "{line}");
        }
    }
}

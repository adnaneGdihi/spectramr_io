//! The CUDA path of the tumour growth steps: one launch per step on torch's stream, so the time
//! loop costs no host round trip.

use crate::backend::cuda::runtime::common::{BLOCK, grid_checked, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::Result;

pub(crate) static MODULE: Module = Module {
    name: "growth.cu",
    source: include_str!("growth.cu"),
    kernels: &["gr_plane", "gr_layers"],
};

/// Device pointers to float32: the density `(nz, ny, nx)`, a scratch of its size, and the face
/// coefficients `(nz, ny - 1, nx)`, `(nz, ny, nx - 1)` and `(nz - 1, ny, nx)`.
pub struct Buffers {
    pub density: u64,
    pub scratch: u64,
    pub cy: u64,
    pub cx: u64,
    pub cz: u64,
}

pub struct Steps {
    pub dims: (usize, usize, usize),
    pub n: usize,
    pub dt: f64,
    pub rho: f64,
    pub kill: bool,
    pub gain: f64,
    pub crowding: f64,
    pub zsteps: usize,
}

/// Enqueue `s` on the stream; the result is in `b.density`.
pub fn advance((device, stream): (i32, u64), s: &Steps, b: &Buffers) -> Result<()> {
    let l = Launch::new(&MODULE, device, stream)?;
    let (nz, ny, nx) = s.dims;
    let cells = nz * ny * nx;
    let grid = grid_checked(cells)?;
    let [dims_z, dims_y, dims_x] = [u(nz), u(ny), u(nx)];
    let (mut src, mut dst) = (b.density, b.scratch);
    for _ in 0..s.n {
        let mut args = [
            Arg::P(src),
            Arg::P(dst),
            Arg::P(b.cy),
            Arg::P(b.cx),
            dims_z,
            dims_y,
            dims_x,
            Arg::F(s.dt as f32),
            Arg::F(s.rho as f32),
            Arg::U(u32::from(s.kill)),
            Arg::F(s.gain as f32),
            Arg::F(s.crowding as f32),
        ];
        l.run("gr_plane", grid, BLOCK, &mut args)?;
        std::mem::swap(&mut src, &mut dst);
        for _ in 0..s.zsteps {
            let mut args = [
                Arg::P(src),
                Arg::P(dst),
                Arg::P(b.cz),
                dims_z,
                dims_y,
                dims_x,
                Arg::F((s.dt / s.zsteps as f64) as f32),
            ];
            l.run("gr_layers", grid, BLOCK, &mut args)?;
            std::mem::swap(&mut src, &mut dst);
        }
    }
    if src != b.density {
        l.copy(b.density, src, 4 * cells)?;
    }
    Ok(())
}

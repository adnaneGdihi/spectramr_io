//! The CUDA path of the tumour growth steps: one launch per step on torch's stream, so the time
//! loop costs no host round trip.

use crate::backend::cuda::runtime::common::{BLOCK, grid_checked, u};
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::error::Result;

pub(crate) static MODULE: Module = Module {
    name: "growth.cu",
    source: include_str!("growth.cu"),
    kernels: &["gr_plane", "gr_plane_fields", "gr_plane_law", "gr_layers"],
};

/// Device pointers to float32: the density `(nz, ny, nx)`, a scratch of its size, and the face
/// coefficients `(nz, ny - 1, nx)`, `(nz, ny, nx - 1)` and `(nz - 1, ny, nx)`.
pub struct Buffers {
    pub density: u64,
    pub scratch: u64,
    pub cy: u64,
    pub cx: u64,
    pub cz: u64,
    /// A rate per cell in place of `Steps::rho`, `gain` and `crowding`.
    pub fields: Option<Fields>,
    /// A law over `u`; `Steps::gain` is then the factor of each step.
    pub law: Option<Law>,
}

/// Device pointers: rate fields `(nz, ny, nx)` (`rate_u` 0 is absent) and two tables of `n` floats.
pub struct Law {
    pub rate: u64,
    pub rate_u: u64,
    pub f: u64,
    pub g: u64,
    pub n: usize,
}

/// Device pointers to float32 fields `(nz, ny, nx)`; 0 is absent. `gain` and `crowding` are read
/// under treatment only.
pub struct Fields {
    pub rate: u64,
    pub rate_u: u64,
    pub gain: u64,
    pub crowding: u64,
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
        match &b.fields {
            _ if b.law.is_some() => {
                let law = b.law.as_ref().expect("checked above");
                let mut args = [
                    Arg::P(src),
                    Arg::P(dst),
                    Arg::P(b.cy),
                    Arg::P(b.cx),
                    dims_z,
                    dims_y,
                    dims_x,
                    Arg::F(s.dt as f32),
                    Arg::P(law.rate),
                    Arg::P(law.rate_u),
                    Arg::P(law.f),
                    Arg::P(law.g),
                    u(law.n),
                    Arg::F(s.gain as f32),
                ];
                l.run("gr_plane_law", grid, BLOCK, &mut args)?;
            }
            None => {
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
            }
            Some(f) => {
                let mut args = [
                    Arg::P(src),
                    Arg::P(dst),
                    Arg::P(b.cy),
                    Arg::P(b.cx),
                    dims_z,
                    dims_y,
                    dims_x,
                    Arg::F(s.dt as f32),
                    Arg::P(f.rate),
                    Arg::P(f.rate_u),
                    Arg::U(u32::from(s.kill)),
                    Arg::P(f.gain),
                    Arg::P(f.crowding),
                ];
                l.run("gr_plane_fields", grid, BLOCK, &mut args)?;
            }
        }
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
                Arg::P(b.law.as_ref().map_or(0, |law| law.g)),
                u(b.law.as_ref().map_or(0, |law| law.n)),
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

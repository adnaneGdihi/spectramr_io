//! `F.interpolate` (bilinear, bicubic, nearest) and `F.grid_sample` (bilinear, trilinear) on CUDA
//! tensors (`--features cuda`): torch owns the buffers and the stream; this enqueues `interp.cu`
//! and never synchronises, allocates or copies to the host. The taps and sums are
//! `runtime/interp.cuh`, the device twin of `kernels::interp`, so a result equals the host's bit
//! for bit (the float32/float64 and padding rules of `bilinear.rs`, `bicubic.rs` and
//! `grid_sample.rs`).

use crate::backend::cuda::runtime::common::u;
use crate::backend::cuda::runtime::rt::{Arg, Launch, Module};
use crate::core::dtype::DType;
use crate::core::error::{Error, Result};
use crate::kernels::interp::grid_sample::Padding;

pub static MODULE: Module = Module {
    name: "interp.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/interp.cuh"),
        include_str!("interp.cu")
    ),
    kernels: &[
        "ip_bilinear_f32",
        "ip_bilinear_f64",
        "ip_bicubic_f32",
        "ip_nearest_1",
        "ip_nearest_2",
        "ip_nearest_4",
        "ip_nearest_8",
        "ip_nearest_16",
        "gs_2d_f32",
        "gs_3d_f32",
    ],
};

const BLOCK: u32 = 256;
const MAX_BLOCKS: u64 = 1 << 16;

/// The interpolation of `resample:interpolate` that has a kernel here (`area` is `cuda::area`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Bilinear,
    Bicubic,
    Nearest,
}

impl Mode {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "bilinear" => Ok(Mode::Bilinear),
            "bicubic" => Ok(Mode::Bicubic),
            "nearest" => Ok(Mode::Nearest),
            m => Err(Error::Value(format!(
                "resample:interpolate: unknown mode {m:?}; the CUDA kernels take bilinear, \
                 bicubic or nearest (area is its own op)"
            ))),
        }
    }
}

/// The kernel of `mode` on `dtype`, or a refusal naming both.
fn interp_kernel(mode: Mode, dtype: DType) -> Result<&'static str> {
    Ok(match (mode, dtype) {
        (Mode::Bilinear, DType::F32) => "ip_bilinear_f32",
        (Mode::Bilinear, DType::F64) => "ip_bilinear_f64",
        (Mode::Bicubic, DType::F32) => "ip_bicubic_f32",
        (Mode::Nearest, d) => match d.size() {
            1 => "ip_nearest_1",
            2 => "ip_nearest_2",
            4 => "ip_nearest_4",
            8 => "ip_nearest_8",
            _ => "ip_nearest_16",
        },
        (Mode::Bilinear, d) => {
            return Err(Error::Type(format!(
                "resample:interpolate bilinear takes float32 or float64, got {d:?}"
            )));
        }
        (Mode::Bicubic, d) => {
            return Err(Error::Type(format!(
                "resample:interpolate bicubic takes float32, got {d:?}"
            )));
        }
    })
}

/// Refuses a `mode` the kernels have no `dtype` for, before any tensor is read.
pub fn check_dtype(mode: Mode, dtype: DType) -> Result<()> {
    interp_kernel(mode, dtype).map(|_| ())
}

fn launch(frame: (i32, u64), name: &str, total: u64, args: &mut [Arg]) -> Result<()> {
    let blocks = total.div_ceil(u64::from(BLOCK)).clamp(1, MAX_BLOCKS) as u32;
    Launch::new(&MODULE, frame.0, frame.1)?.run(name, (blocks, 1), BLOCK, args)
}

/// `out[p] = interpolate(x[p], (ho, wo), mode, align_corners)` for the `planes` device planes
/// `[h, w]` at `x` into `out` (`planes * [ho, wo]`).
#[allow(clippy::too_many_arguments)]
pub fn interpolate(
    frame: (i32, u64),
    (x, out): (u64, u64),
    mode: Mode,
    dtype: DType,
    planes: usize,
    [h, w]: [usize; 2],
    [ho, wo]: [usize; 2],
    align_corners: bool,
) -> Result<()> {
    let name = interp_kernel(mode, dtype)?;
    crate::kernels::interp::bilinear::check_sizes([h, w], [ho, wo])?;
    let total = (planes * ho * wo) as u64;
    if total == 0 {
        return Ok(());
    }
    let flag = match mode {
        Mode::Nearest => dtype == DType::F64,
        _ => align_corners,
    };
    let mut args = vec![Arg::P(x), Arg::P(out), u(h), u(w), u(ho), u(wo)];
    args.extend([Arg::U(u32::from(flag)), Arg::L(total)]);
    launch(frame, name, total, &mut args)
}

/// `out[n, c] = grid_sample(x[n, c], grid[n], "bilinear", padding, align_corners)` of float32
/// device tensors: `dims` `[N, C, H, W]` with `grid` `[N, *out, 2]`, or `[N, C, D, H, W]` with
/// `grid` `[N, *out, 3]` (trilinear).
pub fn grid_sample(
    frame: (i32, u64),
    (x, grid, out): (u64, u64, u64),
    dims: &[usize],
    out_points: usize,
    padding: Padding,
    align_corners: bool,
) -> Result<()> {
    let (name, spatial) = match dims.len() {
        4 => ("gs_2d_f32", &dims[2..]),
        5 => ("gs_3d_f32", &dims[2..]),
        k => {
            return Err(Error::Value(format!(
                "resample:grid_sample wants (N, C, H, W) or (N, C, D, H, W), got {k} dims"
            )));
        }
    };
    let total = (dims[0] * out_points) as u64;
    if total == 0 || dims[1] == 0 {
        return Ok(());
    }
    let mut args = vec![Arg::P(x), Arg::P(grid), Arg::P(out), u(dims[1])];
    args.extend(spatial.iter().map(|&n| u(n)));
    args.extend([
        Arg::L(out_points as u64),
        Arg::U(u32::from(align_corners)),
        Arg::U(u32::from(padding == Padding::Border)),
        Arg::L(total),
    ]);
    launch(frame, name, total, &mut args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_the_kernels_lack_raises_by_name_before_any_launch() {
        let e = interp_kernel(Mode::Bicubic, DType::F64)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("bicubic takes float32") && e.contains("F64"),
            "{e}"
        );
        let e = interp_kernel(Mode::Bilinear, DType::I16)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("bilinear takes float32 or float64") && e.contains("I16"),
            "{e}"
        );
        assert!(
            Mode::parse("area")
                .unwrap_err()
                .to_string()
                .contains("area")
        );
        let e = interpolate(
            (0, 0),
            (0, 0),
            Mode::Bilinear,
            DType::F32,
            1,
            [0, 4],
            [2, 2],
            false,
        );
        assert!(e.unwrap_err().to_string().contains("greater than 0"));
        let e = grid_sample((0, 0), (0, 0, 0), &[1, 1, 4], 4, Padding::Zeros, false);
        assert!(e.unwrap_err().to_string().contains("3 dims"));
    }

    #[test]
    fn nearest_moves_every_element_width_and_empty_outputs_launch_nothing() {
        for (d, k) in [
            (DType::Bool, "ip_nearest_1"),
            (DType::BF16, "ip_nearest_2"),
            (DType::I32, "ip_nearest_4"),
            (DType::C64, "ip_nearest_8"),
            (DType::C128, "ip_nearest_16"),
        ] {
            assert_eq!(interp_kernel(Mode::Nearest, d).unwrap(), k);
        }
        // No device is touched for an empty output, so these succeed without a GPU.
        interpolate(
            (0, 0),
            (0, 0),
            Mode::Bicubic,
            DType::F32,
            0,
            [3, 3],
            [2, 2],
            true,
        )
        .unwrap();
        grid_sample((0, 0), (0, 0, 0), &[0, 2, 3, 3], 4, Padding::Border, false).unwrap();
    }
}

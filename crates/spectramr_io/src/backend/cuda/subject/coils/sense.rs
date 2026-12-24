//! The SENSE combine of centred complex64 coil images on torch's stream: `combine.cu`'s
//! `cb_combine` with the FFT plane folded into its slice axis (`H = W = 1`, `D = pixels`), where its
//! centring shifts are the identity. Torch owns every buffer; nothing here synchronises.

use super::combine::FLOOR_THREADS;
use super::{MODULE, u};
use crate::backend::cuda::runtime::common::BLOCK;
use crate::backend::cuda::runtime::rt::{Arg, Launch};
use crate::core::error::{Error, Result};

/// `cb_combine`'s methods: the floored ratio and the plain adjoint.
const RATIO: u32 = 3;
const ADJOINT: u32 = 4;

/// `sum_c conj(S_c) x_c` of the `(pre, c, hw)` device images at `img` and maps at `maps` into
/// `(pre, hw)` at `out`. With `floor = (floors, frac)` it is divided by `sum_c |S_c|^2`, clamped
/// below at `frac` of each `hw` plane's peak; `floors` is a `pre`-long float32 workspace.
pub fn combine(
    (ordinal, stream): (i32, u64),
    (img, maps, out): (u64, u64, u64),
    (pre, c, hw): (usize, usize, usize),
    floor: Option<(u64, f64)>,
) -> Result<()> {
    if pre * hw == 0 {
        return Ok(());
    }
    let l = Launch::new(&MODULE, ordinal, stream)?;
    let grid = |n: usize| {
        u32::try_from(n)
            .map_err(|_| Error::Unsupported(format!("sense: {n} blocks exceed one launch")))
    };
    if let Some((floors, frac)) = floor {
        let mut a = [
            Arg::P(maps),
            Arg::U(0),
            Arg::P(floors),
            u(c),
            Arg::U(1),
            u(hw),
            Arg::U(1),
            Arg::U(1),
            Arg::F(frac as f32),
        ];
        l.run("cb_sense_floor", (grid(pre)?, 1), FLOOR_THREADS, &mut a)?;
    }
    let mut a = [
        Arg::P(img),
        Arg::P(out),
        Arg::U(if floor.is_some() { RATIO } else { ADJOINT }),
        Arg::U(0),
        Arg::P(maps),
        Arg::U(0),
        Arg::P(floor.map_or(0, |f| f.0)),
        u(hw),
        u(pre),
        u(c),
        Arg::U(1),
        Arg::U(1),
        u(hw),
        u(hw),
        Arg::F(1.0),
    ];
    let blocks = grid((pre * hw).div_ceil(BLOCK as usize))?;
    l.run("cb_combine", (blocks, 1), BLOCK, &mut a)
}

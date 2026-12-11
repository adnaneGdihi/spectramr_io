//! `PhaseShiftTransform`, `TemporalFlipTransform` and `FrameDropoutTransform` on the device: each
//! moves or zeroes whole frames (the channel axis), so one gather per element (`gm_frames`) over a
//! host table of source frames is bitwise the host's copy (`project/temporal.rs frames`). Draws
//! come from the item's stream key as the host's first draw of the op. A dropout that keeps no
//! frame needs the op's second draw, which one key cannot give, so that item is refused.

use super::common::{aligned, built, u};
use super::{Call, Dev};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::rng::Stream;
use crate::transforms::project::temporal::{FrameDropout, PhaseShift, TemporalFlip};

fn stream(call: &Call, k: usize) -> Result<Stream> {
    let seed = call.seeds.and_then(|s| s.get(k)).ok_or_else(|| {
        Error::Value(format!(
            "{} on the device needs each item's stream key",
            call.name
        ))
    })?;
    Ok(Stream::from_owner_seed(*seed))
}

/// Item `k`'s source frame per output frame (`-1`: zeros).
fn sources(call: &Call, k: usize) -> Result<Vec<i32>> {
    let n = call.shape[1];
    let same: Vec<i32> = (0..n as i32).collect();
    match call.name {
        "PhaseShiftTransform" => {
            let o = built::<PhaseShift>(call, k)?;
            if o.max_shift == 0 {
                return Ok(same);
            }
            let mut d = [0u64];
            stream(call, k)?.fill_below((2 * o.max_shift + 1) as u64, 0, &mut d)?;
            let mut shift = d[0] as i64 - o.max_shift;
            if shift == 0 && !o.include_zero {
                shift = 1;
            }
            Ok((0..n as i64)
                .map(|c| (c - shift).rem_euclid(n.max(1) as i64) as i32)
                .collect())
        }
        "TemporalFlipTransform" => {
            let o = built::<TemporalFlip>(call, k)?;
            let mut d = [0f64];
            stream(call, k)?.fill_uniform_f64(0, &mut d)?;
            Ok(if d[0] >= o.p {
                same
            } else {
                same.into_iter().rev().collect()
            })
        }
        _ => {
            let o = built::<FrameDropout>(call, k)?;
            if o.rate == 0.0 {
                return Ok(same);
            }
            let mut d = vec![0f64; n];
            stream(call, k)?.fill_uniform_f64(0, &mut d)?;
            if !d.iter().any(|&v| v >= o.rate) {
                return Err(Error::Unsupported(format!(
                    "FrameDropoutTransform kept no frame of item {k}; its fallback draw needs \
                     the op's second stream key"
                )));
            }
            Ok(d.iter()
                .zip(same)
                .map(|(&v, c)| if v >= o.rate { c } else { -1 })
                .collect())
        }
    }
}

pub(super) fn table_bytes(call: &Call) -> Result<usize> {
    Ok(aligned(4 * call.shape[0] * call.shape[1]))
}

pub(super) fn frames(dev: &Dev, call: &Call, (x, out): (u64, u64)) -> Result<()> {
    let mut src = Vec::with_capacity(call.shape[0] * call.shape[1]);
    for k in 0..call.shape[0] {
        src.extend(sources(call, k)?);
    }
    let t = dev.table(0, &src)?;
    let [_, c, nx, ny, nz] = call.shape;
    let n = dev.elems();
    let vox = (nx * ny * nz) as u64;
    let mut a = [
        Arg::P(x),
        Arg::P(out),
        Arg::P(t),
        u(c),
        Arg::L(vox),
        Arg::L(n as u64),
    ];
    dev.runc("gm_frames", n, &mut a)
}

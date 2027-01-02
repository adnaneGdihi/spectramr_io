//! Frame moves on the device: `FrameGather`, the call a chain makes for `PhaseShiftTransform`,
//! `TemporalFlipTransform` and `FrameDropoutTransform` with the host's own table of source frames
//! (`project/frame_moves.rs`), and the three stages by name from one stream key per item. Each
//! moves or zeroes whole frames (the channel axis) by one gather per element in any dtype by its
//! size (`gm_frames`), so the result is bitwise the host's copy. Called by name, a dropout that keeps
//! no frame needs the op's second draw, which one key cannot give, so that item is refused.

use super::common::{aligned, built, u};
use super::{Call, Dev};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::rng::Stream;
use crate::transforms::project::frame_moves::{gathered, masked, reversed, rolled};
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
    let same = || (0..n).map(Some).collect();
    let table = match call.name {
        "FrameGather" => {
            let t = gathered(&call.items[k])?;
            if t.len() != n || t.iter().flatten().any(|&f| f >= n) {
                return Err(Error::Index(format!(
                    "FrameGather takes one source per frame, each below {n}, got {t:?}"
                )));
            }
            t
        }
        "PhaseShiftTransform" => {
            let o = built::<PhaseShift>(call, k)?;
            if o.max_shift == 0 {
                same()
            } else {
                let mut d = [0u64];
                stream(call, k)?.fill_below((2 * o.max_shift + 1) as u64, 0, &mut d)?;
                rolled(n, o.shift(d[0]))
            }
        }
        "TemporalFlipTransform" => {
            let o = built::<TemporalFlip>(call, k)?;
            let mut d = [0f64];
            stream(call, k)?.fill_uniform_f64(0, &mut d)?;
            if d[0] < o.p { reversed(n) } else { same() }
        }
        _ => {
            let o = built::<FrameDropout>(call, k)?;
            let mut d = vec![0f64; n];
            if o.rate != 0.0 {
                stream(call, k)?.fill_uniform_f64(0, &mut d)?;
            }
            let keep = o.kept(&d);
            if !keep.contains(&true) {
                return Err(Error::Unsupported(format!(
                    "FrameDropoutTransform kept no frame of item {k}; its fallback draw needs \
                     the op's second stream key, so call it in a chain"
                )));
            }
            masked(&keep)
        }
    };
    Ok(table.iter().map(|f| f.map_or(-1, |f| f as i32)).collect())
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
    let mut a = [Arg::P(x), Arg::P(out), Arg::P(t), u(c), u(nx * ny * nz)];
    let kernel = match call.dtypes.0.size() {
        1 => "gm_frames_b1",
        2 => "gm_frames_b2",
        8 => "gm_frames_b8",
        16 => "gm_frames_b16",
        _ => "gm_frames",
    };
    dev.c
        .run(kernel, super::geom::grid(call)?, super::BLOCK, &mut a)
}

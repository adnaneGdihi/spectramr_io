//! The gradients of a whole sequence, or of a window of it, on a uniform raster.

use super::parse::Sequence;
use super::played::{axis_pieces, events, ps};
use crate::core::error::{Error, Result};

/// `[gx, gy, gz]` (Hz/m) at `start_s + i dt_s` for `i < n`; 0 outside the sequence. Where the
/// waveform jumps, the later value.
pub fn gradients(s: &Sequence, start_s: f64, dt_s: f64, n: usize) -> Result<Vec<[f64; 3]>> {
    let dt = ps(dt_s);
    if !(start_s.is_finite() && start_s >= 0.0 && dt_s.is_finite() && dt > 0) {
        return Err(Error::Value(format!(
            "start_s must be >= 0 and dt_s > 0, got {start_s} and {dt_s}"
        )));
    }
    let e = events(s)?;
    let start = ps(start_s);
    let mut out = vec![[0.0; 3]; n];
    for axis in 0..3 {
        for (t0, t1, g0, g1) in axis_pieces(&e, 0..s.blocks.len(), start, axis) {
            if t1 < 0 {
                continue;
            }
            // The samples from the piece's start to its end; the pieces come in time order.
            let from = t0.max(0).unsigned_abs().div_ceil(dt.unsigned_abs()) as usize;
            let past = (t1 / dt) as usize + 1;
            for (i, g) in out.iter_mut().enumerate().take(past).skip(from) {
                let t = i as i64 * dt - t0;
                g[axis] = g0 + (g1 - g0) * (t as f64 / (t1 - t0) as f64);
            }
        }
    }
    Ok(out)
}

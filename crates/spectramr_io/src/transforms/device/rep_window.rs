//! Where `RepetitionRegister`'s device estimate reads its volumes (`rep_estimate::take_window`):
//! the served window `p_window` `(B, N S_w, C, H, W)` when the batch carries one, else the
//! central `registration_window` slices cut from the stack. A window served as None (the source
//! found the shifts known) needs the memo, which a device call does not hold: the host's text.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::super::kernels::repetition::register::window as slices;
use super::super::super::sample::repetition::{WINDOW, key};
use super::{Call, Plan, batch, has, input, meta};

const STAGE: &str = "RepetitionRegister";

/// `[read (-1: the stack), slices per repetition in the source, first slice, window slices]`.
pub fn window(
    call: &Call,
    p: &str,
    (n, s, [c, h, w]): (usize, usize, [usize; 3]),
    dt: DType,
    plan: &mut Plan,
) -> Result<[f64; 4]> {
    let wk = key(p, WINDOW);
    if has(call, &wk) {
        let t = input(call, &wk)?;
        if t.dtype != dt {
            return Err(Error::Value(format!(
                "{wk:?} is held as {}, its group as {}",
                t.dtype.name(),
                dt.name()
            )));
        }
        let per = n * c * h * w;
        let len: usize = t.shape[1..].iter().product();
        let sw = len / per.max(1);
        if sw == 0 || sw * per != len {
            return Err(Error::Value(format!(
                "{STAGE}: the registration window holds {len} values, not N S_w C H W for N={n}, \
                 (C, H, W)={:?}",
                [c, h, w]
            )));
        }
        let r = plan.reads.len();
        plan.reads.push(wk.clone());
        plan.drops.push(wk);
        return Ok([r as f64, sw as f64, 0.0, sw as f64]);
    }
    if (0..batch(call)?).any(|b| matches!(meta(call, b, &wk), Some(Meta::None))) {
        return Err(Error::Runtime(format!(
            "{STAGE}: {wk:?} said the shifts were known, and the stage holds none"
        )));
    }
    let win = slices(s);
    Ok([-1.0, s as f64, win.start as f64, win.len() as f64])
}

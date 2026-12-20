//! The planned digital twin (`degrade::twin_plan::apply_plan`) on a device batch of complex64
//! `(B, C, H, W)` slices: the host's plan check, levels, schedule and context
//! (`twin_plan::planned`), run by the device chain (`twin::scheduled`). The `DigitalTwinDegradation`
//! stage calls it once per item, each at its own master seed.

use super::WsCtx;
use super::module::MODULE;
use super::twin::{DevSide, SideFired};
use super::{Buffers, Dev, Layout, Outcome, check_shape, layout, twin};
use crate::backend::cuda::runtime::rt::Launch;
use crate::core::error::Result;
use crate::degrade::inputs::InputShapes;
use crate::degrade::twin_plan::{TwinPlan, planned};
use crate::degrade::{Call, Draws, Inputs, Pool, Source};

fn call(shape: [usize; 4], master: i128) -> Call<'static> {
    Call {
        source: Source::Twin,
        name: "noise",
        shape,
        theta: 0.0,
        master_seed: Some(master),
        threads: 1,
        pool: Some(Pool::Call),
        chain: &[],
    }
}

/// A planned twin reads no inputs.
fn no_inputs(ordinal: i32) -> WsCtx<'static> {
    static NONE: std::sync::LazyLock<InputShapes> = std::sync::LazyLock::new(InputShapes::default);
    WsCtx {
        ordinal,
        inputs: &NONE,
    }
}

/// The workspace of one planned twin call of `shape` on `ordinal`.
pub fn twin_plan_workspace(shape: [usize; 4], ordinal: i32) -> Result<Layout> {
    let l = Launch::new(&MODULE, ordinal, 0)?;
    let e = twin::extra(&call(shape, 0), &[], &l, &no_inputs(ordinal))?;
    layout(&l, ordinal, shape, false, e)
}

/// `plan` on the complex64 batch `buffers.x` into `buffers.out` at `master`, enqueued on `stream`.
pub fn apply_twin_plan(
    shape: [usize; 4],
    plan: &TwinPlan,
    master: i128,
    (ordinal, stream): (i32, u64),
    buffers: Buffers,
) -> Result<()> {
    apply_twin_plan_side(
        shape,
        plan,
        master,
        (ordinal, stream),
        buffers,
        &DevSide::default(),
    )
    .map(|_| ())
}

/// [`apply_twin_plan`], writing the side outputs `side` asks for (each buffer's extent checked:
/// `4 B H W` bytes for the field and shift, `4 H` for the mask); returns which ones fired.
pub fn apply_twin_plan_side(
    shape: [usize; 4],
    plan: &TwinPlan,
    master: i128,
    (ordinal, stream): (i32, u64),
    buffers: Buffers,
    side: &DevSide,
) -> Result<SideFired> {
    check_shape(shape)?;
    let (draws, inputs) = (Draws::default(), Inputs::default());
    let (lv, sched, ctx) = planned(shape, plan, Some(master), 1, &draws, &inputs)?;
    let l = Launch::new(&MODULE, ordinal, stream)?;
    let e = twin::extra(&call(shape, master), &[], &l, &no_inputs(ordinal))?;
    let lay = layout(&l, ordinal, shape, false, e)?;
    if buffers.workspace.1 < lay.bytes {
        return Err(crate::core::error::Error::Value(format!(
            "workspace of {} bytes, the twin needs {}",
            buffers.workspace.1, lay.bytes
        )));
    }
    let dev = Dev {
        l,
        ordinal,
        shape,
        ws: buffers.workspace.0,
        lay,
        status: 0,
    };
    let [b, _, h, w] = shape;
    if (side.b0_hz == 0) != (side.pe == 0) {
        return Err(crate::core::error::Error::Value(
            "the B0 field and the PE shift side outputs are written together: pass both".into(),
        ));
    }
    for (p, bytes, what) in [
        (side.b0_hz, 4 * b * h * w, "b0 field"),
        (side.pe, 4 * b * h * w, "pe shift"),
        (side.mask, 4 * h, "undersampling mask"),
    ] {
        if p != 0 {
            dev.l.check_extent(p, bytes, what)?;
        }
    }
    let n = shape.iter().product::<usize>();
    let (outcome, fired) =
        twin::scheduled(&dev, &ctx, &lv, &sched, (buffers.x, buffers.out), side)?;
    if outcome == Outcome::Unchanged {
        dev.l.copy(buffers.out, buffers.x, 8 * n)?;
    }
    Ok(fired)
}

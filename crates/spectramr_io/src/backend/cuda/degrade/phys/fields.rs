//! The twin's field stages on the device: each [`Field`] the host plan builds
//! (`degrade::twin_steps`) run by its op's device body on the chain's complex buffers.

use crate::backend::cuda::degrade::WsCtx;
use crate::backend::cuda::runtime::rt::Launch;
use crate::core::error::Result;
use crate::degrade::Ctx;
use crate::degrade::twin_steps::Field;

use super::super::Call;
use super::{Dev, Io, Outcome, b0, chem, geo, magic};

/// The largest extra region any field stage takes at `call`'s shape (no stage reads options to
/// size it).
pub(in crate::backend::cuda::degrade) fn extra(
    call: &Call,
    l: &Launch,
    ws: &WsCtx,
) -> Result<usize> {
    let mut most = 0;
    for f in [
        geo::extra,
        geo::gnl_extra,
        magic::extra,
        b0::bias_extra,
        chem::extra,
    ] {
        most = most.max(f(call, &[], l, ws)?);
    }
    Ok(most)
}

/// Field stage `f` under its stage context `sub` on complex `(x, out)`; `keep_b0` receives the
/// applied B0 field and PE shift of a `b0_distortion` stage.
pub(in crate::backend::cuda::degrade) fn run(
    dev: &Dev,
    sub: &Ctx,
    f: &Field,
    (x, out): (u64, u64),
    keep_b0: Option<(u64, u64)>,
) -> Result<Outcome> {
    let io = Io {
        x,
        out,
        real: false,
    };
    match f {
        Field::B0Distortion(o) => geo::run_keeping(dev, sub, o, io, keep_b0),
        Field::GradientNonlinearity(o) => geo::gnl_with(dev, sub, o, io),
        Field::MagicAngle(o) => magic::run_with(dev, sub, o, io),
        Field::B1(s) => b0::b1(dev, sub, *s, io),
        Field::B0(o) => b0::run_with(dev, sub, o, io),
        Field::ChemicalShift(o) => chem::run_with(dev, sub, o, (x, out)),
    }
}

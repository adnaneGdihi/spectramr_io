//! The body of `RepetitionRegister` (`transforms::device::rep_shift`): the shift table uploaded,
//! then one ramp launch per moved key or group.

use super::{Buffers, Dev, SizeCtx, aligned};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::error::{Error, Result};
use crate::transforms::device::{Call, Plan, batch};

const BLOCK: u32 = 256;

pub(super) fn bytes(p: &Plan, _: &Call, _: &SizeCtx) -> Result<usize> {
    Ok(aligned(p.tables.len()))
}

pub(super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let b = u32::try_from(batch(call)?).map_err(|_| Error::Unsupported("batch size".into()))?;
    let v: Vec<usize> = p.params.iter().map(|&x| x as usize).collect();
    let bad = || Error::Value("malformed RepetitionRegister plan".into());
    let (ramp64, f64_, moves) = (
        *v.first().ok_or_else(bad)?,
        v.get(1) == Some(&1),
        *v.get(2).ok_or_else(bad)?,
    );
    if !p.tables.is_empty() {
        dev.l.upload(dev.at(0), &p.tables)?;
    }
    let tag = if f64_ { "rs_ramp_d" } else { "rs_ramp_f" };
    for m in 0..moves {
        let [read, out, slabs, slab, h, w, at] = v
            .get(3 + 7 * m..10 + 7 * m)
            .ok_or_else(bad)?
            .try_into()
            .map_err(|_| bad())?;
        let per = slabs * slab;
        let bx = u32::try_from(per.div_ceil(BLOCK as usize))
            .map_err(|_| Error::Unsupported(format!("{per} values per item")))?;
        let mut a = [
            Arg::P(bufs.inputs[read]),
            Arg::P(bufs.outputs[out]),
            Arg::P(dev.at(16 * at)),
            Arg::U(slabs as u32),
            Arg::L(slab as u64),
            Arg::U(h as u32),
            Arg::U(w as u32),
            Arg::U(ramp64 as u32),
        ];
        dev.l.run(tag, (bx, b), BLOCK, &mut a)?;
    }
    Ok(())
}

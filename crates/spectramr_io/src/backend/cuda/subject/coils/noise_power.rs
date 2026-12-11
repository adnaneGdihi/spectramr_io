//! The body of `AcquiredNoisePower` (`transforms::device::noise_power`): one block per item and
//! key, the coil sum of `|k|` in coil order and an exact integer count of the hit pixels.

use super::super::{Buffers, Dev, SizeCtx};
use super::{Coils, u};
use crate::backend::cuda::runtime::rt::Arg;
use crate::core::dtype::DType;
use crate::core::error::Result;
use crate::transforms::device::{Call, Plan, image5, input};

pub(in super::super) fn bytes(_: &Plan, _: &Call, _: &SizeCtx) -> Result<usize> {
    Ok(0)
}

pub(in super::super) fn run(dev: &Dev, p: &Plan, call: &Call, bufs: &Buffers) -> Result<()> {
    let g = Coils::new(dev)?;
    let k = p.params[0] as usize;
    for (j, key) in p.reads.iter().enumerate() {
        let x = input(call, key)?;
        let [b, c, h, w, _] = image5(call.name, key, x)?;
        let name = if x.dtype == DType::C64 {
            "np_power_c8"
        } else {
            "np_power_c16"
        };
        let mut a = [
            Arg::P(bufs.inputs[j]),
            Arg::P(bufs.outputs[0]),
            u(c),
            Arg::L((h * w) as u64),
            u(k),
            u(j),
        ];
        g.l.run(name, (b as u32, 1), 256, &mut a)?;
    }
    Ok(())
}

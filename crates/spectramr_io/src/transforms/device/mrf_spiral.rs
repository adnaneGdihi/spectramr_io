//! `MRFSpiralTrajectorySimulation` on the device: `input` `(B, C, H, W, D)` (its magnitude, as the
//! host's `.float()`) becomes `|A^H D A x| s` through the host's cached Toeplitz operator
//! (`project::mrf_spiral::SpiralWindow`, built once per image size on the shell's core): the
//! kernel's DFT is uploaded as the table, and the device runs the zero-padded DFT pair on cuFFT.
//! `target` is a copy of `input` when the batch has none. No draws.
//!
//! Tables: the kernel DFT `(2H, 2W)` complex64. Params: `[scale]`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::project::mrf_spiral::MrfSpiral;
use super::non_cartesian::{dims, res_of};
use super::{Call, Output, Plan, build_with, has, input, same_as};

const NAME: &str = "MRFSpiralTrajectorySimulation";

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: {NAME} status {code}")
}

pub fn describe(call: &Call) -> Result<Plan> {
    let [b, c, h, w, d] = dims(call)?;
    let st = build_with::<MrfSpiral>(call.items[0].clone(), res_of(call, 0))?;
    for k in 1..call.items.len() {
        let g = build_with::<MrfSpiral>(call.items[k].clone(), res_of(call, k))?;
        if !std::sync::Arc::ptr_eq(&g.windows, &st.windows) {
            return Err(Error::Unsupported(format!(
                "{NAME}: the items of one device call must share the stage's core"
            )));
        }
    }
    let win = st.windows.get(h, w, 1)?;
    let (khat, scale) = win.parts();
    let mut tables = Vec::with_capacity(8 * khat.len());
    for z in khat {
        tables.extend_from_slice(&z.re.to_ne_bytes());
        tables.extend_from_slice(&z.im.to_ne_bytes());
    }
    let x = input(call, "input")?;
    let mut outputs = vec![Output {
        key: "input".into(),
        shape: vec![b, c, h, w, d],
        dtype: DType::F32,
    }];
    let mut likes = Vec::new();
    if !has(call, "target") {
        outputs.push(same_as("target", x));
        likes.push(super::like("target", "input", ""));
    }
    Ok(Plan {
        reads: vec!["input".into()],
        outputs,
        tables,
        params: vec![f64::from(scale)],
        like: likes,
        ..Plan::default()
    })
}

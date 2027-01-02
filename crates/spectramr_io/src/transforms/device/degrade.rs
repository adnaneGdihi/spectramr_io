//! `Degrade` on the device: one image `(B, C, W, H, D)` per call, each item its own degradation
//! at the `theta` and `seed` the host drew for it. Options, checks and inputs are the host
//! stage's (`project::degrade`): `voxel_mm` from the item's affine, a map input from the host
//! copy the caller hands over, since a kernel plans from its values and nothing is read back from
//! the device. A map with no host copy raises by name. Status: `sim2rank`'s codes.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::sample::args::Args;
use super::super::project::degrade::{Degrade, TAG, degrade_pool};
use super::super::project::degrade_build::declared;
use super::super::stage::StageSpec;
use super::sim2rank::reason_of;
use super::{Call, Plan, default_select, input, same_as};

pub use super::sim2rank::REASONS;

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    reason_of(code, m.file_id, TAG, &format!("image {:?}", m.image))
        .unwrap_or_else(|| format!("{}: {TAG} status {code}", m.file_id))
}

/// The image's `(C, W, H, D)` and whether it is float32.
pub(crate) fn image_of(call: &Call) -> Result<([usize; 4], bool)> {
    let x = input(call, call.image)?;
    let [_, c, w, h, d] = x.shape[..] else {
        return Err(Error::Value(format!(
            "{TAG} reads a (C, W, H, D) image; image {:?} has shape {:?}",
            call.image,
            x.shape.get(1..)
        )));
    };
    match x.dtype {
        DType::C64 | DType::F32 => Ok(([c, w, h, d], x.dtype == DType::F32)),
        t => Err(Error::Type(format!(
            "{TAG} on the plane takes a complex64 or float32 image, not torch.{}",
            t.name()
        ))),
    }
}

pub fn describe(call: &Call) -> Result<Plan> {
    let (_, real) = image_of(call)?;
    let spec = &<Degrade as StageSpec>::SPEC;
    for o in call.items {
        let mut o = o.clone();
        default_select(&mut o, &spec.names());
        let st = declared(&Args::with_resources(spec, &o, &[])?)?;
        st.check_image(call.image, !real)?;
        degrade_pool(&st)?;
    }
    Ok(Plan {
        reads: vec![call.image.into()],
        outputs: vec![same_as(call.image, input(call, call.image)?)],
        status: true,
        ..Plan::default()
    })
}

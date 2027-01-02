//! `Degrade` on the device: one image `(B, C, W, H, D)` per call, each item its own degradation
//! at the `theta` and `seed` the host drew for it. Options, checks and inputs are the host
//! stage's (`project::degrade`): `voxel_mm` from the item's affine, a map input from the host
//! copy the caller hands over, since a kernel plans from its values and nothing is read back from
//! the device. A map with no host copy raises by name. Status: `sim2rank`'s codes.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::project::degrade::{Degrade, Job, TAG, Theta, degrade_pool};
use super::sim2rank::{NEGATIVE, OP_BASE, affine_spacing};
use super::{Call, Plan, build_with, input, same_as};

pub use super::sim2rank::REASONS;

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let (id, image) = (m.file_id, m.image);
    match code {
        NEGATIVE => format!(
            "{id}: {TAG}: image {image:?} has negative values, so it is not a magnitude image (a \
             signed normalization ran before this transform?); the degradation returns |x|."
        ),
        c if c > OP_BASE => format!(
            "{id}: {TAG}: inverse: the matrix is singular (op status {})",
            c - OP_BASE
        ),
        c => format!("{id}: {TAG} status {c}"),
    }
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

/// Each item's stage, with the draws it was given.
pub(crate) fn stages(call: &Call) -> Result<Vec<Degrade>> {
    let none = Vec::new();
    let one = |(k, o): (usize, &Vec<_>)| {
        build_with::<Degrade>(o.clone(), call.res.get(k).unwrap_or(&none))
    };
    call.items.iter().enumerate().map(one).collect()
}

/// The call of item `k`.
pub(crate) fn job(call: &Call, k: usize, st: &Degrade) -> Result<Job> {
    let (dims, _) = image_of(call)?;
    let (Theta::Given(theta), Some(seed)) = (&st.theta, &st.seed) else {
        return Err(Error::Value(format!(
            "{TAG}: a device call takes the theta and seed the host drew (ChainCursor)"
        )));
    };
    let held = st.image_arrays.as_deref().unwrap_or_default();
    if held.len() != st.images.len() {
        return Err(Error::Unsupported(format!(
            "{TAG}: {} plans from the values of {:?} on the host, and the device call has no host \
             copy of them; give them as arrays in inputs=...",
            st.axis,
            st.images.iter().map(|(_, i)| i).collect::<Vec<_>>()
        )));
    }
    let maps = st.images.iter().zip(held);
    let maps = maps
        .map(|(m, a)| st.map(m, a, dims, 1))
        .collect::<Result<_>>()?;
    let draw = (theta.get(call.image)?, seed.get(call.image)?);
    st.job(call.image, draw, affine_spacing(call, k, call.image)?, maps)
}

pub fn describe(call: &Call) -> Result<Plan> {
    let (_, real) = image_of(call)?;
    for st in stages(call)? {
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

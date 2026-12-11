//! The host `Subject`'s geometry reads (`spatial_shape`, `spacing`, `check_consistent_affine`)
//! over one item of a device batch of image dicts: the images are the entries carrying a host
//! `type`, in batch order, their affines the host copies. The error text is the host's own
//! (`sample::subject::consistent_values`).

use super::super::super::core::error::Result;
use super::super::super::sample::geometry::spacing as spacing_of;
use super::super::super::sample::subject::consistent_values;
use super::{Call, host_affine, image_kind, image5};

/// Item `k`'s images as `(key, [x, y, z], affine)`; an image without a host affine is left out.
#[allow(clippy::type_complexity)]
pub(super) fn images<'a>(
    call: &'a Call,
    k: usize,
) -> Result<Vec<(&'a str, [usize; 3], [[f64; 4]; 4])>> {
    let mut v = Vec::new();
    for (key, t) in call.inputs {
        if image_kind(call, k, key).is_none() {
            continue;
        }
        if let Some(a) = host_affine(call, k, key)? {
            let d = image5(call.name, key, t)?;
            v.push((key.as_str(), [d[2], d[3], d[4]], a));
        }
    }
    Ok(v)
}

fn check(call: &Call, k: usize, attr: &str) -> Result<()> {
    let v: Vec<(&str, Vec<f64>)> = images(call, k)?
        .into_iter()
        .map(|(n, s, a)| {
            let x: Vec<f64> = match attr {
                "spatial_shape" => s.iter().map(|&d| d as f64).collect(),
                "spacing" => spacing_of(&a).to_vec(),
                _ => a.iter().flatten().copied().collect(),
            };
            (n, x)
        })
        .collect();
    consistent_values(attr, &v)
}

/// `Subject::check_consistent_affine` then `spatial_shape` of item `k`.
pub fn affine_and_shape(call: &Call, k: usize) -> Result<()> {
    check(call, k, "affine").and(check(call, k, "spatial_shape"))
}

/// `Subject::spatial_shape` then `spacing` of item `k`, as `Resize` reads them.
pub fn shape_and_spacing(call: &Call, k: usize) -> Result<()> {
    check(call, k, "spatial_shape").and(check(call, k, "spacing"))
}

//! The pathologies of `super::late`. They follow those of `super::rows`, so a further disease keeps its draws.

use super::rows::Pathology;
use super::{before, extra_axial, focal, vascular};

const fn focal_row(
    name: &'static str,
    anatomy: &'static str,
    stages: &'static [&'static str],
    max_pixel_mm: f64,
    apply: fn(&mut super::Ctx) -> crate::core::error::Result<()>,
) -> Pathology {
    Pathology {
        name,
        anatomy,
        stages,
        max_pixel_mm,
        whole_organ: false,
        apply,
    }
}

pub(super) const MORE: [Pathology; 7] = [
    focal_row(
        "meningioma",
        "brain",
        &[],
        f64::INFINITY,
        extra_axial::meningioma,
    ),
    focal_row(
        "subdural_haematoma",
        "brain",
        &vascular::STAGES,
        f64::INFINITY,
        extra_axial::subdural,
    ),
    Pathology {
        whole_organ: true,
        ..focal_row("hydrocephalus", "brain", &[], f64::INFINITY, before::apply)
    },
    focal_row("abscess", "brain", &[], f64::INFINITY, focal::abscess),
    focal_row("metastases", "brain", &[], 2.0, focal::metastases),
    focal_row("cavernoma", "brain", &[], 2.0, focal::cavernoma),
    focal_row("epilepsy_sclerosis", "brain", &[], 2.0, focal::sclerosis),
];

//! The pathologies of `super::late`. They follow those of `super::rows`, so a further disease keeps its draws.

use super::rows::{Anatomy, Pathology};
use super::{
    before, extra_axial, focal, hip, hip_disease, joint_disease, neck_disease, relaxation,
    spine_disease, vascular,
};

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

pub(super) const MORE: [Pathology; 22] = [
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
    focal_row(
        "vertebral_fracture",
        "lumbar_spine",
        &[],
        2.0,
        spine_disease::fracture,
    ),
    focal_row(
        "vertebral_metastasis",
        "lumbar_spine",
        &[],
        2.0,
        spine_disease::metastasis,
    ),
    focal_row(
        "modic_change",
        "lumbar_spine",
        &spine_disease::MODIC_TYPES,
        2.0,
        spine_disease::modic,
    ),
    focal_row(
        "spinal_stenosis",
        "lumbar_spine",
        &[],
        1.5,
        spine_disease::stenosis,
    ),
    Pathology {
        whole_organ: true,
        ..focal_row("spondylolisthesis", "lumbar_spine", &[], 2.0, before::apply)
    },
    focal_row("thyroid_nodule", "neck", &[], 2.0, neck_disease::nodule),
    focal_row("lymph_node", "neck", &[], 2.0, neck_disease::nodes),
    focal_row("cord_lesion", "neck", &[], 1.6, neck_disease::cord),
    focal_row("avascular_necrosis", "hip", &[], 1.5, hip_disease::necrosis),
    focal_row("osteoarthritis", "hip", &[], 1.0, hip_disease::arthritis),
    focal_row("labral_tear", "hip", &[], 0.8, hip_disease::tear),
    focal_row("osteoarthritis", "knee", &[], 1.0, joint_disease::arthritis),
    focal_row("marrow_oedema", "knee", &[], 1.5, joint_disease::oedema),
    focal_row("effusion", "knee", &[], 1.5, joint_disease::effusion),
    focal_row("labral_tear", "shoulder", &[], 1.5, joint_disease::labrum),
];

/// Both hips in a coronal slice.
pub(super) const HIP: Anatomy = Anatomy {
    name: "hip",
    fields: (relaxation::FIELDS.0, relaxation::KNEE_FIELD),
    slice_mm: 3.0,
    z_limit: 60.0,
    adc_known: true,
    moves: (false, false),
    build: |d, s, r, _, _, _| Ok(hip::build(d, s, r)),
};

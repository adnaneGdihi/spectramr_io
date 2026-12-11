//! L9c's kernels (intensity, normalization, separable blur, flip) as their own NVRTC module on
//! the call's stream (`Dev::c`), so the stage module's table stays the earlier lanes'.

use super::{Needs, Run, affine, gauss, geom, intensity, ops, resample, rescale};
use crate::backend::cuda::runtime::rt::Module;

pub(super) static MODULE: Module = Module {
    name: "stage_c.cu",
    source: concat!(
        include_str!("../runtime/rng.cu"),
        include_str!("../runtime/select.cu"),
        include_str!("reduce.cu"),
        include_str!("intensity.cu"),
        include_str!("gauss.cu"),
        include_str!("geom.cu"),
        include_str!("elastic.cu"),
        include_str!("bspline.cu"),
        include_str!("affine.cu"),
        include_str!("resample.cu")
    ),
    kernels: &[
        "q_init",
        "rd_leaf",
        "rd_fold",
        "rd_mm_part",
        "rd_mm_fold",
        "rd_keys",
        "rd_stats",
        "in_noise",
        "in_gamma",
        "in_scale",
        "in_center",
        "in_prep_z",
        "in_prep_mm",
        "in_steps",
        "in_cut",
        "in_clip",
        "in_mag",
        "in_qscale",
        "in_div",
        "in_repair",
        "gs_pass",
        "gm_flip",
        "q_hist",
        "q_pick",
        "tf_min_part",
        "tf_min_fold",
        "af_lines",
        "af_sample",
        "bs_lift",
        "bs_line",
        "rs_lines",
        "rs_sample",
    ],
};

/// L9c's rows of the stage table: a `Random*` row takes its twin's recorded options, except
/// `RandomBrightness`, `RandomContrast` and `RandomFlip`, which draw from the item's stream key.
pub(super) const OPS: [(&str, Needs, Run); 20] = [
    ("Noise", Needs::Plain, intensity::noise),
    ("RandomNoise", Needs::Plain, intensity::noise),
    ("Gamma", Needs::Plain, intensity::gamma),
    ("RandomGamma", Needs::Plain, intensity::gamma),
    ("RandomBiasField", Needs::Plain, ops::bias),
    ("RandomGhosting", Needs::Spectrum, ops::ghosting),
    ("RandomSpike", Needs::Spectrum, ops::spike),
    ("RandomBrightness", Needs::Plain, intensity::scale),
    ("RandomContrast", Needs::Plain, intensity::scale),
    ("ZNormalization", Needs::Plain, intensity::znorm),
    ("RescaleIntensity", Needs::Plain, rescale::rescale),
    ("UnitRange", Needs::Plain, rescale::unit_range),
    (
        "ImageNormalizationTransform",
        Needs::Plain,
        rescale::image_norm,
    ),
    ("Blur", Needs::Plain, gauss::blur),
    ("RandomBlur", Needs::Plain, gauss::blur),
    ("Flip", Needs::Plain, geom::flip),
    ("RandomFlip", Needs::Plain, geom::flip),
    ("Affine", Needs::Plain, affine::affine),
    ("RandomAffine", Needs::Plain, affine::affine),
    ("RandomAnisotropy", Needs::Plain, resample::anisotropy),
];

//! The planted cases of the second replay family (`tests_replay`).

use super::super::super::core::meta::Meta;
use super::super::stage::Stage;
use super::b0_distortion::B0Distortion;
use super::lesion::SyntheticLesion;
use super::marker::SyntheticMarker;
use super::motion_blur::MotionBlur;
use super::resolution::ResolutionDegradation;
use super::tests_replay_cases::{Case, all, case, floats, real, sample, values};

/// The draws of the second family: B0 field or draws, motion direction, marker centres,
/// lesions, resolution indices.
pub(super) fn family_two() -> Vec<Case> {
    let b0 = || {
        Box::new(B0Distortion {
            max_displacement: 0.05,
            select: all(),
        }) as Box<dyn Stage>
    };
    let b0_subject = || real(&[1, 8, 6, 2]);
    let (noise, u) = (floats(&[2, 2], 0.3), Meta::Float(0.7));
    let mut with_u = case(
        "RandomB0Distortion",
        "noise",
        b0(),
        b0_subject,
        noise.clone(),
    );
    with_u.others = vec![("u", u.clone())];
    let mut with_noise = case("RandomB0Distortion", "u", b0(), b0_subject, u);
    with_noise.others = vec![("noise", noise)];
    let blur = MotionBlur {
        intensity: 0.5,
        kernel_size: 3,
        select: all(),
        instance: "0".into(),
    };
    let marker = SyntheticMarker {
        num_markers: 2,
        sigma_px: 1.0,
        amplitude: 0.5,
        seed: None,
        run_seed: Some(0),
    };
    let lesion = SyntheticLesion {
        shifts: [0.1, 0.2, 0.3],
        n_lesions: 2,
        radius_voxels: (1.0, 2.0),
        intensity_jitter: 0.1,
        keys: vec!["input".into()],
        require_tissue_params: false,
        seed: None,
        run_seed: Some(0),
    };
    let resolution = ResolutionDegradation {
        fractions: vec![0.5, 1.0],
        thicknesses: vec![],
        keys: vec!["input".into()],
        profiles: vec![],
        run_seed: Some(0),
    };
    let rows = [0.5, 0.25, 0.75, 1.5, 1.1, 0.0, 1.0, 0.5, 2.0, 0.9];
    let mut marker = case(
        "SyntheticMarkerTransform",
        "centres",
        Box::new(marker),
        || sample(&[1, 8, 6, 2]),
        values(&[2, 2], &[0.1, 0.9, 0.5, 0.25]),
    );
    marker.out = "marker";
    vec![
        case(
            "RandomB0Distortion",
            "field",
            b0(),
            b0_subject,
            floats(&[6, 8], 0.5),
        ),
        with_u,
        with_noise,
        case(
            "RandomMotionBlur",
            "direction",
            Box::new(blur),
            || real(&[1, 4, 4, 4]),
            values(&[3], &[0.0, 0.6, 0.8]),
        ),
        marker,
        case(
            "SyntheticLesionTransform",
            "lesions",
            Box::new(lesion),
            || sample(&[1, 6, 5, 4]),
            values(&[2, 5], &rows),
        ),
        case(
            "ResolutionDegradation",
            "indices",
            Box::new(resolution),
            || sample(&[1, 8, 6, 2]),
            Meta::List(vec![Meta::Int(0)]),
        ),
    ]
}

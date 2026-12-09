//! The planted cases of the third replay family (`tests_replay`).

use super::super::super::core::meta::Meta;
use super::super::super::degrade::{Source, TwinPlan};
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::super::stage::Stage;
use super::digital_twin::DigitalTwin;
use super::joint_rotation::JointRotation;
use super::sim2rank::Sim2Rank;
use super::tests_replay_cases::{Case, case, sample};
use num_complex::Complex;

const EYE: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn with_file(key: &str, a: Array<'static>) -> Subject<'static> {
    let img = Image::held(a, EYE, Kind::Scalar, Domain::Image).unwrap();
    Subject::new(vec![
        (key.into(), Entry::Image(img)),
        ("file_id".into(), Entry::Meta(Meta::Str("scan".into()))),
    ])
    .unwrap()
}

/// A complex `(1, 4, 8, 1)` input: PE is `H` (8 lines) for `pe_w = false`.
fn complex_input() -> Subject<'static> {
    let v: Vec<Complex<f32>> = (0..32)
        .map(|i| Complex::new(1.0 + (i % 5) as f32, (i % 3) as f32))
        .collect();
    with_file("input", Array::owned(&[1, 4, 8, 1], v).unwrap())
}

/// Float32 Re/Im k-space of one coil, `(2, 4, 4, 1)`.
fn kspace() -> Subject<'static> {
    let v: Vec<f32> = (0..32).map(|i| (i % 7) as f32 - 3.0).collect();
    with_file("kspace", Array::owned(&[2, 4, 4, 1], v).unwrap())
}

fn f32s(v: &[f64]) -> Meta {
    Meta::Floats {
        shape: vec![v.len()],
        values: v.to_vec(),
        f32: true,
    }
}

/// The draws of the third family: the joint rotation's element, the twin's master seed, and
/// Sim2Rank's `(θ, master)` and kernel draws.
pub(super) fn family_three() -> Vec<Case> {
    let rotation = || {
        Box::new(JointRotation {
            se2: true,
            max_shift_px: 1,
            seed: Some(1),
            run_seed: Some(3),
            include_keys: vec!["input".into()],
        }) as Box<dyn Stage>
    };
    let rotated = || sample(&[1, 6, 6, 1]);
    let mut shift = case(
        "JointKSpaceImageRotation",
        "shift",
        rotation(),
        rotated,
        Meta::List(vec![Meta::Int(1), Meta::Int(0)]),
    );
    shift.others = vec![("angle", Meta::Float(0.3))];
    let twin = DigitalTwin {
        pe_w: true,
        plan: TwinPlan {
            stages: vec![("noise".into(), 0.5)],
            levels: vec![],
        },
        run_seed: Some(3),
    };
    let mut twin = case(
        "DigitalTwinDegradation",
        "master_seed",
        Box::new(twin),
        kspace,
        Meta::Int(4321),
    );
    twin.out = "kspace";
    let s2r = || {
        Box::new(Sim2Rank {
            source: Source::Registry,
            axis: "cartesian_undersamp".into(),
            theta: (1.0, 1.0),
            pe_w: false,
            options: vec![],
            run_seed: Some(3),
            record: false,
        }) as Box<dyn Stage>
    };
    let (theta, master) = (Meta::Float(1.0), Meta::Int(77));
    let mut by_theta = case(
        "Sim2RankDegradationTransform",
        "theta",
        s2r(),
        complex_input,
        theta.clone(),
    );
    by_theta.others = vec![("master_seed", master.clone())];
    let mut by_master = case(
        "Sim2RankDegradationTransform",
        "master_seed",
        s2r(),
        complex_input,
        master.clone(),
    );
    by_master.others = vec![("theta", theta.clone())];
    let perm = Meta::Map(vec![(
        "perm".into(),
        f32s(&[6.0, 0.0, 2.0, 3.0, 4.0, 5.0, 1.0]),
    )]);
    let mut by_draws = case(
        "Sim2RankDegradationTransform",
        "draws",
        s2r(),
        complex_input,
        perm,
    );
    by_draws.others = vec![("theta", theta), ("master_seed", master)];
    vec![
        case(
            "JointKSpaceImageRotation",
            "angle",
            rotation(),
            rotated,
            Meta::Float(0.3),
        ),
        shift,
        twin,
        by_theta,
        by_master,
        by_draws,
    ]
}

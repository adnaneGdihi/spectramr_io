//! The planted cases of the fifth replay family (`tests_replay`).

use super::super::super::core::meta::Meta;
use super::super::super::masks::loader::Pattern as LinePattern;
use super::super::super::sample::Kind;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::Subject;
use super::loader_mask::LoaderMask;
use super::non_cartesian::{Acquisitions, Pattern};
use super::physics_mask::PhysicsMasking;
use super::tests_joint_rotation::{subject, values};
use super::tests_non_cartesian::{image, stage};
use super::tests_replay_cases::{Case, case};
use super::tests_replaying::array;
use std::sync::Arc;

/// Re/Im-interleaved k-space `(2, 8, 6, 1)`.
fn kspace() -> Subject<'static> {
    let v = values(2 * 8 * 6, 5);
    subject(vec![(
        "kspace",
        Array::owned(&[2, 8, 6, 1], v).unwrap(),
        Kind::Scalar,
    )])
}

/// The draws of the fifth family: the non-Cartesian samples' noise and the owner's line mask.
pub(super) fn family_five() -> Vec<Case> {
    // One coil and one slice of 16 x 12 on a radial trajectory: two fields of M samples each.
    let m = Acquisitions::new(Pattern::Radial, 1.0)
        .get(16, 12, 1)
        .unwrap()
        .plan
        .samples();
    let field = |s: f64| array((0..m).map(|i| ((i % 7) as f64 - 3.0) * s).collect(), true);
    let mask = (0..48).map(|i| f64::from(i % 3 == 0)).collect();
    vec![
        case(
            "NonCartesianSimulationTransform",
            "noise",
            Box::new(stage(Pattern::Radial, 1.0, true)),
            || image([1, 16, 12, 1]),
            Meta::Tuple(vec![field(0.01), field(-0.02)]),
        ),
        case(
            "PhysicsInformedMasking",
            "mask",
            Box::new(PhysicsMasking {
                mask: Arc::new(LoaderMask::new(2.0, 0.25, true, LinePattern::Uniform, 0)),
            }),
            kspace,
            array(mask, true),
        ),
    ]
}

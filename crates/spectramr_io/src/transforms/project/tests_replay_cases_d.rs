//! The planted cases of the fourth replay family (`tests_replay`).

use super::super::super::core::meta::Meta;
use super::super::super::masks::rep::Mode;
use super::super::super::masks::rep_draw::Pattern;
use super::operator_sim::Group;
use super::rep_masking::ComplementaryRepMasking;
use super::tests_operator_consistent::{op, subject};
use super::tests_qmap_ulf::{maps, ulf};
use super::tests_replay_cases::{Case, case, sample};
use super::tests_replaying::array;

fn ints(v: &[i64]) -> Meta {
    Meta::List(v.iter().map(|&i| Meta::Int(i)).collect())
}

/// `n` values in `[0, 1)` as a float32 array.
fn ramp(n: usize) -> Meta {
    array((0..n).map(|i| (i as f64 + 0.5) / n as f64).collect(), true)
}

/// The draws of the fourth family: the repetition masks' permutations, the operator's element and
/// noise, the ULF renders' normals and tones.
pub(super) fn family_four() -> Vec<Case> {
    // Eight supported lines at R = 2 with two ACS lines: M1 draws six, complementary draws none.
    let rep = ComplementaryRepMasking {
        acceleration: 2.0,
        center_fraction: 0.25,
        mode: Mode::Complementary,
        seed: 0,
        pattern: Pattern::Lines,
        pattern_name: "cartesian_1d".into(),
    };
    let draws = Meta::List(vec![Meta::Map(vec![
        ("perm1".into(), ints(&[5, 4, 3, 2, 1, 0])),
        ("perm2".into(), ints(&[])),
    ])]);
    let element = Meta::Tuple(vec![
        Meta::Str("flip_pe".into()),
        Meta::Tuple(vec![Meta::Int(0), Meta::Int(0)]),
    ]);
    // (D, PE, RO, C) = (1, 4, 4, 2) normals as float64 pairs.
    let w = (0..64)
        .map(|i| ((i % 9) as f64 - 4.0) / 4.0)
        .collect::<Vec<_>>();
    let noise = Meta::Map(vec![(
        "kspace".into(),
        Meta::Floats {
            shape: vec![32, 2],
            values: w,
            f32: false,
        },
    )]);
    let operator = || Box::new(op(vec![Group::FlipPe, Group::Shift], 2));
    let mut by_element = case(
        "OperatorConsistentAugmentation",
        "element",
        operator(),
        || subject([2, 4, 4, 1]),
        element.clone(),
    );
    by_element.others = vec![("noise", noise.clone())];
    by_element.out = "kspace";
    let mut by_noise = case(
        "OperatorConsistentAugmentation",
        "noise",
        operator(),
        || subject([2, 4, 4, 1]),
        noise,
    );
    by_noise.others = vec![("element", element)];
    by_noise.out = "kspace";
    // Two renders of (C, X, Y, Z) = (1, 4, 4, 1): 16 normals each and Z (X + C) J = 15 tones.
    let render = || Meta::Tuple(vec![ramp(16), ramp(16), ramp(15)]);
    vec![
        case(
            "ComplementaryRepMasking",
            "draws",
            Box::new(rep),
            || sample(&[1, 4, 8, 1]),
            draws,
        ),
        by_element,
        by_noise,
        case(
            "SimulateULFFromQMaps",
            "draws",
            Box::new(ulf()),
            || maps([1, 4, 4, 1]),
            Meta::List(vec![render(), render()]),
        ),
    ]
}

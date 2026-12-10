//! The head stages of `m4raw_group`, by member.
//!
//! - `merged` serves its `n_reps` repetitions stacked along the first axis of `kspace`; the NEX
//!   merge is its head.
//! - `repetitions`: both routes serve their repetitions as private groups (`sample::repetition`;
//!   the cross route one per side, `SIDES`, the single route `SINGLE`); the heads register them
//!   onto their inputs, compute the targets (the single route's under public names, with its
//!   extras and stack), assemble the pair and lay the k-space out, in that order. Under
//!   `coil_processing_mode: rss` the k-space stays complex and the coil combine with the input's
//!   reference coils is the last head (a combined, real item passes it).
//! - The triplets serve each contrast's k-space privately: for `repetitions_x_contrasts` the noise
//!   power of the targets as acquired, then the moves; the noise-unit RSS, the concatenation into
//!   `input` (and `target`), then, for `contrasts`, the views.

use super::heads::{Fixed, Head};
use super::specs_m4raw::{
    COIL_SPLIT, CONTRASTS, GROUPS, NEX_ROOT, PAIR_COMBINE, REP_INPUTS, REP_SHIFTS, REP_TARGETS,
    SIDES, SIGMA_ROOT, SINGLE, VIEW_PAIR,
};

/// The k-space keys of the `repetitions` member, laid out as float unless the coil head combines.
const LAID_OUT: [&str; 8] = [
    "input",
    "target",
    "kspace_source",
    "kspace_reps",
    "input_alt",
    "heldout_a",
    "heldout_b",
    "target_alt",
];

const REP_KEYS: [&str; 6] = [
    REP_INPUTS[0],
    REP_INPUTS[1],
    REP_INPUTS[2],
    REP_TARGETS[0],
    REP_TARGETS[1],
    REP_TARGETS[2],
];

/// The triplets' coil head: the noise-unit RSS of `$keys`, divided in the held precision.
macro_rules! noise_unit {
    ($keys:expr, $divisors:expr, $member:literal) => {
        Head {
            stage: "CoilCombineTransform",
            options: &[("precision_mode", "precision"), ("compute", "compute")],
            fixed: &[
                ("method", Fixed::Text("rss_image")),
                ("keys", Fixed::Texts(&$keys)),
                ("divisors", Fixed::Texts(&$divisors)),
                ("served", Fixed::Text("kspace")),
                ("real_input", Fixed::Text("odd_channels_are_magnitudes")),
                ("pairing", Fixed::Text("slice_interleave")),
                ("mount", Fixed::Text("head")),
                ("precision", Fixed::Text("plan")),
            ],
            per_arm: &[],
            member: Some($member),
        }
    };
}

/// A head of the `repetitions` member with no per-arm option.
macro_rules! rep_head {
    ($stage:literal, $options:expr, $fixed:expr) => {
        Head {
            stage: $stage,
            options: $options,
            fixed: $fixed,
            per_arm: &[],
            member: Some("repetitions"),
        }
    };
}

pub const M4RAW_GROUP_HEADS: &[Head] = &[
    Head {
        stage: "RepetitionAverage",
        options: &[],
        fixed: &[
            ("mode", Fixed::Text("phase_aligned")),
            ("key", Fixed::Text("kspace")),
            ("count", Fixed::Text("n_reps")),
        ],
        per_arm: &[],
        member: Some("merged"),
    },
    rep_head!(
        "RepetitionRegister",
        &[
            ("source", "nex_shifts"),
            ("registration", "nex_registration")
        ],
        &[
            ("mode", Fixed::Text("onto_input_kspace")),
            ("groups", Fixed::Texts(&GROUPS)),
        ]
    ),
    rep_head!(
        "RepetitionTarget",
        &[
            ("target_mode", "target_mode"),
            ("alt", "emit_alternate_input"),
            ("heldout", "emit_heldout_repetitions"),
            ("target_alt", "emit_target_alt"),
        ],
        &[
            ("groups", Fixed::Texts(&GROUPS)),
            ("public", Fixed::Text(SINGLE)),
            ("combine", Fixed::Text(PAIR_COMBINE)),
        ]
    ),
    rep_head!(
        "FederatedPair",
        &[
            ("layout", "source_layout"),
            ("stacked_combine", "stacked_combine")
        ],
        &[
            ("sides", Fixed::Texts(&SIDES)),
            ("combine", Fixed::Text(PAIR_COMBINE)),
            ("split", Fixed::Text(COIL_SPLIT)),
        ]
    ),
    rep_head!(
        "RepetitionLayout",
        &[("precision_mode", "precision"), ("compute", "compute")],
        &[
            ("keys", Fixed::Texts(&LAID_OUT)),
            ("combine", Fixed::Text(PAIR_COMBINE)),
        ]
    ),
    rep_head!(
        "CoilCombineTransform",
        &[
            ("precision_mode", "precision"),
            ("compute", "compute"),
            ("phase_encode_axis", "phase_encode_axis"),
        ],
        &[
            ("method", Fixed::Text("phase_reference_rss")),
            ("reference", Fixed::Text("input")),
            ("split_key", Fixed::Text(COIL_SPLIT)),
            ("self_referenced", Fixed::Texts(&["kspace_source"])),
            (
                "keys",
                Fixed::Texts(&[
                    "input",
                    "target",
                    "kspace_reps",
                    "input_alt",
                    "heldout_a",
                    "heldout_b",
                    "target_alt",
                ]),
            ),
            ("served", Fixed::Text("kspace")),
            ("real_input", Fixed::Text("odd_channels_are_magnitudes")),
            ("pairing", Fixed::Text("slice_interleave")),
            ("mount", Fixed::Text("head")),
            ("precision", Fixed::Text("plan")),
        ]
    ),
    noise_unit!(CONTRASTS, [SIGMA_ROOT, NEX_ROOT], "contrasts"),
    Head {
        stage: "ConcatRole",
        options: &[],
        // `target` is its own copy of `input`, as the owner's `x.clone()`: no write reaches both.
        fixed: &[(
            "groups",
            Fixed::Groups(&[
                (&CONTRASTS as &[&str], "input"),
                (&["input"] as &[&str], "target"),
            ]),
        )],
        per_arm: &[],
        member: Some("contrasts"),
    },
    Head {
        stage: "ContrastViews",
        options: &[],
        fixed: &[
            ("key", Fixed::Text("input")),
            ("pair", Fixed::Text(VIEW_PAIR)),
            ("into", Fixed::Texts(&["view_a", "view_b"])),
        ],
        per_arm: &[],
        member: Some("contrasts"),
    },
    Head {
        stage: "AcquiredNoisePower",
        options: &[],
        fixed: &[
            ("keys", Fixed::Texts(&REP_TARGETS)),
            ("into", Fixed::Text("noise_power")),
        ],
        per_arm: &[],
        member: Some("repetitions_x_contrasts"),
    },
    Head {
        stage: "RepetitionRegister",
        options: &[],
        fixed: &[
            ("mode", Fixed::Text("per_key_image")),
            ("source", Fixed::Text("store")),
            ("keys", Fixed::Texts(&REP_KEYS)),
            ("shifts", Fixed::Text(REP_SHIFTS)),
        ],
        per_arm: &[],
        member: Some("repetitions_x_contrasts"),
    },
    noise_unit!(REP_KEYS, [SIGMA_ROOT], "repetitions_x_contrasts"),
    Head {
        stage: "ConcatRole",
        options: &[],
        fixed: &[(
            "groups",
            Fixed::Groups(&[
                (&REP_INPUTS as &[&str], "input"),
                (&REP_TARGETS as &[&str], "target"),
            ]),
        )],
        per_arm: &[],
        member: Some("repetitions_x_contrasts"),
    },
];

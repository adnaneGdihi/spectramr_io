//! The options of `m4raw_group`: `group` picks the member (`kinds::M4RAW_GROUP`), and each other
//! option is read by the members that list it. `Ty::Any` marks a value `Args` has no type for
//! (floats, int lists), which `Options` checks at the read.

use super::super::sample::args::{Opt, Spec, Ty};
use super::heads::{Fixed, Head};
use super::options::{COMPUTE, MAYBE_INT, PRECISION, opt, req};

pub const M4RAW_GROUP_OPTIONS: &[Opt] = &[
    req("group", Ty::Text),
    opt("substitute_unreadable_groups", Ty::Bool),
    opt("vendor_ids", Ty::Bool),
    opt("use_repetitions", Ty::Bool),
    opt("target_mode", Ty::Text),
    opt("nex_target_exclude_input", Ty::Bool),
    opt("nex_fallback", Ty::Text),
    opt("coil_processing_mode", Ty::Text),
    opt("emit_alternate_input", Ty::Bool),
    opt("emit_heldout_repetitions", Ty::Bool),
    opt("emit_target_alt", Ty::Bool),
    opt("repetition_stack", Ty::Bool),
    opt("nex_registration", Ty::Text),
    opt("nex_shifts", Ty::Text),
    opt("coil_maps", Ty::Bool),
    opt("phase_encode_axis", MAYBE_INT),
    opt("input_repetition", Ty::Text),
    opt("pair_seed", MAYBE_INT),
    opt("source_layout", Ty::Text),
    opt("stacked_combine", Ty::Text),
    opt("views", Ty::Text),
    opt("contrast_ids", Ty::Any),
    opt("pairs", Ty::Text),
    PRECISION,
    COMPUTE,
];

pub const M4RAW_GROUP: Spec = Spec {
    name: "m4raw_group",
    options: M4RAW_GROUP_OPTIONS,
};

/// The private stamp the cross-contrast `stacked` layout serves: the source's coil count, read and
/// removed by the coil head.
pub const COIL_SPLIT: &str = "_coil_split";

/// The triplet's private keys: each contrast's k-space `(C_j, H, W, 1)`, then its noise-unit RSS.
pub const CONTRASTS: [&str; 3] = ["_contrast_0", "_contrast_1", "_contrast_2"];
/// The repetition triplet's: the input and the target repetition of each contrast.
pub const REP_INPUTS: [&str; 3] = ["_input_0", "_input_1", "_input_2"];
pub const REP_TARGETS: [&str; 3] = ["_target_0", "_target_1", "_target_2"];
const REP_KEYS: [&str; 6] = [
    REP_INPUTS[0],
    REP_INPUTS[1],
    REP_INPUTS[2],
    REP_TARGETS[0],
    REP_TARGETS[1],
    REP_TARGETS[2],
];
/// Private float stamps, one value per key of the coil head: `sqrt(sigma2)` and `sqrt(nex)`.
pub const SIGMA_ROOT: &str = "_sigma_root";
pub const NEX_ROOT: &str = "_nex_root";
/// The repetition triplet's in-plane moves, one `(dy, dx)` per key of `REP_KEYS`.
pub const REP_SHIFTS: &str = "_rep_shifts";
/// The triplet's drawn or fixed pair of contrasts, two private ints.
pub const VIEW_PAIR: &str = "_view_pair";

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

/// The `merged` member serves its `n_reps` repetitions stacked along the first axis of `kspace`;
/// the NEX merge is the first head. Under `coil_processing_mode: rss` the `repetitions` member
/// serves its k-space uncombined and complex; the coil combine with the input's reference coils is
/// the second (a combined, real item passes it), with the phase-encode support before it. The
/// triplets serve each contrast's k-space privately: for `repetitions_x_contrasts` the noise power
/// of the targets as acquired, then the moves; the noise-unit RSS, the concatenation into `input`
/// (and `target`), then, for `contrasts`, the views.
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
    Head {
        stage: "CoilCombineTransform",
        options: &[
            ("precision_mode", "precision"),
            ("compute", "compute"),
            ("phase_encode_axis", "phase_encode_axis"),
        ],
        fixed: &[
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
        ],
        per_arm: &[],
        member: Some("repetitions"),
    },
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

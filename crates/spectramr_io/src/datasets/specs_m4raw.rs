//! The options of `m4raw_group`: `group` picks the member (`m4raw_group::kind::M4RAW_GROUP`), and
//! each other option is read by the members that list it. `Ty::Any` marks a value `Args` has no
//! type for (floats, int lists), which `Options` checks at the read.

use super::super::sample::args::{Opt, Spec, Ty};
use super::options::{COMPUTE, MAYBE_INT, PRECISION, opt, req};
pub use super::specs_m4raw_heads::M4RAW_GROUP_HEADS;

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
/// The cross-contrast route's repetition groups (`sample::repetition`): the source side, then the
/// target side.
pub const SIDES: [&str; 2] = ["_source", "_target"];
/// The single route's repetition group, which `RepetitionTarget` serves under public names.
pub const SINGLE: &str = "_rep";
/// Every repetition group of the `repetitions` member: the cross route's sides, then the single's.
pub const GROUPS: [&str; 3] = [SIDES[0], SIDES[1], SINGLE];
/// The `repetitions` member's private bool: whether the coil head combines the served k-space
/// (`rss` on coil volumes), read by `RepetitionTarget` and `FederatedPair`, removed by
/// `RepetitionLayout`.
pub const PAIR_COMBINE: &str = "_pair_combine";

/// The triplet's private keys: each contrast's k-space `(C_j, H, W, 1)`, then its noise-unit RSS.
pub const CONTRASTS: [&str; 3] = ["_contrast_0", "_contrast_1", "_contrast_2"];
/// The repetition triplet's: the input and the target repetition of each contrast.
pub const REP_INPUTS: [&str; 3] = ["_input_0", "_input_1", "_input_2"];
pub const REP_TARGETS: [&str; 3] = ["_target_0", "_target_1", "_target_2"];
/// Private float stamps, one value per key of the coil head: `sqrt(sigma2)` and `sqrt(nex)`.
pub const SIGMA_ROOT: &str = "_sigma_root";
pub const NEX_ROOT: &str = "_nex_root";
/// The repetition triplet's in-plane moves, one `(dy, dx)` per input then target key.
pub const REP_SHIFTS: &str = "_rep_shifts";
/// The triplet's drawn or fixed pair of contrasts, two private ints.
pub const VIEW_PAIR: &str = "_view_pair";

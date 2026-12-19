//! The member table of `m4raw_group`: per member the `group` value, its constructor and the options
//! it reads as `(name, required)`, in its old source's order. One list makes both the kind's
//! `By` (what `sources` checks and lists) and the constructor `M4RawGroup::parse` looks up, so the
//! two cannot disagree.

use super::super::kinds::{By, Member as Row, PC, build};
use super::{M4RawGroup, Make};

const REPETITIONS: &[(&str, bool)] = &[
    ("substitute_unreadable_groups", false),
    ("vendor_ids", false),
    ("use_repetitions", true),
    ("target_mode", true),
    ("nex_target_exclude_input", true),
    ("nex_fallback", true),
    ("coil_processing_mode", true),
    ("emit_alternate_input", true),
    ("emit_heldout_repetitions", true),
    ("emit_target_alt", true),
    ("repetition_stack", true),
    ("nex_registration", false),
    ("nex_shifts", false),
    ("coil_maps", false),
    ("phase_encode_axis", false),
    ("input_repetition", false),
    ("pair_seed", false),
    ("source_layout", false),
    ("stacked_combine", false),
    ("precision", true),
    ("compute", true),
];

const CONTRASTS: &[(&str, bool)] = &[
    ("views", true),
    ("contrast_ids", false),
    ("precision", true),
    ("compute", true),
];

const REP_CONTRASTS: &[(&str, bool)] = &[("pairs", true), ("precision", true), ("compute", true)];

macro_rules! members {
    ( $( $value:literal => $make:path, $options:expr, $planned:expr; )* ) => {
        pub static M4RAW_GROUP: By = By {
            option: "group",
            members: &[ $( Row {
                value: $value,
                build: build::<M4RawGroup>,
                options: $options,
                planned: $planned,
            }, )* ],
        };

        /// The constructor of the member `value` names, from the rows `M4RAW_GROUP` lists.
        pub fn make(value: &str) -> Option<Make> {
            let rows: &[(&str, Make)] = &[ $( ($value, $make), )* ];
            rows.iter().find(|(v, _)| *v == value).map(|(_, m)| *m)
        }
    };
}

members! {
    "repetitions" => super::make_repetitions, REPETITIONS, Some(&super::super::planned::M4RAW);
    "contrasts" => super::make_contrasts, CONTRASTS, None;
    "repetitions_x_contrasts" => super::make_rep_contrasts, REP_CONTRASTS, None;
    "merged" => super::make_merged, PC, None;
}

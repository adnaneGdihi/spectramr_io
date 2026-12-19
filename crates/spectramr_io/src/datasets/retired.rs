//! The old source names a kind absorbed (step C9), refused by name: each names the kind and the
//! value of the kind's picking option that builds what the old name built. Nothing folds an old
//! name onto its kind; `sources::table_fault` checks every row against the kinds it names.

use super::super::core::error::Error;

/// An old source name, and the kind, option and value that replace it.
pub struct Retired {
    pub name: &'static str,
    pub kind: &'static str,
    pub option: &'static str,
    pub value: &'static str,
}

macro_rules! retired {
    ( $( $name:literal => $kind:literal, $option:literal = $value:literal; )* ) => {
        pub static RETIRED: &[Retired] = &[
            $( Retired { name: $name, kind: $kind, option: $option, value: $value }, )*
        ];
    };
}

retired! {
    "universal_nifti" => "volume", "layout" = "universal";
    "bids_paired" => "volume", "layout" = "images";
    "field_ref" => "volume", "layout" = "images";
    "oracle_bssfp" => "volume", "layout" = "bssfp";
    "contrast_aware_paired" => "volume", "layout" = "contrast";
    "fmri_bold_series" => "volume", "layout" = "series";
    "quantitative" => "volume", "layout" = "maps";
    "cine" => "volume", "layout" = "frames";
    "fmri_volume" => "volume", "layout" = "fmri";
    "unpaired_domain" => "volume", "layout" = "unpaired";
    "m4raw_repetition" => "m4raw_group", "group" = "repetitions";
    "m4raw_triplet" => "m4raw_group", "group" = "contrasts";
    "m4raw_repetition_triplet" => "m4raw_group", "group" = "repetitions_x_contrasts";
    "kspace_volume" => "m4raw_group", "group" = "merged";
}

/// The refusal of `name` when it is a retired source name.
pub fn refusal(name: &str) -> Option<Error> {
    let r = RETIRED.iter().find(|r| r.name == name)?;
    Some(Error::Value(format!(
        "dataset family {name:?} was retired; use kind {:?} with {}={:?}",
        r.kind, r.option, r.value
    )))
}

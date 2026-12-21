//! The one description of the `dataset` and `layout` blocks: every key, its kind, in the order
//! the writer emits. The strict reader, the writer and the profile defaults all read this table.

use super::vocab::*;

pub enum Kind {
    Str,
    OptStr,
    OptUInt,
    OptNum,
    Bool,
    UInt,
    StrList,
    NumList,
    Choice(&'static Vocab),
    OptChoice(&'static Vocab),
    ChoiceList(&'static Vocab),
    Obj(&'static [Field]),
    /// The key may be absent; present, its value is checked as the inner kind.
    Maybe(&'static Kind),
}

pub struct Field {
    pub key: &'static str,
    pub kind: Kind,
}

const fn f(key: &'static str, kind: Kind) -> Field {
    Field { key, kind }
}

const SOURCE: &[Field] = &[
    f("origin", Kind::OptStr),
    f("url", Kind::OptStr),
    f("doi", Kind::OptStr),
    f("license", Kind::OptStr),
    f("citation", Kind::OptStr),
    f("retrieved_utc", Kind::OptStr),
    f("access_tier", Kind::OptStr),
];
const ACQUISITION: &[Field] = &[
    f("field_strength_t", Kind::NumList),
    f("sequences", Kind::StrList),
    f("dimensionality", Kind::OptChoice(&DIMENSIONALITY)),
    f("n_coils", Kind::OptUInt),
    f("matrix", Kind::NumList),
    f("resolution_mm", Kind::NumList),
    f("trajectory", Kind::OptChoice(&TRAJECTORY)),
    f("vendors", Kind::StrList),
    f("sites", Kind::StrList),
];
const CONTRASTS: &[Field] = &[f("count", Kind::OptUInt), f("names", Kind::StrList)];
const PAIRING_FIELDS: &[Field] = &[
    f("kind", Kind::Choice(&PAIRING)),
    f("input_contrasts", Kind::StrList),
    f("target_contrasts", Kind::StrList),
    f("status_values", Kind::StrList),
    f("target_reuse", Kind::Bool),
];
const REQUIREMENTS: &[Field] = &[
    f("readers", Kind::StrList),
    f("optional_dependencies", Kind::StrList),
    f("needs_sensitivity_maps", Kind::Bool),
    f("needs_extraction", Kind::Bool),
    f("min_crate_version", Kind::OptStr),
    f("approx_disk_gb", Kind::OptNum),
    f("notes", Kind::OptStr),
];
const COUNTS: &[Field] = &[
    f("records", Kind::OptUInt),
    f("subjects", Kind::OptUInt),
    f("sessions", Kind::OptUInt),
    f("sites", Kind::OptUInt),
    f("slices", Kind::OptUInt),
];
const SPLITS: &[Field] = &[
    f("declared_hints", Kind::StrList),
    f("native_split", Kind::Bool),
];

pub const DATASET: &[Field] = &[
    f("name", Kind::Str),
    f("kind", Kind::Str),
    f("description", Kind::OptStr),
    f("source", Kind::Obj(SOURCE)),
    f("domain", Kind::OptStr),
    f("standards", Kind::ChoiceList(&STANDARDS)),
    f("data_kinds", Kind::ChoiceList(&DATA_KINDS)),
    f("representation", Kind::Choice(&REPRESENTATION)),
    f("acquisition", Kind::Obj(ACQUISITION)),
    f("contrasts", Kind::Obj(CONTRASTS)),
    f("pairing", Kind::Obj(PAIRING_FIELDS)),
    f("requirements", Kind::Obj(REQUIREMENTS)),
    f("counts", Kind::Obj(COUNTS)),
    f("splits", Kind::Obj(SPLITS)),
];

const FILES: &[Field] = &[
    f("extension_set", Kind::StrList),
    f("compression", Kind::OptStr),
    f("chunking", Kind::OptStr),
    f("byte_order", Kind::OptChoice(&BYTE_ORDER)),
];
const ARRAY: &[Field] = &[
    f("dataset_key", Kind::OptStr),
    f("axes_order", Kind::OptStr),
    f("dtype", Kind::OptStr),
    f("complex_layout", Kind::OptChoice(&COMPLEX_LAYOUT)),
    f("kspace_shape", Kind::NumList),
    f("image_shape", Kind::NumList),
];

/// A filter that cut the record table of a `from_files` manifest, and the scan it was cut from.
const FILTER: &[Field] = &[
    f("name", Kind::Choice(&FILTER_NAME)),
    f("min_reps", Kind::UInt),
    f("group_key", Kind::StrList),
    f("scan_tree_digest", Kind::Str),
    f("scan_records_digest", Kind::Str),
    f("records_scanned", Kind::UInt),
    f("records_kept", Kind::UInt),
    f("groups_dropped", Kind::StrList),
];

pub const GENERATED: &[Field] = &[
    f("tool", Kind::Str),
    f("crate_version", Kind::Str),
    f("created_utc", Kind::Str),
    f("builder", Kind::Choice(&BUILDER)),
    f("tree_digest", Kind::Str),
    f("exclude_dirs", Kind::StrList),
    f("records_digest", Kind::Str),
    f("digest_algorithm", Kind::Str),
    f("filter", Kind::Maybe(&Kind::Obj(FILTER))),
];

pub const LAYOUT: &[Field] = &[
    f("container", Kind::Choice(&CONTAINER)),
    f("path_template", Kind::OptStr),
    f("files", Kind::Obj(FILES)),
    f("array", Kind::Obj(ARRAY)),
];

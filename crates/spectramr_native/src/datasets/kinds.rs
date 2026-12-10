//! Source kinds that serve several of the old sources (step C9): `volume` (the six NIfTI owners,
//! already one reader, and the quantitative maps, M9b) and `m4raw_group` (the four M4Raw routes). A kind has one `Spec`, the union
//! of its members' options plus the option that picks the member (`By::option`); each `Member`
//! lists the options it reads, in its old source's order, and which of them it requires. An old
//! source name is an `Alias`: the kind's options under the old name, the member fixed, and the old
//! planned refusals, so the old name builds the same family with the same refusal texts.
//!
//! A call under a kind or an alias is checked in the old order: an option the member does not
//! read, then (through `Args`) a repeated, mistyped or missing kind option, then a missing member
//! option. `kind_fault` names a kind or alias the table cannot serve.

use super::super::core::error::{Error, Result};
use super::super::core::refusal::Refusal;
use super::super::sample::Meta;
use super::super::sample::args::{Spec, Ty, unknown_option};
use super::family::{Family, Planned};
use super::options::{Options, value};
use super::specs_files::VOLUME_OPTIONS;
use super::specs_m4raw::M4RAW_GROUP_OPTIONS;

pub type Build = fn(&Options<'_>) -> Result<Box<dyn Family>>;

pub fn build<F: Family + 'static>(o: &Options<'_>) -> Result<Box<dyn Family>> {
    Ok(Box::new(F::parse(o)?))
}

/// One member of a kind: the value of `By::option` that picks it, its family and the options it
/// reads as `(name, required)`.
pub struct Member {
    pub value: &'static str,
    pub build: Build,
    pub options: &'static [(&'static str, bool)],
}

/// The option that picks a kind's member, and the members.
pub struct By {
    pub option: &'static str,
    pub members: &'static [Member],
}

/// An old source name: the kind it builds, the member it fixes, the kind's options under the old
/// name (`spec.name` is the alias), and what its owner serves that the member does not yet.
pub struct Alias {
    pub kind: &'static str,
    pub member: &'static str,
    pub spec: Spec,
    pub planned: Option<&'static Planned>,
}

const PC: &[(&str, bool)] = &[("precision", true), ("compute", true)];

pub static VOLUME: By = By {
    option: "layout",
    members: &[
        Member {
            value: "universal",
            build: build::<super::universal_image::UniversalNifti>,
            options: PC,
        },
        Member {
            value: "images",
            build: build::<super::nifti_volume::NiftiImages>,
            options: PC,
        },
        Member {
            value: "contrast",
            build: build::<super::nifti_volume::NiftiImages>,
            options: &[
                ("skip_nan_samples", true),
                ("precision", true),
                ("compute", true),
            ],
        },
        Member {
            value: "bssfp",
            build: build::<super::nifti_volume::NiftiImages>,
            options: PC,
        },
        Member {
            value: "series",
            build: build::<super::nifti_volume::NiftiImages>,
            options: PC,
        },
        Member {
            value: "maps",
            build: build::<super::quantitative::Quantitative>,
            options: &[
                ("target_maps", true),
                ("units", true),
                ("precision", true),
                ("compute", true),
            ],
        },
    ],
};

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
    ("r2r_alpha", false),
    ("r2r_split_angle_deg", false),
    ("input_measured", false),
    ("precision", true),
    ("compute", true),
];

pub static M4RAW_GROUP: By = By {
    option: "group",
    members: &[
        Member {
            value: "repetitions",
            build: build::<super::m4raw::M4Raw>,
            options: REPETITIONS,
        },
        Member {
            value: "contrasts",
            build: build::<super::m4raw_triplet::Triplet>,
            options: &[
                ("views", true),
                ("contrast_ids", false),
                ("precision", true),
                ("compute", true),
            ],
        },
        Member {
            value: "repetitions_x_contrasts",
            build: build::<super::m4raw_rep_triplet::RepTriplet>,
            options: &[("pairs", true), ("precision", true), ("compute", true)],
        },
        Member {
            value: "merged",
            build: build::<super::kspace_volume::KspaceVolume>,
            options: PC,
        },
    ],
};

macro_rules! aliases {
    ( $( $name:literal => $kind:literal : $member:literal, $opts:expr, $planned:expr; )* ) => {
        pub static ALIASES: &[Alias] = &[
            $( Alias { kind: $kind, member: $member, spec: Spec { name: $name, options: $opts },
                       planned: $planned }, )*
        ];
    };
}

use super::planned as p;
aliases! {
    "universal_nifti" => "volume": "universal", VOLUME_OPTIONS, Some(&p::UNIVERSAL_NIFTI);
    "bids_paired" => "volume": "images", VOLUME_OPTIONS, Some(&p::BIDS_PAIRED);
    "field_ref" => "volume": "images", VOLUME_OPTIONS, Some(&p::FIELD_REF);
    "oracle_bssfp" => "volume": "bssfp", VOLUME_OPTIONS, Some(&p::ORACLE_BSSFP);
    "contrast_aware_paired" => "volume": "contrast", VOLUME_OPTIONS,
        Some(&p::CONTRAST_AWARE_PAIRED);
    "fmri_bold_series" => "volume": "series", VOLUME_OPTIONS, Some(&p::FMRI_BOLD_SERIES);
    "quantitative" => "volume": "maps", VOLUME_OPTIONS, None;
    "m4raw_repetition" => "m4raw_group": "repetitions", M4RAW_GROUP_OPTIONS, Some(&p::M4RAW);
    "m4raw_triplet" => "m4raw_group": "contrasts", M4RAW_GROUP_OPTIONS, None;
    "m4raw_repetition_triplet" => "m4raw_group": "repetitions_x_contrasts", M4RAW_GROUP_OPTIONS,
        None;
    "kspace_volume" => "m4raw_group": "merged", M4RAW_GROUP_OPTIONS, None;
}

impl By {
    /// The member `options` pick, the first text under `self.option` (the head filter's rule too).
    pub fn picked<'o>(&self, options: &'o [(String, Meta)]) -> Option<&'o str> {
        for (k, v) in options {
            if let (true, Meta::Str(s)) = (k == self.option, v) {
                return Some(s.as_str());
            }
        }
        None
    }

    fn member(&self, of: &str, value: &str) -> Result<&'static Member> {
        let members: &'static [Member] = self.members;
        members.iter().find(|m| m.value == value).ok_or_else(|| {
            let values: Vec<&str> = members.iter().map(|m| m.value).collect();
            Error::Value(format!(
                "{of} option {}: {value:?} is not one of {values:?}",
                self.option
            ))
        })
    }

    /// The family of the member `all` picks, built from `all` under `spec` (the kind's, or an
    /// alias's renaming of it). `alias` says the member was fixed by the name, so the refusal of
    /// an unread option lists the member's options only, as the old source's did.
    pub fn parse(
        &self,
        spec: &'static Spec,
        all: &[(String, Meta)],
        alias: bool,
    ) -> Result<Box<dyn Family>> {
        let member = (self.picked(all))
            .map(|v| self.member(spec.name, v))
            .transpose()?;
        if let Some(m) = member {
            let reads: Vec<&str> = m.options.iter().map(|o| o.0).collect();
            if let Some((k, _)) = all
                .iter()
                .find(|(k, _)| k != self.option && !reads.contains(&k.as_str()))
            {
                let mut listed = if alias { Vec::new() } else { vec![self.option] };
                listed.extend(&reads);
                return Err(value(unknown_option(spec.name, k, &listed)));
            }
        }
        let o = Options::new(spec, all)?;
        let m = match member {
            Some(m) => m,
            None => self.member(spec.name, o.text(self.option)?)?,
        };
        if let Some((k, _)) = m
            .options
            .iter()
            .find(|(k, req)| *req && !all.iter().any(|(n, _)| n == k))
        {
            return Err(value(Refusal::Option {
                option: format!("{} option {k}", spec.name),
                rule: "is required and was not given".into(),
            }));
        }
        o.text(self.option)?;
        let family = (m.build)(&o)?;
        o.finish()?;
        Ok(family)
    }
}

/// The options a member serves, `(name, required, type)` with the types of `spec`.
pub fn member_listing(spec: &Spec, m: &Member) -> Vec<(&'static str, bool, Ty)> {
    m.options
        .iter()
        .filter_map(|(n, req)| {
            spec.options
                .iter()
                .find(|o| o.name == *n)
                .map(|o| (o.name, *req, o.ty))
        })
        .collect()
}

/// What is wrong with kind `spec` picked by `by`, or `None`: the picking option absent, optional
/// or not text; two members sharing a value; a member reading an option the spec lacks, or not
/// requiring one the spec requires; a spec option no member reads.
pub fn kind_fault(spec: &Spec, by: &By) -> Option<String> {
    let name = spec.name;
    match spec.options.iter().find(|o| o.name == by.option) {
        Some(o) if o.required && o.ty == Ty::Text => {}
        _ => {
            return Some(format!(
                "kind {name:?} needs a required text option {:?}",
                by.option
            ));
        }
    }
    for (i, m) in by.members.iter().enumerate() {
        if by.members[..i].iter().any(|p| p.value == m.value) {
            return Some(format!("kind {name:?} lists member {:?} twice", m.value));
        }
        if let Some((k, _)) = m
            .options
            .iter()
            .find(|(k, _)| spec.options.iter().all(|o| o.name != *k))
        {
            return Some(format!(
                "member {:?} of {name:?} reads {k:?}, which the spec lacks",
                m.value
            ));
        }
        let required = spec
            .options
            .iter()
            .filter(|o| o.required && o.name != by.option);
        if let Some(o) = required
            .clone()
            .find(|o| !m.options.contains(&(o.name, true)))
        {
            return Some(format!(
                "member {:?} of {name:?} does not require {:?}",
                m.value, o.name
            ));
        }
    }
    let orphan = spec.options.iter().find(|o| {
        o.name != by.option
            && by
                .members
                .iter()
                .all(|m| m.options.iter().all(|(k, _)| *k != o.name))
    });
    orphan.map(|o| format!("kind {name:?} declares {:?}, which no member reads", o.name))
}

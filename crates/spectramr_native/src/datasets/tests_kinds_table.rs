//! The C9 table rules, each failing on a planted violation: fifteen kinds (the eighteen of the
//! C9 ruling and `bart_kspace_radial`, owner ruling 2026-12-08, less `quantitative`, `cine`,
//! `fmri_volume` and `unpaired_domain`, which M9b and M9b-2 folded into `volume`) and fourteen
//! aliases as shipped; a name two rows or aliases share; an alias of no kind or member, or with
//! another kind's options; a kind whose members cannot serve its spec.

use super::super::sample::args::{Spec, Ty};
use super::kinds::{ALIASES, Alias, By, M4RAW_GROUP, Member, build, kind_fault};
use super::kinds_volume::VOLUME;
use super::options::{COMPUTE, PRECISION, opt, req};
use super::sources::{SOURCES, listing, table_fault};
use super::specs_files;

#[test]
fn the_table_has_fifteen_kinds_and_fourteen_old_names() {
    assert_eq!(table_fault(SOURCES, ALIASES), None);
    assert_eq!(SOURCES.len(), 15);
    assert_eq!(ALIASES.len(), 14);
    assert_eq!(listing().len(), 29);
}

fn alias(name: &'static str, kind: &'static str, member: &'static str) -> Alias {
    Alias {
        kind,
        member,
        spec: Spec {
            name,
            options: specs_files::VOLUME_OPTIONS,
        },
        planned: None,
    }
}

#[test]
fn a_duplicate_name_is_refused() {
    let clash = [alias("png_paired", "volume", "images")];
    let fault = table_fault(SOURCES, &clash).expect("an alias that is a source name");
    assert!(
        fault.contains(r#""png_paired" is declared twice"#),
        "{fault}"
    );
    let twice = [
        alias("old", "volume", "images"),
        alias("old", "volume", "series"),
    ];
    assert!(table_fault(SOURCES, &twice).is_some_and(|f| f.contains("twice")));
    let rows = [SOURCES[4], SOURCES[4]];
    assert!(table_fault(&rows, &[]).is_some_and(|f| f.contains(r#""volume" is declared twice"#)));
}

#[test]
fn an_alias_of_no_kind_or_member_or_with_other_options_is_a_fault() {
    let none = [alias("old", "png_paired", "images")];
    assert!(table_fault(SOURCES, &none).is_some_and(|f| f.contains("which is no kind")));
    let member = [alias("old", "volume", "mosaic")];
    assert!(table_fault(SOURCES, &member).is_some_and(|f| f.contains("no member")));
    let other = [alias("old", "m4raw_group", "contrasts")];
    assert!(table_fault(SOURCES, &other).is_some_and(|f| f.contains("does not carry")));
}

static OPTIONAL_PICK: Spec = Spec {
    name: "k",
    options: &[opt("layout", Ty::Text), PRECISION, COMPUTE],
};
static PICKED: Spec = Spec {
    name: "k",
    options: &[
        req("layout", Ty::Text),
        opt("orphan", Ty::Int),
        PRECISION,
        COMPUTE,
    ],
};
const PC: &[(&str, bool)] = &[("precision", true), ("compute", true)];
static TWO_SAME: By = By {
    option: "layout",
    members: &[
        Member {
            value: "a",
            build: build::<super::m4raw_group::merged::KspaceVolume>,
            options: PC,
        },
        Member {
            value: "a",
            build: build::<super::m4raw_group::merged::KspaceVolume>,
            options: PC,
        },
    ],
};
static ONE: By = By {
    option: "layout",
    members: &[Member {
        value: "a",
        build: build::<super::m4raw_group::merged::KspaceVolume>,
        options: PC,
    }],
};
static READS_UNDECLARED: By = By {
    option: "layout",
    members: &[Member {
        value: "a",
        build: build::<super::m4raw_group::merged::KspaceVolume>,
        options: &[("nope", false), ("precision", true), ("compute", true)],
    }],
};
static OPTIONAL_PRECISION: By = By {
    option: "layout",
    members: &[Member {
        value: "a",
        build: build::<super::m4raw_group::merged::KspaceVolume>,
        options: &[("precision", false), ("compute", true), ("orphan", false)],
    }],
};

#[test]
fn a_kind_its_members_cannot_serve_is_a_fault() {
    let f = |s: &Spec, b: &By| kind_fault(s, b).unwrap_or_default();
    assert!(f(&OPTIONAL_PICK, &VOLUME).contains("required text option"));
    assert!(f(&PICKED, &TWO_SAME).contains("member \"a\" twice"));
    assert!(f(&PICKED, &READS_UNDECLARED).contains("reads \"nope\""));
    assert!(f(&PICKED, &OPTIONAL_PRECISION).contains("does not require \"precision\""));
    assert!(f(&PICKED, &ONE).contains("declares \"orphan\", which no member reads"));
    assert_eq!(kind_fault(&specs_files::VOLUME, &VOLUME), None);
    assert_eq!(
        kind_fault(&super::specs_m4raw::M4RAW_GROUP, &M4RAW_GROUP),
        None
    );
}

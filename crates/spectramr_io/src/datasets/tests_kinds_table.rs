//! The C9 table rules, each failing on a planted violation: fifteen kinds (the eighteen of the
//! C9 ruling and `bart_kspace_radial`, owner ruling 2026-12-08, less `quantitative`, `cine`,
//! `fmri_volume` and `unpaired_domain`, which M9b and M9b-2 folded into `volume`) and fourteen
//! retired names as shipped; a name two rows or retired names share; a retired name of no kind,
//! option or member; a kind whose members cannot serve its spec.

use super::super::sample::args::{Spec, Ty};
use super::kinds::{By, Member, build, kind_fault};
use super::kinds_volume::VOLUME;
use super::m4raw_group::kind::M4RAW_GROUP;
use super::options::{COMPUTE, PRECISION, opt, req};
use super::retired::{RETIRED, Retired};
use super::sources::{SOURCES, listing, table_fault};
use super::specs_files;

#[test]
fn the_table_has_fifteen_kinds_and_fourteen_retired_names() {
    assert_eq!(table_fault(SOURCES, RETIRED), None);
    assert_eq!(SOURCES.len(), 15);
    assert_eq!(RETIRED.len(), 14);
    assert_eq!(listing().len(), 15);
}

const fn old(
    name: &'static str,
    kind: &'static str,
    option: &'static str,
    value: &'static str,
) -> Retired {
    Retired {
        name,
        kind,
        option,
        value,
    }
}

#[test]
fn a_duplicate_name_is_refused() {
    let clash = [old("png_paired", "volume", "layout", "images")];
    let fault = table_fault(SOURCES, &clash).expect("a retired name that is a source name");
    assert!(
        fault.contains(r#""png_paired" is declared twice"#),
        "{fault}"
    );
    let twice = [
        old("old", "volume", "layout", "images"),
        old("old", "volume", "layout", "series"),
    ];
    assert!(table_fault(SOURCES, &twice).is_some_and(|f| f.contains("twice")));
    let rows = [SOURCES[4], SOURCES[4]];
    assert!(table_fault(&rows, &[]).is_some_and(|f| f.contains(r#""volume" is declared twice"#)));
}

#[test]
fn a_retired_name_of_no_kind_option_or_member_is_a_fault() {
    let unserved = |r: Retired| {
        table_fault(SOURCES, &[r]).is_some_and(|f| f.contains("which the table does not serve"))
    };
    assert!(unserved(old("old", "png_paired", "layout", "images")));
    assert!(unserved(old("old", "absent", "layout", "images")));
    assert!(unserved(old("old", "volume", "group", "images")));
    assert!(unserved(old("old", "volume", "layout", "mosaic")));
    assert!(unserved(old("old", "m4raw_group", "layout", "contrasts")));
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
            build: build::<super::m4raw_group::M4RawGroup>,
            options: PC,
            planned: None,
        },
        Member {
            value: "a",
            build: build::<super::m4raw_group::M4RawGroup>,
            options: PC,
            planned: None,
        },
    ],
};
static ONE: By = By {
    option: "layout",
    members: &[Member {
        value: "a",
        build: build::<super::m4raw_group::M4RawGroup>,
        options: PC,
        planned: None,
    }],
};
static READS_UNDECLARED: By = By {
    option: "layout",
    members: &[Member {
        value: "a",
        build: build::<super::m4raw_group::M4RawGroup>,
        options: &[("nope", false), ("precision", true), ("compute", true)],
        planned: None,
    }],
};
static OPTIONAL_PRECISION: By = By {
    option: "layout",
    members: &[Member {
        value: "a",
        build: build::<super::m4raw_group::M4RawGroup>,
        options: &[("precision", false), ("compute", true), ("orphan", false)],
        planned: None,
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

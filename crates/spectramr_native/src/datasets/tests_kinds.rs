//! The C9 kinds (`volume`, `m4raw_group`, `dicom_series`) and the aliases that keep the old
//! source names: an old name builds its kind's member and serves the same item bytes as the kind
//! with the member given; an unknown, mistyped, repeated or missing option is refused under both;
//! and each table rule fails on a planted violation.

use super::super::core::error::Error;
use super::super::sample::Meta;
use super::super::sample::args::{Opt, Spec, Ty};
use super::index::Entry;
use super::item::Item;
use super::kinds::{ALIASES, Alias, By, M4RAW_GROUP, Member, VOLUME, build, kind_fault};
use super::options::{COMPUTE, PRECISION, opt, req};
use super::sources::{SOURCES, listing, table_fault};
use super::tests_files::{index, item, nifti, no_scope, scratch};
use super::{family, specs_files};

fn given(items: &[(&str, Meta)]) -> Vec<(String, Meta)> {
    items
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect()
}

fn pc() -> Vec<(String, Meta)> {
    given(&[
        ("precision", Meta::Str("single".into())),
        ("compute", Meta::None),
    ])
}

fn with(first: &[(&str, Meta)], rest: Vec<(String, Meta)>) -> Vec<(String, Meta)> {
    let mut all = given(first);
    all.extend(rest);
    all
}

fn value_error(name: &str, options: &[(String, Meta)]) -> String {
    match family::parse(name, options).err() {
        Some(Error::Value(text)) => text,
        other => panic!("{name} {options:?}: expected a ValueError, got {other:?}"),
    }
}

/// Every image and array of `it` in served order, with the item's keys, links and notes.
fn bytes(it: &Item) -> Vec<(String, Vec<u8>)> {
    let mut out = vec![(
        format!("{:?}|{:?}|{:?}", it.order, it.links, it.notes),
        Vec::new(),
    )];
    for k in &it.order {
        let b = match (it.subject.image(k), it.subject.array(k)) {
            (Ok(im), _) => [
                format!("{:?}", im.affine()).into_bytes(),
                im.data().bytes().to_vec(),
            ]
            .concat(),
            (_, Some((a, _))) => a.bytes().to_vec(),
            _ => format!("{:?}", it.subject.get(k)).into_bytes(),
        };
        out.push((k.clone(), b));
    }
    out
}

#[test]
fn the_table_has_seventeen_kinds_and_ten_old_names() {
    assert_eq!(table_fault(SOURCES, ALIASES), None);
    assert_eq!(SOURCES.len(), 17);
    assert_eq!(ALIASES.len(), 10);
    assert_eq!(listing().len(), 27);
}

#[test]
fn an_old_name_maps_to_its_kind_and_member() {
    let want = [
        ("universal_nifti", "volume", "universal"),
        ("bids_paired", "volume", "images"),
        ("field_ref", "volume", "images"),
        ("oracle_bssfp", "volume", "bssfp"),
        ("contrast_aware_paired", "volume", "contrast"),
        ("fmri_bold_series", "volume", "series"),
        ("m4raw_repetition", "m4raw_group", "repetitions"),
        ("m4raw_triplet", "m4raw_group", "contrasts"),
        (
            "m4raw_repetition_triplet",
            "m4raw_group",
            "repetitions_x_contrasts",
        ),
        ("kspace_volume", "m4raw_group", "merged"),
    ];
    let got: Vec<_> = ALIASES
        .iter()
        .map(|a| (a.spec.name, a.kind, a.member))
        .collect();
    assert_eq!(got, want);
    assert!(family::parse("bids_paired", &pc()).is_ok());
    let layout = with(&[("layout", Meta::Str("images".into()))], pc());
    assert!(family::parse("volume", &layout).is_ok());
}

#[test]
fn an_old_name_and_its_kind_serve_the_same_item_bytes() {
    let dir = scratch("kinds_items");
    let a = nifti(&dir.join("a.nii"), &[6, 5, 3], &|i| {
        (i[0] * 7 + i[1] * 3 + i[2]) as f32
    });
    let b = nifti(&dir.join("b.nii"), &[6, 5, 3], &|i| {
        (i[0] + 2 * i[2]) as f32 - 1.5
    });
    let mut paired = Entry::new(a.clone(), None);
    paired.links.push(("target".into(), b));
    let cases: [(&str, &str, Vec<(String, Meta)>); 4] = [
        ("universal_nifti", "universal", pc()),
        ("bids_paired", "images", pc()),
        ("field_ref", "images", pc()),
        (
            "contrast_aware_paired",
            "contrast",
            with(&[("skip_nan_samples", Meta::Bool(true))], pc()),
        ),
    ];
    for (old, member, options) in cases {
        let kind_options = with(&[("layout", Meta::Str(member.into()))], options.clone());
        for e in [Entry::new(a.clone(), None), paired.clone()] {
            let old_idx = index(old, options.clone(), vec![e.clone()]);
            let kind_idx = index("volume", kind_options.clone(), vec![e]);
            let x = bytes(&item(&old_idx, 0, &no_scope()).unwrap());
            let y = bytes(&item(&kind_idx, 0, &no_scope()).unwrap());
            assert_eq!(x, y, "{old} vs volume:{member}");
        }
    }
}

#[test]
fn an_unknown_option_is_refused_under_the_old_name_and_the_kind() {
    let o = with(
        &[
            ("use_repetitions", Meta::Bool(true)),
            ("views", Meta::Str("none".into())),
        ],
        pc(),
    );
    let text = value_error("m4raw_triplet", &o);
    assert!(
        text.contains(r#"m4raw_triplet has no option "use_repetitions""#),
        "{text}"
    );
    let kind = with(&[("group", Meta::Str("contrasts".into()))], o);
    let text = value_error("m4raw_group", &kind);
    assert!(
        text.contains(r#"m4raw_group has no option "use_repetitions""#),
        "{text}"
    );
    let skip = with(&[("skip_nan_samples", Meta::Bool(true))], pc());
    assert!(value_error("bids_paired", &skip).contains(r#"no option "skip_nan_samples""#));
    assert!(value_error("bids_paired", &with(&[("bogus", Meta::Int(1))], pc())).contains("bogus"));
}

#[test]
fn a_mistyped_option_is_refused_naming_the_name_the_call_used() {
    let o = with(&[("views", Meta::Int(3))], pc());
    let text = value_error("m4raw_triplet", &o);
    assert!(text.contains("m4raw_triplet option views"), "{text}");
    let kind = with(&[("group", Meta::Str("contrasts".into()))], o);
    assert!(value_error("m4raw_group", &kind).contains("m4raw_group option views"));
    let layout = with(&[("layout", Meta::Int(1))], pc());
    assert!(value_error("volume", &layout).contains("volume option layout"));
}

#[test]
fn an_unknown_member_is_refused_with_the_members() {
    let o = with(&[("layout", Meta::Str("mosaic".into()))], pc());
    let text = value_error("volume", &o);
    assert!(
        text.contains(r#"layout: "mosaic" is not one of"#) && text.contains("bssfp"),
        "{text}"
    );
}

#[test]
fn the_member_option_given_with_an_old_name_is_refused_as_given_twice() {
    let o = with(&[("layout", Meta::Str("series".into()))], pc());
    let text = value_error("bids_paired", &o);
    assert!(
        text.contains("bids_paired option layout is given twice"),
        "{text}"
    );
}

#[test]
fn a_missing_member_option_is_refused_under_the_old_name_and_the_kind() {
    let text = value_error("contrast_aware_paired", &pc());
    assert!(
        text.contains("contrast_aware_paired option skip_nan_samples is required"),
        "{text}"
    );
    let o = with(&[("layout", Meta::Str("contrast".into()))], pc());
    assert!(value_error("volume", &o).contains("volume option skip_nan_samples is required"));
    let o = with(&[("group", Meta::Str("contrasts".into()))], pc());
    assert!(value_error("m4raw_group", &o).contains("option views is required"));
    assert!(value_error("volume", &pc()).contains("volume option layout is required"));
}

#[test]
fn dicom_series_refuses_a_nifti_file_at_build() {
    let f = family::parse("dicom_series", &pc()).unwrap();
    let mut entries = vec![Entry::new("/x/a.nii.gz".into(), None)];
    let Err(Error::Value(text)) = f.derive(&mut entries) else {
        panic!("a NIfTI file under dicom_series must raise");
    };
    assert!(text.contains("is NIfTI"), "{text}");
    let mut dicom = vec![Entry::new("/x/series_dir".into(), None)];
    f.derive(&mut dicom).unwrap();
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
            build: build::<super::kspace_volume::KspaceVolume>,
            options: PC,
        },
        Member {
            value: "a",
            build: build::<super::kspace_volume::KspaceVolume>,
            options: PC,
        },
    ],
};
static ONE: By = By {
    option: "layout",
    members: &[Member {
        value: "a",
        build: build::<super::kspace_volume::KspaceVolume>,
        options: PC,
    }],
};
static READS_UNDECLARED: By = By {
    option: "layout",
    members: &[Member {
        value: "a",
        build: build::<super::kspace_volume::KspaceVolume>,
        options: &[("nope", false), ("precision", true), ("compute", true)],
    }],
};
static OPTIONAL_PRECISION: By = By {
    option: "layout",
    members: &[Member {
        value: "a",
        build: build::<super::kspace_volume::KspaceVolume>,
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
    let _: &[Opt] = specs_files::VOLUME_OPTIONS;
}

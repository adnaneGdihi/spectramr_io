//! The C9 kinds (`volume`, `m4raw_group`, `dicom_series`) and the old source names they absorbed:
//! an old name raises naming its kind and member through every entry point; an unknown, mistyped,
//! repeated or missing option is refused under the kind; a member's planned options are refused
//! under the kind with the member named. The table rules and their planted violations are in
//! `tests_kinds_table`.

use super::super::core::error::Error;
use super::super::sample::Meta;
use super::family;
use super::index::Entry;
use super::planned::{M4RAW, NIFTI_IMAGES, UNIVERSAL_NIFTI};
use super::retired::RETIRED;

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

/// The text of the `ValueError` `got` holds for `name`.
fn value_text<T>(name: &str, got: Result<T, Error>) -> String {
    match got.err() {
        Some(Error::Value(text)) => text,
        other => panic!("{name}: expected a ValueError, got {other:?}"),
    }
}

#[test]
fn an_old_name_is_refused_naming_its_kind_and_member_through_every_entry_point() {
    let want = [
        ("universal_nifti", "volume", "layout", "universal"),
        ("bids_paired", "volume", "layout", "images"),
        ("field_ref", "volume", "layout", "images"),
        ("oracle_bssfp", "volume", "layout", "bssfp"),
        ("contrast_aware_paired", "volume", "layout", "contrast"),
        ("fmri_bold_series", "volume", "layout", "series"),
        ("quantitative", "volume", "layout", "maps"),
        ("cine", "volume", "layout", "frames"),
        ("fmri_volume", "volume", "layout", "fmri"),
        ("unpaired_domain", "volume", "layout", "unpaired"),
        ("m4raw_repetition", "m4raw_group", "group", "repetitions"),
        ("m4raw_triplet", "m4raw_group", "group", "contrasts"),
        (
            "m4raw_repetition_triplet",
            "m4raw_group",
            "group",
            "repetitions_x_contrasts",
        ),
        ("kspace_volume", "m4raw_group", "group", "merged"),
    ];
    let got: Vec<_> = RETIRED
        .iter()
        .map(|r| (r.name, r.kind, r.option, r.value))
        .collect();
    assert_eq!(got, want);
    for (old, kind, option, value) in want {
        let text = format!(
            "dataset family {old:?} was retired; use kind {kind:?} with {option}={value:?}"
        );
        let picked = with(&[(option, Meta::Str(value.into()))], pc());
        assert_eq!(value_text(old, family::parse(old, &pc())), text);
        assert_eq!(value_text(old, family::parse(old, &picked)), text);
        assert_eq!(value_text(old, family::spec(old)), text);
        assert_eq!(value_text(old, family::head(old)), text);
        assert_eq!(value_text(old, family::refuse(old, &[])), text);
    }
}

#[test]
fn an_old_name_in_another_case_is_unknown_not_folded() {
    for old in ["M4RAW_TRIPLET", "Bids_Paired", "cine ", "kspace-volume"] {
        let text = value_text(old, family::parse(old, &pc()));
        assert!(
            text.starts_with(&format!("unknown dataset family {old:?}")),
            "{text}"
        );
        assert!(
            !text.contains("m4raw_triplet") && !text.contains("bids_paired"),
            "{text}"
        );
    }
}

#[test]
fn a_member_plan_is_refused_under_the_kind_and_needs_the_member() {
    let unsupported = |kind: &str, o: &[(&str, Meta)]| match family::refuse(kind, &given(o)) {
        Err(Error::Unsupported(t)) => t,
        other => panic!("{kind} {o:?}: expected Unsupported, got {other:?}"),
    };
    let fmt = ("file_format", Meta::Str(".mha".into()));
    let images = unsupported(
        "volume",
        &[("layout", Meta::Str("images".into())), fmt.clone()],
    );
    let want = NIFTI_IMAGES
        .refuse(&given(std::slice::from_ref(&fmt)))
        .unwrap_err();
    assert_eq!(
        format!("{:?}", Error::Unsupported(images)),
        format!("{want:?}")
    );
    // snapshot_records was ported (#167), so a row M4RAW still plans stands in for it.
    let held = ("noise_covariance_fit", Meta::Str("fit".into()));
    let reps = unsupported(
        "m4raw_group",
        &[("group", Meta::Str("repetitions".into())), held.clone()],
    );
    let want = M4RAW
        .refuse(&given(std::slice::from_ref(&held)))
        .unwrap_err();
    assert_eq!(
        format!("{:?}", Error::Unsupported(reps)),
        format!("{want:?}")
    );
    let no_member = value_text(
        "volume",
        family::refuse("volume", &given(std::slice::from_ref(&fmt))),
    );
    assert!(no_member.contains("give layout as one of"), "{no_member}");
    let odd = given(&[("layout", Meta::Str("mosaic".into())), fmt]);
    assert!(value_text("volume", family::refuse("volume", &odd)).contains("give layout"));
    let none = given(&[("group", Meta::Str("contrasts".into())), held]);
    assert!(value_text("m4raw_group", family::refuse("m4raw_group", &none)).contains("plans no"));
    let only = given(&[("layout", Meta::Str("frames".into()))]);
    assert!(family::refuse("volume", &only).is_ok());
    let planned_first = with(
        &[
            ("layout", Meta::Str("universal".into())),
            ("coil_plan", Meta::Int(1)),
        ],
        pc(),
    );
    assert!(matches!(
        family::parse("volume", &planned_first),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn an_unknown_option_is_refused_under_the_kind() {
    let o = with(
        &[
            ("use_repetitions", Meta::Bool(true)),
            ("views", Meta::Str("none".into())),
        ],
        pc(),
    );
    let kind = with(&[("group", Meta::Str("contrasts".into()))], o);
    let text = value_error("m4raw_group", &kind);
    assert!(
        text.contains(r#"m4raw_group has no option "use_repetitions""#),
        "{text}"
    );
    let images = |o: Vec<(String, Meta)>| with(&[("layout", Meta::Str("images".into()))], o);
    let skip = images(with(&[("skip_nan_samples", Meta::Bool(true))], pc()));
    assert!(value_error("volume", &skip).contains(r#"no option "skip_nan_samples""#));
    let bogus = images(with(&[("bogus", Meta::Int(1))], pc()));
    assert!(value_error("volume", &bogus).contains("bogus"));
}

#[test]
fn a_mistyped_option_is_refused_naming_the_kind() {
    let o = with(&[("views", Meta::Int(3))], pc());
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
fn a_missing_member_option_is_refused_under_the_kind() {
    let o = with(&[("layout", Meta::Str("contrast".into()))], pc());
    assert!(value_error("volume", &o).contains("volume option skip_nan_samples is required"));
    let o = with(&[("group", Meta::Str("contrasts".into()))], pc());
    assert!(value_error("m4raw_group", &o).contains("option views is required"));
    assert!(value_error("volume", &pc()).contains("volume option layout is required"));
}

/// The build check raises exactly the planned refusal `name` of `UniversalMRIDataset` for `path`
/// (`NotImplementedError` in Python): the one text, which the Python shell no longer repeats.
fn refuses_as_planned(f: &dyn family::Family, e: Entry, name: &str, path: &str) {
    let got = f.derive(&mut [e]).expect_err(path);
    let want = UNIVERSAL_NIFTI
        .refuse(&given(&[(name, Meta::Str(path.into()))]))
        .unwrap_err();
    assert_eq!(format!("{got:?}"), format!("{want:?}"));
    assert!(matches!(got, Error::Unsupported(_)), "{got:?}");
}

#[test]
fn dicom_series_refuses_a_nifti_file_at_build() {
    let f = family::parse("dicom_series", &pc()).unwrap();
    let mut paired = Entry::new("/x/series_dir".into(), None);
    paired.links.push(("target".into(), "/x/b.NII".into()));
    for (e, p) in [
        (Entry::new("/x/a.nii.gz".into(), None), "/x/a.nii.gz"),
        (paired, "/x/b.NII"),
        (Entry::new("/x/pair.HDR".into(), None), "/x/pair.HDR"),
    ] {
        refuses_as_planned(f.as_ref(), e, "nifti_files", p);
    }
    let mut dicom = vec![Entry::new("/x/series_dir".into(), None)];
    dicom[0]
        .links
        .push(("target".into(), "/x/other_dir".into()));
    f.derive(&mut dicom).unwrap();
}

fn text(k: &str, v: &str) -> (String, Meta) {
    (k.into(), Meta::Str(v.into()))
}

#[test]
fn a_volume_name_is_checked_at_build() {
    let dicom = family::parse("dicom_series", &pc()).unwrap();
    let entry = |target: bool, derived: Vec<(String, Meta)>| {
        let mut e = Entry::new("/x/series_dir".into(), None);
        if target {
            e.links.push(("target".into(), "/x/series_dir".into()));
        }
        e.derived = derived;
        vec![e]
    };
    let both = vec![text("volume", "echo1"), text("target_volume", "echo2")];
    dicom.derive(&mut entry(true, both.clone())).unwrap();
    let refused = |mut e: Vec<Entry>| dicom.derive(&mut e).unwrap_err().to_string();
    assert!(refused(entry(false, both)).contains("no target"));
    assert!(
        refused(entry(false, vec![text("echo", "1")])).contains("unknown entry value \"echo\"")
    );
    let number = vec![("volume".to_owned(), Meta::Int(1))];
    assert!(refused(entry(false, number)).contains("is the name of a volume"));
    let o = with(&[("layout", Meta::Str("universal".into()))], pc());
    let nifti = family::parse("volume", &o).unwrap();
    let mut e = vec![Entry::new("/x/a.nii".into(), None)];
    e[0].derived = vec![text("volume", "echo1")];
    let m = nifti.derive(&mut e).unwrap_err().to_string();
    assert!(m.contains("a NIfTI file is one volume"), "{m}");
}

#[test]
fn volume_universal_refuses_a_dicom_file_at_build_so_dicom_has_one_reader() {
    let o = with(&[("layout", Meta::Str("universal".into()))], pc());
    let f = family::parse("volume", &o).unwrap();
    let mut paired = Entry::new("/x/a.nii".into(), None);
    paired.links.push(("target".into(), "/x/series_dir".into()));
    for (e, p) in [
        (Entry::new("/x/s1.dcm".into(), None), "/x/s1.dcm"),
        (paired, "/x/series_dir"),
    ] {
        refuses_as_planned(f.as_ref(), e, "dicom_files", p);
    }
    let mut nifti = vec![Entry::new("/x/a.NII.GZ".into(), None)];
    f.derive(&mut nifti).unwrap();
}

//! The C9 kinds (`volume`, `m4raw_group`, `dicom_series`) and the aliases that keep the old
//! source names: an old name builds its kind's member and serves the same item bytes as the kind
//! with the member given; an unknown, mistyped, repeated or missing option is refused under both.
//! The table rules and their planted violations are in `tests_kinds_table`.

use super::super::core::error::Error;
use super::super::sample::Meta;
use super::family;
use super::index::Entry;
use super::item::Item;
use super::kinds::ALIASES;
use super::planned::UNIVERSAL_NIFTI;
use super::tests_files::{index, item, nifti, no_scope, scratch};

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
fn an_old_name_maps_to_its_kind_and_member() {
    let want = [
        ("universal_nifti", "volume", "universal"),
        ("bids_paired", "volume", "images"),
        ("field_ref", "volume", "images"),
        ("oracle_bssfp", "volume", "bssfp"),
        ("contrast_aware_paired", "volume", "contrast"),
        ("fmri_bold_series", "volume", "series"),
        ("quantitative", "volume", "maps"),
        ("cine", "volume", "frames"),
        ("fmri_volume", "volume", "fmri"),
        ("unpaired_domain", "volume", "unpaired"),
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
    let cases = [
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

#[test]
fn universal_nifti_refuses_a_dicom_file_at_build_so_dicom_has_one_reader() {
    for name in ["universal_nifti", "volume"] {
        let o = match name {
            "volume" => with(&[("layout", Meta::Str("universal".into()))], pc()),
            _ => pc(),
        };
        let f = family::parse(name, &o).unwrap();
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
}

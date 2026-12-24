use super::identity::{Columns, Fields, Source, resolve, resolve_all};
use super::naming::{Naming, bids_label, release_patient};

fn id<'a>(f: &Fields<'a>) -> (String, Source) {
    let (id, source) = resolve(f, Naming::default()).unwrap();
    (id.into_owned(), source)
}

fn w(id: &str, source: Source) -> (String, Source) {
    (id.to_owned(), source)
}

fn path(p: &str) -> Fields<'_> {
    Fields {
        path: Some(p),
        ..Fields::default()
    }
}

#[test]
fn bids_label_follows_the_python_regex() {
    for (name, want) in [
        ("sub-01/anat/sub-01_T1w.nii.gz", Some("sub-01")),
        ("sub-01_T2w.nii.gz", Some("sub-01")),
        ("resub-01", None),
        ("sub-", None),
        ("x_sub-ab_sub-cd", Some("sub-ab")),
        ("sub--sub-9", Some("sub-9")),
        ("é sub-7x.h5", Some("sub-7x")),
        ("Sub-01", None),
    ] {
        assert_eq!(bids_label(name), want, "{name}");
    }
}

#[test]
fn the_release_patient_is_read_off_the_stem() {
    assert_eq!(release_patient("/d/2022061001_T101.h5"), Some("2022061001"));
    assert_eq!(release_patient("2022061001_FLAIR02"), Some("2022061001"));
    assert_eq!(release_patient("/d/2022061001/other.h5"), None);
    assert_eq!(release_patient("/d/2022061001_T101x.h5"), None);
}

#[test]
fn precedence_is_field_label_release_name_file() {
    let r = Fields {
        subject_id: Some("P7"),
        relative_path: Some("sub-01/x.h5"),
        ..Fields::default()
    };
    assert_eq!(id(&r), w("p7", Source::SubjectField));
    let r = Fields {
        relative_path: Some("sub-01/2022061001_T101.h5"),
        ..Fields::default()
    };
    assert_eq!(id(&r), w("sub-01", Source::SubjectLabel));
    assert_eq!(
        id(&path("/d/2022061001_T101.h5")),
        w("2022061001", Source::M4rawName)
    );
    assert_eq!(id(&path("/d/other.h5")), w("/d/other.h5", Source::File));
}

#[test]
fn a_release_name_makes_the_contrasts_of_one_patient_one_identity() {
    let (a, b) = (path("2022061001_T101"), path("2022061001_FLAIR02"));
    assert_eq!(id(&a).0, id(&b).0);
}

#[test]
fn a_subject_field_is_checked_against_the_release_name() {
    let name = "/d/2022061001_T101.h5";
    for ok in ["2022061001", "2022061001_T101", name] {
        let f = Fields {
            subject_id: Some(ok),
            relative_path: Some(name),
            ..Fields::default()
        };
        assert_eq!(id(&f).0, "2022061001", "{ok}");
    }
    let bad = Fields {
        subject_id: Some("2022061002"),
        relative_path: Some(name),
        ..Fields::default()
    };
    let e = resolve(&bad, Naming::default()).unwrap_err().to_string();
    assert!(e.contains("declares subject_id='2022061002'"), "{e}");
    assert!(e.contains("names patient '2022061001'"), "{e}");
    let other = Fields {
        subject_id: Some("P1"),
        relative_path: Some("/d/notes.h5"),
        ..Fields::default()
    };
    assert_eq!(id(&other), w("p1", Source::SubjectField));
}

#[test]
fn a_record_with_no_identity_raises_and_empty_is_absent() {
    assert!(resolve(&Fields::default(), Naming::default()).is_err());
    let empty = Fields {
        subject_id: Some(""),
        path: Some(""),
        ..Fields::default()
    };
    assert!(resolve(&empty, Naming::default()).is_err());
}

#[test]
fn columns_are_checked_once_and_errors_name_the_record() {
    let mut cols = Columns::default();
    cols.set("path", vec![Some("a.h5"), None]).unwrap();
    cols.set("subject_id", vec![None, Some("s")]).unwrap();
    assert_eq!(
        resolve_all(&cols, Naming::default())
            .unwrap()
            .into_iter()
            .map(|(id, s)| (id.into_owned(), s))
            .collect::<Vec<_>>(),
        [w("a.h5", Source::File), w("s", Source::SubjectField)]
    );
    let e = cols
        .set("subjectid", vec![None, None])
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("\"subjectid\"") && e.contains("subject_id"),
        "{e}"
    );
    assert!(cols.set("path", vec![None]).is_err());
    let mut bare = Columns::default();
    bare.set("path", vec![Some("a"), None]).unwrap();
    let e = resolve_all(&bare, Naming::default())
        .unwrap_err()
        .to_string();
    assert!(e.starts_with("record 1:"), "{e}");
}

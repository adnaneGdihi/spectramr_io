//! What the resolver does today on the inputs where the Python owner (`split_utils` and
//! `declared_subjects`, gan_mri #5135) differs.
use super::identity::{Fields, Source, resolve};

fn one(f: Fields<'_>) -> Result<(String, Source), String> {
    resolve(&f)
        .map(|(id, s)| (id.to_owned(), s))
        .map_err(|e| e.to_string())
}

fn subject(s: &str) -> Fields<'_> {
    Fields {
        subject_id: Some(s),
        file_id: Some("a"),
        ..Fields::default()
    }
}

fn file_id(s: &str) -> Fields<'_> {
    Fields {
        file_id: Some(s),
        ..Fields::default()
    }
}

#[test]
fn the_key_is_kept_as_written() {
    for s in ["Sub-01", " p7 ", "   "] {
        assert_eq!(one(subject(s)), Ok((s.to_owned(), Source::SubjectField)));
    }
}

#[test]
fn names_outside_the_release_form_are_their_own_file() {
    for s in ["2022061001_PD01", "123_T101", "scan", "sub-02_T1w.nii.gz"] {
        let want = if s.starts_with("sub-") {
            ("sub-02".to_owned(), Source::SubjectLabel)
        } else {
            (s.to_owned(), Source::File)
        };
        assert_eq!(one(file_id(s)), Ok(want), "{s}");
    }
}

#[test]
fn a_release_name_patient_is_tagged_m4raw_name() {
    assert_eq!(
        one(file_id("2022061001_T101")),
        Ok(("2022061001".to_owned(), Source::M4rawName))
    );
}

#[test]
fn a_record_without_identity_raises() {
    assert!(one(Fields::default()).is_err());
}

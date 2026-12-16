use super::identity::{Record, Source, bids_label, m4raw_release_patient, resolve, resolve_all};

fn rec(subject: Option<&str>, files: &[(usize, &str)]) -> Record {
    let mut r = Record::default();
    r.subjects[0] = subject.map(str::to_string);
    for &(i, v) in files {
        r.files[i] = Some(v.to_string());
    }
    r
}

fn id(r: &Record) -> (String, Source) {
    resolve(r).unwrap()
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
fn release_form_is_matched_whole_with_ascii_digits() {
    for ok in ["2022061001_T101", "2022061001_FLAIR02", "2022061001_GRE01"] {
        assert_eq!(m4raw_release_patient(ok), Some(&ok[..10]), "{ok}");
    }
    for bad in [
        "2022061001_T101x",
        "022061001_T101",
        "20220610011_T101",
        "2022061001_PD01",
        "2022061001_T1",
        "file_brain_AXT1_201_6002717",
        "٢٠٢٢٠٦١٠٠١٠_T101",
        "",
    ] {
        assert_eq!(m4raw_release_patient(bad), None, "{bad}");
    }
}

#[test]
fn precedence_is_field_label_release_name_file() {
    let r = rec(Some("P7"), &[(0, "sub-01/x.h5")]);
    assert_eq!(id(&r), ("P7".into(), Source::SubjectField));
    let r = rec(None, &[(0, "sub-01/2022061001_T101.h5")]);
    assert_eq!(id(&r), ("sub-01".into(), Source::SubjectLabel));
    let r = rec(None, &[(1, "/d/2022061001_T101.h5")]);
    assert_eq!(id(&r), ("2022061001".into(), Source::M4rawName));
    let r = rec(None, &[(3, "/d/other.h5"), (1, "")]);
    assert_eq!(id(&r), ("/d/other.h5".into(), Source::File));
}

#[test]
fn a_release_name_makes_the_contrasts_of_one_patient_one_identity() {
    let a = rec(None, &[(2, "2022061001_T101")]);
    let b = rec(None, &[(2, "2022061001_FLAIR02")]);
    assert_eq!(id(&a).0, id(&b).0);
}

#[test]
fn a_subject_field_is_checked_against_the_release_name() {
    let name = "/d/2022061001_T101.h5";
    for ok in ["2022061001", "2022061001_T101", name] {
        let (who, _) = id(&rec(Some(ok), &[(1, name)]));
        assert_eq!(who, "2022061001");
    }
    let e = resolve(&rec(Some("2022061002"), &[(1, name)]))
        .unwrap_err()
        .to_string();
    assert!(e.contains("declares subject_id='2022061002'"), "{e}");
    assert!(e.contains("names patient '2022061001'"), "{e}");
    let (who, source) = id(&rec(Some("P1"), &[(1, "/d/notes.h5")]));
    assert_eq!((who.as_str(), source), ("P1", Source::SubjectField));
}

#[test]
fn a_record_with_no_identity_raises_and_empty_is_absent() {
    assert!(resolve(&Record::default()).is_err());
    assert!(resolve(&rec(Some(""), &[(0, "")])).is_err());
    let e = resolve_all(&[rec(Some("a"), &[]), Record::default()])
        .unwrap_err()
        .to_string();
    assert!(e.starts_with("record 1:"), "{e}");
}

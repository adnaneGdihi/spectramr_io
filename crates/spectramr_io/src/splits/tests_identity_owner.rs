//! The owner ruling (gan_mri #5135): the identity is stripped and casefolded, a patient is read
//! by the `naming` rule, and a release-name patient is tagged `m4raw_name`. Each rule has a
//! planted violation that turns it red.
use super::identity::{Columns, Fields, Source, resolve, resolve_all};
use super::naming::Naming;
use super::presplit::PreSplit;
use super::sitehold::SiteHold;
use super::strategy::{Post, SplitStrategy, split};

type Found = Result<(String, Source), String>;

fn one(f: Fields<'_>, naming: Naming) -> Found {
    resolve(&f, naming)
        .map(|(id, s)| (id.into_owned(), s))
        .map_err(|e| e.to_string())
}

fn w(id: &str, source: Source) -> Found {
    Ok((id.to_owned(), source))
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

const REL: Naming = Naming::Release;
const M4: Naming = Naming::M4raw;

#[test]
fn the_key_is_stripped_and_casefolded() {
    for (given, key) in [("Sub-01", "sub-01"), (" p7 ", "p7"), ("\u{1f}P7\t", "p7")] {
        assert_eq!(
            one(subject(given), REL),
            w(key, Source::SubjectField),
            "{given:?}"
        );
    }
    let bids = Fields {
        primary_path: Some("/D/Sub-02/sub-AB_T1w.nii.gz"),
        ..Fields::default()
    };
    assert_eq!(one(bids, REL), w("sub-ab", Source::SubjectLabel));
    assert_eq!(
        one(file_id("/D/Other.H5"), REL),
        w("/d/other.h5", Source::File)
    );
}

#[test]
fn casefold_is_not_lowercase() {
    for (given, key) in [
        ("STRASSE", "strasse"),
        ("Straße", "strasse"),
        ("ΑΣ", "ασ"),
        ("ας", "ασ"),
        ("ﬁx", "fix"),
        ("\u{ab70}", "\u{13a0}"),
    ] {
        assert_eq!(
            one(subject(given), REL),
            w(key, Source::SubjectField),
            "{given}"
        );
    }
}

#[test]
fn a_subject_blank_once_stripped_is_no_declaration() {
    assert_eq!(one(subject("   "), REL), w("a", Source::File));
    let blank_file = Fields {
        file_id: Some(" "),
        ..Fields::default()
    };
    let e = one(blank_file, REL).unwrap_err();
    assert!(e.contains("empty once stripped"), "{e}");
}

#[test]
fn the_release_default_reads_only_the_exact_form() {
    for name in ["2022061001_PD01", "123_T101", "scan"] {
        assert_eq!(
            one(file_id(name), REL),
            w(&name.to_lowercase(), Source::File),
            "{name}"
        );
    }
    let t1 = one(file_id("2022061001_T101"), REL);
    assert_eq!(t1, w("2022061001", Source::M4rawName));
    assert_eq!(one(file_id("2022061001_T101"), Naming::default()), t1);
}

#[test]
fn m4raw_reads_every_name_that_parses() {
    for (name, patient) in [
        ("2022061001_PD01", "2022061001"),
        ("123_T101", "123"),
        ("/d/2022061001_FLAIR02.h5", "2022061001"),
        ("P7_T201", "p7"),
    ] {
        assert_eq!(
            one(file_id(name), M4),
            w(patient, Source::M4rawName),
            "{name}"
        );
    }
}

#[test]
fn m4raw_refuses_what_is_no_patients_name() {
    for name in ["scan", "file1000", "sub-02_T1w.nii.gz", "abc_01", "ab"] {
        let e = one(file_id(name), M4).unwrap_err();
        assert!(
            e.contains("is not named '<patient>_<contrast><NN>'"),
            "{name}: {e}"
        );
    }
    // A subject field or a BIDS label does not excuse a name that names no patient.
    let declared = Fields {
        subject_id: Some("sub-02"),
        relative_path: Some("sub-02/anat/sub-02_T1w.nii.gz"),
        ..Fields::default()
    };
    assert!(one(declared, M4).is_err());
    assert!(one(subject("p7"), M4).is_err());
    // The default rule keeps accepting the same records.
    assert_eq!(one(subject("p7"), REL), w("p7", Source::SubjectField));
}

#[test]
fn m4raw_checks_the_subject_field_against_the_name() {
    let rec = |s| Fields {
        subject_id: Some(s),
        file_id: Some("123_T101.h5"),
        ..Fields::default()
    };
    assert_eq!(one(rec("123"), M4), w("123", Source::SubjectField));
    for ok in ["123_T101", "123_T101.h5"] {
        assert_eq!(one(rec(ok), M4), w("123", Source::M4rawName), "{ok}");
    }
    let e = one(rec("124"), M4).unwrap_err();
    assert!(
        e.contains("declares subject_id='124'") && e.contains("names patient '123'"),
        "{e}"
    );
}

#[test]
fn a_record_without_identity_raises_under_either_rule() {
    for naming in [REL, M4] {
        assert!(one(Fields::default(), naming).is_err());
    }
}

#[test]
fn an_unknown_naming_rule_raises_with_the_legal_ones() {
    assert_eq!(Naming::parse_opt(None).unwrap(), Naming::Release);
    assert_eq!(Naming::parse("m4raw").unwrap().as_str(), "m4raw");
    let e = Naming::parse("fastmri").unwrap_err().to_string();
    assert!(e.contains("'release', 'm4raw'"), "{e}");
}

fn columns<'a>(subjects: &[&'a str]) -> Columns<'a> {
    let mut c = Columns::default();
    c.set("subject_id", subjects.iter().map(|s| Some(*s)).collect())
        .unwrap();
    c
}

#[test]
fn two_spellings_of_one_subject_are_one_identity_and_one_side() {
    let cols = columns(&["Sub-01", "sub-01", " SUB-01", "c", "d", "e"]);
    let who = resolve_all(&cols, REL).unwrap();
    assert!(who[..3].iter().all(|w| w.0 == "sub-01"));
    for seed in 0..8 {
        let st = SplitStrategy::Random {
            val_fraction: 0.5,
            test_fraction: 0.0,
            group_by_identity: true,
        };
        let out = split(&cols, &st, seed, &Post::default(), REL).unwrap();
        let side = |i: usize| out.part.val.contains(&i);
        assert!(side(0) == side(1) && side(1) == side(2), "seed {seed}");
    }
}

#[test]
fn subject_lists_name_identities_in_their_stripped_casefolded_form() {
    let cols = columns(&["Sub-01", "sub-01", "Sub-02", "sub-03"]);
    let strategy = SplitStrategy::PreSplit(
        PreSplit::Subjects {
            val: &["SUB-01"],
            test: &[" sub-03 "],
        },
        SiteHold {
            test: &[],
            train: &[],
        },
    );
    let out = split(&cols, &strategy, 0, &Post::default(), REL).unwrap();
    assert_eq!(
        (out.part.train, out.part.val, out.part.test),
        (vec![2], vec![0, 1], vec![3])
    );
}

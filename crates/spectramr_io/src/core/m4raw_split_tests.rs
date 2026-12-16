//! The M4Raw parser and walker. The walker's order is the repetition number: the trees below are
//! written so that file size and creation order both run against it, and the planted size and
//! creation orders must differ from the answer, so the assertions can fail.

use super::m4raw_split::{SplitError, group_split, parse_file_id};
use std::path::{Path, PathBuf};

fn tree(tag: &str, files: &[(&str, usize)]) -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "spectramr_m4raw_split_{tag}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    for (name, size) in files {
        std::fs::write(d.join(name), vec![0u8; *size]).unwrap();
    }
    d
}

fn split(d: &Path) -> Vec<(String, String, Vec<String>)> {
    group_split(d)
        .unwrap()
        .into_iter()
        .map(|g| (g.subject, g.contrast, g.files))
        .collect()
}

fn p(id: &str) -> (String, String, String) {
    let f = parse_file_id(id);
    (f.subject, f.contrast, f.repetition)
}

fn t(a: &str, b: &str, c: &str) -> (String, String, String) {
    (a.into(), b.into(), c.into())
}

#[test]
fn names_parse_as_the_owner_does() {
    assert_eq!(p("2022061001_T101"), t("2022061001", "T1", "01"));
    assert_eq!(p("2022061001_FLAIR02"), t("2022061001", "FLAIR", "02"));
    assert_eq!(p("a_b_T203"), t("a_b", "T2", "03"));
    assert_eq!(p("a_01"), t("a", "", "01"));
    assert_eq!(p("_T101"), t("_T1", "", "01"));
    assert_eq!(p("T101"), t("T1", "", "01"));
    assert_eq!(p("odd"), t("odd", "", ""));
    assert_eq!(p("ab"), t("ab", "", ""));
    assert_eq!(p("1"), t("1", "", ""));
    assert_eq!(p(""), t("", "", ""));
    assert_eq!(p("2022061001_T1x1"), t("2022061001_T1x1", "", ""));
    assert_eq!(p("2022061001_T1_1"), t("2022061001_T1_1", "", ""));
    assert_eq!(p("é_T101"), t("é", "T1", "01"));
    assert_eq!(p("é_T1éé"), t("é_T1éé", "", ""));
}

#[test]
fn repetitions_are_ordered_by_number_not_size_or_creation() {
    // 03 is the smallest and written first; 01 the largest and written last.
    let d = tree(
        "rep",
        &[("s_T103.h5", 10), ("s_T102.h5", 500), ("s_T101.h5", 9000)],
    );
    let got = split(&d);
    assert_eq!(
        got,
        vec![(
            "s".into(),
            "T1".into(),
            vec!["s_T101.h5".into(), "s_T102.h5".into(), "s_T103.h5".into()]
        )]
    );
    // planted: the size order is what this tree was built to separate from the answer.
    let mut by_size: Vec<_> = got[0].2.clone();
    by_size.sort_by_key(|n| std::fs::metadata(d.join(n)).unwrap().len());
    assert_ne!(by_size, got[0].2);
}

#[test]
fn groups_come_in_name_order_and_non_h5_files_are_ignored() {
    let d = tree(
        "groups",
        &[
            ("b_T201.h5", 1),
            ("a_FLAIR02.h5", 1),
            ("a_T102.h5", 1),
            ("a_FLAIR01.h5", 1),
            ("a_T101.h5", 1),
            ("notes.txt", 1),
            ("a_T103.h5.bak", 1),
            ("b_T202.h5", 1),
        ],
    );
    let got = split(&d);
    let keys: Vec<_> = got.iter().map(|g| (g.0.as_str(), g.1.as_str())).collect();
    assert_eq!(keys, [("a", "FLAIR"), ("a", "T1"), ("b", "T2")]);
    assert_eq!(got[1].2, ["a_T101.h5", "a_T102.h5"]);
}

#[test]
fn bad_names_and_empty_directories_raise_the_owners_messages() {
    let d = tree("bad", &[("odd.h5", 1)]);
    match group_split(&d) {
        Err(SplitError::Other(e)) => {
            assert!(format!("{e:?}").contains("odd.h5 is not <subject>_<contrast><NN>.h5"))
        }
        other => panic!("{other:?}"),
    }
    let d = tree("avg", &[("s_T100.h5", 1), ("s_T101.h5", 1)]);
    match group_split(&d) {
        Err(SplitError::Other(e)) => {
            assert!(
                format!("{e:?}")
                    .contains("s_T100.h5 is already an average; pass the acquired split")
            );
        }
        other => panic!("{other:?}"),
    }
    let d = tree("empty", &[("x.txt", 1)]);
    assert!(matches!(group_split(&d), Err(SplitError::NoFiles(_))));
    assert!(matches!(
        group_split(&d.join("missing")),
        Err(SplitError::NoFiles(_))
    ));
}

#[test]
fn only_the_release_form_names_a_patient() {
    for ok in ["2022061001_T101", "2022061001_FLAIR02", "2022061001_GRE01"] {
        assert_eq!(parse_file_id(ok).release_patient(), Some(&ok[..10]), "{ok}");
    }
    for bad in [
        "2022061001_T101x",
        "022061001_T101",
        "20220610011_T101",
        "2022061001_PD01",
        "2022061001_T1",
        "file_brain_AXT1_201_6002717",
        "sub-0001_ses-01",
        "٢٠٢٢٠٦١٠٠١٠_T101",
        "",
    ] {
        assert_eq!(parse_file_id(bad).release_patient(), None, "{bad}");
    }
}

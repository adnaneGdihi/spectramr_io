use super::Overlap;
use super::identity::Columns;
use super::naming::Naming;
use super::presplit::PreSplit;
use super::strategy::{Post, SplitStrategy, split};

const SUBJECTS: [&str; 6] = ["a", "a", "b", "c", "c", "d"];
const SITES: [&str; 6] = ["x", "x", "y", "z", "z", "z"];

fn table() -> Columns<'static> {
    let paths: Vec<String> = (0..6).map(|i| format!("r{i}.h5")).collect();
    let paths: &'static [String] = Box::leak(paths.into_boxed_slice());
    let mut c = Columns::default();
    c.set("subject_id", SUBJECTS.iter().map(|s| Some(*s)).collect())
        .unwrap();
    c.set(
        "primary_path",
        paths.iter().map(|s| Some(s.as_str())).collect(),
    )
    .unwrap();
    c.set("site", SITES.iter().map(|s| Some(*s)).collect())
        .unwrap();
    c
}

fn indices<'a>(val: &'a [usize], test: &'a [usize], allow_overlap: bool) -> PreSplit<'a> {
    PreSplit::Indices {
        val,
        test,
        allow_overlap,
    }
}

type Out = (Vec<usize>, Vec<usize>, Vec<usize>, Option<Overlap>);

fn run(
    pre: PreSplit<'_>,
    test_sites: &[&str],
    train_sites: &[&str],
    post: &Post,
) -> Result<Out, String> {
    let sites = super::sitehold::SiteHold {
        test: test_sites,
        train: train_sites,
    };
    split(
        &table(),
        &SplitStrategy::PreSplit(pre, sites),
        0,
        post,
        Naming::default(),
    )
    .map(|s| (s.part.train, s.part.val, s.part.test, s.overlap))
    .map_err(|e| e.to_string())
}

#[test]
fn an_overlapping_index_pre_split_is_refused_unless_it_allows_it() {
    let e = run(indices(&[1], &[], false), &[], &[], &Post::default()).unwrap_err();
    assert!(
        e.contains("1 subject(s)") && e.contains("patient-level"),
        "{e}"
    );
    let (train, val, test, overlap) =
        run(indices(&[1], &[], true), &[], &[], &Post::default()).unwrap();
    assert_eq!((train, val, test), (vec![0, 2, 3, 4, 5], vec![1], vec![]));
    assert_eq!(
        overlap,
        Some(Overlap {
            subjects: 1,
            files: 0
        })
    );
}

#[test]
fn a_disjoint_allowed_split_reports_zero_and_a_default_one_reports_nothing() {
    let (.., o) = run(indices(&[2], &[5], true), &[], &[], &Post::default()).unwrap();
    assert_eq!(o, Some(Overlap::default()));
    let (.., o) = run(indices(&[2], &[5], false), &[], &[], &Post::default()).unwrap();
    assert_eq!(o, None);
}

#[test]
fn allowing_overlap_still_refuses_a_repeated_index() {
    let e = run(indices(&[2], &[2], true), &[], &[], &Post::default()).unwrap_err();
    assert!(e.contains("more than once"), "{e}");
}

#[test]
fn test_sites_compose_with_a_pre_split_in_one_call() {
    // z = records 3, 4, 5 become test; the pre-split's val {2} stays.
    let (train, val, test, _) =
        run(indices(&[2], &[], false), &["z"], &[], &Post::default()).unwrap();
    assert_eq!((train, val, test), (vec![0, 1], vec![2], vec![3, 4, 5]));
}

#[test]
fn a_test_site_that_holds_a_pre_split_val_record_is_refused() {
    let e = run(indices(&[4], &[], false), &["z"], &[], &Post::default()).unwrap_err();
    assert!(e.contains("record 4") && e.contains("test site"), "{e}");
}

#[test]
fn train_sites_with_test_sites_is_refused_and_train_sites_alone_drops_other_train_records() {
    let e = run(indices(&[], &[], false), &["z"], &["x"], &Post::default()).unwrap_err();
    assert!(e.contains("train_sites and test_sites"), "{e}");
    let (train, val, test, _) = run(
        indices(&[2], &[5], false),
        &[],
        &["x", "y"],
        &Post::default(),
    )
    .unwrap();
    assert_eq!((train, val, test), (vec![0, 1], vec![2], vec![5]));
}

#[test]
fn site_values_must_exist_and_be_folded() {
    let e = run(indices(&[], &[], false), &["q"], &[], &Post::default()).unwrap_err();
    assert!(e.contains("\"q\""), "{e}");
    let e = run(indices(&[], &[], false), &["Z"], &[], &Post::default()).unwrap_err();
    assert!(e.contains("case-folded"), "{e}");
}

#[test]
fn few_shot_and_a_train_cap_still_refuse_each_other_after_a_pre_split() {
    let post = Post {
        few_shot: Some((2, 1)),
        caps: [Some(1), None, None],
    };
    let e = run(indices(&[5], &[], false), &["z"], &[], &post).unwrap_err();
    assert!(e.contains("few_shot"), "{e}");
}

#[test]
fn select_runs_after_the_site_hold_out_in_the_same_call() {
    let post = Post {
        few_shot: None,
        caps: [Some(1), None, Some(1)],
    };
    // test = z (records 3, 4, 5: subjects c, d) capped to subject c; train a, a, b capped to a.
    let (train, _, test, _) = run(indices(&[], &[], false), &["z"], &[], &post).unwrap();
    assert_eq!((train, test), (vec![0, 1], vec![3, 4]));
}

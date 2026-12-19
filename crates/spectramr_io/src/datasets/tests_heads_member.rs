//! Member-scoped heads (`Head.member`), each rule with a planted violation: a head scoped to a
//! member the kind does not have, and a scoped head on a one-family row, are table faults (that the
//! shipped table has none is `tests_heads`). A kind lists every member's heads; each serves its own.

use super::heads::Head;
use super::retired::RETIRED;
use super::sources::{Make, SOURCES, head, table_fault};

const fn scoped(member: &'static str) -> Head {
    Head {
        stage: "RepetitionAverage",
        options: &[],
        fixed: &[],
        per_arm: &[],
        member: Some(member),
    }
}

static UNKNOWN: [Head; 1] = [scoped("not_a_member")];
static MERGED: [Head; 1] = [scoped("merged")];

#[test]
fn a_head_scoped_to_an_unknown_member_is_a_table_fault() {
    let mut rows = SOURCES.to_vec();
    let at = rows.iter().position(|r| r.name == "m4raw_group").unwrap();
    rows[at].head = &UNKNOWN;
    let fault = table_fault(&rows, RETIRED).expect("an unknown member is a table fault");
    assert!(
        fault.contains(
            "source \"m4raw_group\" head stage \"RepetitionAverage\" is scoped to member \
             \"not_a_member\", which the source does not have"
        ),
        "{fault}"
    );
}

#[test]
fn a_member_scoped_head_on_a_one_family_row_is_a_table_fault() {
    let mut rows = SOURCES.to_vec();
    let at = rows
        .iter()
        .position(|r| matches!(r.make, Make::One(_)))
        .unwrap();
    rows[at].head = &MERGED;
    let fault = table_fault(&rows, RETIRED).expect("a scoped head on one family is a fault");
    assert!(
        fault.contains("is scoped to member \"merged\", which the source does not have"),
        "{fault}"
    );
}

#[test]
fn each_member_serves_its_heads_and_the_kind_lists_all() {
    let stages = |name: &str| {
        head(name)
            .unwrap()
            .iter()
            .map(|h| h.stage)
            .collect::<Vec<_>>()
    };
    let member = |m: &str| {
        (head("m4raw_group").unwrap().iter())
            .filter(|h| h.serves(Some(m)))
            .map(|h| h.stage)
            .collect::<Vec<_>>()
    };
    assert_eq!(member("merged"), vec!["RepetitionAverage"]);
    let coil = "CoilCombineTransform";
    assert_eq!(
        stages("m4raw_group"),
        vec![
            "RepetitionAverage",
            "RepetitionRegister",
            "RepetitionTarget",
            "FederatedPair",
            "RepetitionLayout",
            coil,
            coil,
            "ConcatRole",
            "ContrastViews",
            "AcquiredNoisePower",
            "RepetitionRegister",
            coil,
            "ConcatRole"
        ]
    );
    let repetitions = [
        "RepetitionRegister",
        "RepetitionTarget",
        "FederatedPair",
        "RepetitionLayout",
        coil,
    ];
    assert_eq!(member("repetitions"), repetitions);
    assert_eq!(
        member("contrasts"),
        vec![coil, "ConcatRole", "ContrastViews"]
    );
    assert_eq!(
        member("repetitions_x_contrasts"),
        vec![
            "AcquiredNoisePower",
            "RepetitionRegister",
            coil,
            "ConcatRole"
        ]
    );
}

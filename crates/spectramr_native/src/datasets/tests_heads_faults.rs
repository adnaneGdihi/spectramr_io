//! The table faults a row's heads raise through the table: a head mapping an index option its
//! source does not list (read but never advertised), and `table_fault` reporting a row's head
//! fault, each with a planted violation.

use super::super::sample::args::{Spec, Ty};
use super::heads::{Head, heads_fault};
use super::kinds::ALIASES;
use super::options::req;
use super::sources::{SOURCES, table_fault};

static PROBE: Spec = Spec {
    name: "probe",
    options: &[req("n", Ty::Int)],
};

#[test]
fn a_mapped_index_option_the_source_does_not_list_is_a_table_fault() {
    let unlisted = [Head {
        stage: "ZNormalization",
        options: &[("masked", "not_an_option_of_probe")],
        fixed: &[],
        per_arm: &[],
        member: None,
    }];
    let fault = heads_fault("probe", &PROBE, &unlisted).unwrap();
    assert!(
        fault.contains(
            "head stage \"ZNormalization\" maps index option \"not_an_option_of_probe\", which \
             the source does not list"
        ),
        "{fault}"
    );
}

#[test]
fn table_fault_reports_a_rows_head_fault() {
    let mut rows = SOURCES.to_vec();
    rows[0].head = &[
        Head {
            stage: "ZNormalization",
            options: &[],
            fixed: &[],
            per_arm: &[],
            member: None,
        },
        Head {
            stage: "ZNormalization",
            options: &[],
            fixed: &[],
            per_arm: &[],
            member: None,
        },
    ];
    let fault = table_fault(&rows, ALIASES).expect("a duplicated head is a table fault");
    assert!(
        fault.contains(&format!(
            "source {:?} declares head stage \"ZNormalization\" twice",
            rows[0].name
        )),
        "{fault}"
    );
    rows[0].head = &[Head {
        stage: "ZNormalization",
        options: &[("masked", "not_an_option")],
        fixed: &[],
        per_arm: &[],
        member: None,
    }];
    let fault = table_fault(&rows, ALIASES).expect("an unlisted mapped option is a table fault");
    assert!(
        fault.contains("maps index option \"not_an_option\""),
        "{fault}"
    );
}

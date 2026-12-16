//! Planted violations of the precision gate (`precision_tests`): one per rule and per shape the
//! rule reads, each turning its check red, and a compliant twin that stays green.

use super::precision_scan::{Spec, case_rows, heads_rows};
use super::precision_tests::Class::{Bitwise, RelPeak, UlpBound};
use super::precision_tests::{
    Class, Open, Row, acos_findings, closure, evidence_findings, implies, table_findings,
};

const EV: &str = "t.py";
const ROWS: &[Row] = &[("stage:A", Bitwise, EV), ("stage:B", RelPeak(2e-6), EV)];
const OPEN: &[Open] = &[("stage:C", "no parity test")];

fn cuda(names: &[&str]) -> Vec<String> {
    names.iter().map(|n| n.to_string()).collect()
}

#[test]
fn the_compliant_table_is_green() {
    let all = cuda(&["stage:A", "stage:B", "stage:C"]);
    assert!(closure(ROWS, OPEN, 1, &all).is_empty());
}

#[test]
fn a_missing_row_goes_red() {
    let all = cuda(&["stage:A", "stage:B", "stage:C", "stage:New"]);
    assert_eq!(closure(ROWS, OPEN, 1, &all), ["missing row: stage:New"]);
}

#[test]
fn a_duplicate_row_goes_red_within_and_across_the_lists() {
    let all = cuda(&["stage:A", "stage:B", "stage:C"]);
    let rows: &[Row] = &[ROWS[0], ROWS[1], ("stage:A", Bitwise, EV)];
    assert_eq!(closure(rows, OPEN, 1, &all), ["duplicate row: stage:A"]);
    let open: &[Open] = &[OPEN[0], ("stage:B", "also open")];
    assert_eq!(closure(ROWS, open, 2, &all), ["duplicate row: stage:B"]);
}

#[test]
fn a_stale_row_for_a_removed_kind_goes_red() {
    let all = cuda(&["stage:A", "stage:C"]);
    assert_eq!(
        closure(ROWS, OPEN, 1, &all),
        ["stale row (no CUDA path): stage:B"]
    );
}

#[test]
fn undetermined_past_its_ceiling_or_without_a_reason_goes_red() {
    let all = cuda(&["stage:A", "stage:B", "stage:C"]);
    assert_eq!(
        closure(ROWS, OPEN, 0, &all),
        ["1 UNDETERMINED rows over the ceiling of 0"]
    );
    let open: &[Open] = &[("stage:C", " ")];
    assert_eq!(
        closure(ROWS, open, 1, &all),
        ["UNDETERMINED stage:C has no reason"]
    );
}

#[test]
fn an_acos_dependent_op_declared_bitwise_goes_red() {
    let stages = ["DoubleAngleB1", "PhysicsInformedMasking"];
    // The shipped shape: the name passed to a macro, never called by name in the file.
    let b1 = "// DoubleAngleB1: acos per pixel\n    B1_BODY(float, rt_acosf)\n";
    let files = vec![("subject/b1.cu".to_string(), b1.to_string())];
    for other in [
        "y = rt_acosf (q); // DoubleAngleB1\n",
        "auto f = &rt_acosf; // DoubleAngleB1\n",
    ] {
        let one = vec![("subject/x.cu".to_string(), other.to_string())];
        assert_eq!(
            acos_findings(&one, &[("stage:DoubleAngleB1", Bitwise, EV)], &stages).len(),
            1
        );
    }
    let bad: &[Row] = &[("stage:DoubleAngleB1", Bitwise, EV)];
    assert_eq!(
        acos_findings(&files, bad, &stages),
        [
            "stage:DoubleAngleB1 calls CUDA's acosf (subject/b1.cu) but is declared Some(Bitwise), not UlpBound"
        ]
    );
    let rel: &[Row] = &[("stage:DoubleAngleB1", RelPeak(1e-6), EV)];
    assert_eq!(acos_findings(&files, rel, &stages).len(), 1);
    assert_eq!(
        acos_findings(&files, &[], &stages).len(),
        1,
        "an undeclared caller"
    );
    let ok: &[Row] = &[("stage:DoubleAngleB1", UlpBound(2), EV)];
    assert!(acos_findings(&files, ok, &stages).is_empty());
}

#[test]
fn an_unattributed_acos_caller_goes_red_and_the_owner_and_comments_do_not() {
    let stages = ["DoubleAngleB1"];
    let files = vec![
        (
            "subject/k.cu".to_string(),
            "float v = rt_acosf(x);\n".to_string(),
        ),
        (
            "runtime/acos.cu".to_string(),
            "float rt_acosf(float x) { return acosf(x); }\n".to_string(),
        ),
        (
            "subject/c.cu".to_string(),
            "// DoubleAngleB1 used rt_acosf(x) once\n".to_string(),
        ),
        (
            "subject/d.cu".to_string(),
            "float v = my_rt_acosf(x); // DoubleAngleB1\n".to_string(),
        ),
    ];
    assert_eq!(
        acos_findings(&files, &[], &stages),
        ["subject/k.cu calls rt_acosf but names no CUDA stage"]
    );
}

#[test]
fn a_case_table_looser_than_the_declaration_goes_red() {
    let held = |c: Class| vec![("stage:B".to_string(), c)];
    assert_eq!(
        table_findings(&held(RelPeak(2e-5)), ROWS, OPEN),
        ["stage:B is declared RelPeak(2e-6) but a case table holds it only at RelPeak(2e-5)"]
    );
    assert_eq!(
        table_findings(&held(UlpBound(1)), &[("stage:B", Bitwise, EV)], OPEN).len(),
        1
    );
    assert_eq!(
        table_findings(&held(UlpBound(2)), &[("stage:B", RelPeak(1e-7), EV)], OPEN).len(),
        1
    );
    assert_eq!(
        table_findings(&held(RelPeak(0.0)), &[("stage:B", Bitwise, EV)], OPEN).len(),
        1
    );
    for ok in [Bitwise, RelPeak(2e-6), RelPeak(1e-6), UlpBound(1)] {
        assert!(table_findings(&held(ok), ROWS, OPEN).is_empty(), "{ok:?}");
    }
    let open = vec![("stage:C".to_string(), Bitwise)];
    assert_eq!(
        table_findings(&open, ROWS, OPEN),
        ["stage:C is UNDETERMINED but a case table holds it at Bitwise"]
    );
    let typo = vec![("stage:Typo".to_string(), Bitwise)];
    assert_eq!(
        table_findings(&typo, ROWS, OPEN),
        ["a case table names stage:Typo, which has no row"]
    );
}

#[test]
fn the_class_order_is_the_implication_order() {
    assert!(implies(Bitwise, RelPeak(0.0)) && implies(UlpBound(1), UlpBound(2)));
    assert!(!implies(UlpBound(3), UlpBound(2)) && !implies(RelPeak(1e-6), UlpBound(100)));
    assert!(implies(UlpBound(2), RelPeak(2.4e-7)) && !implies(UlpBound(2), RelPeak(2.3e-7)));
}

const PARITY: &str = "GAMMA_ULP = 1\nACOS_B1_ULP = 2\n";
const DEGRADE: Spec = Spec {
    file: "d.py",
    degrade: true,
    zero_bitwise: false,
    ulp: None,
};
const STAGE: Spec = Spec {
    file: "s.py",
    degrade: false,
    zero_bitwise: true,
    ulp: Some("GAMMA_ULP"),
};

#[test]
fn the_reader_takes_a_tuple_header_a_source_column_and_nested_dicts() {
    let src = "REG, CORE, SEED = \"physics_registry\", \"core_library\", 7\nCASES = [\n    \
               (REG, \"spike\", {\"a\": 1, \"b\": (2, 3)}, 0.6, 2e-5),  # a comment, (x, y]\n    \
               (CORE, \"motion\", {}, 0.0, 0.0),\n]\n\n@GPU\n@pytest.mark.parametrize(\
               (\"source\", \"axis\", \"opts\", \"theta\", \"rtol\"), CASES, ids=str)\ndef t(): pass\n";
    let rows = case_rows(&DEGRADE, src, PARITY).expect("readable");
    assert_eq!(
        rows,
        [
            ("degrade:physics_registry/spike".to_string(), RelPeak(2e-5)),
            ("degrade:core_library/motion".to_string(), RelPeak(0.0)),
        ]
    );
}

#[test]
fn the_reader_takes_a_string_header_multiline_rows_a_file_source_and_ulp() {
    let deg = "REG, SEED = \"physics_registry\", 1\nCASES = [\n    (\"gibbs\",\n     {}, 0.5, 1e-6),\n]\n\
               @pytest.mark.parametrize((\"axis\", \"opts\", \"theta\", \"rtol\"), CASES)\n";
    assert_eq!(
        case_rows(&DEGRADE, deg, PARITY).expect("readable")[0].0,
        "degrade:physics_registry/gibbs"
    );
    let st = "CASES = [\n    (\"Gamma\", (0.7,), \"ulp\", 0.0),\n    (\"Noise\", (0.1,\n      0.3), 0.0, 0.0),\n    \
              (\"Spike\", [{\"i\": 2.0}], 2e-5, 0.0),\n]  # fmt: skip\n\
              @pytest.mark.parametrize(\"name,args,tol,shift\", CASES)\n";
    let rows: Vec<Class> = case_rows(&STAGE, st, PARITY)
        .expect("readable")
        .into_iter()
        .map(|r| r.1)
        .collect();
    assert_eq!(rows, [UlpBound(1), Bitwise, RelPeak(2e-5)]);
}

#[test]
fn an_unreadable_table_is_an_error_not_a_skip() {
    let header = "@pytest.mark.parametrize(\"name,args,tol\", CASES)\n";
    let expr = format!("CASES = [(\"A\", (), 2 * EPS)]\n{header}");
    assert!(
        case_rows(&STAGE, &expr, PARITY)
            .unwrap_err()
            .contains("unread tolerance")
    );
    let short = format!("CASES = [(\"A\", 0.0)]\n{header}");
    assert!(
        case_rows(&STAGE, &short, PARITY)
            .unwrap_err()
            .contains("2 fields under 3")
    );
    assert!(
        case_rows(&STAGE, "CASES = [(\"A\", (), 0.0)]\n", PARITY)
            .unwrap_err()
            .contains("no parametrize")
    );
    assert!(
        case_rows(&STAGE, &format!("CASES = []\n{header}"), PARITY)
            .unwrap_err()
            .contains("empty")
    );
    let two = "A, B = \"physics_registry\", \"core_library\"\nCASES = [(\"x\", 0.1)]\n\
               @pytest.mark.parametrize((\"axis\", \"rtol\"), CASES)\n";
    assert!(
        case_rows(&DEGRADE, two, PARITY)
            .unwrap_err()
            .contains("no source")
    );
    let gamma = format!("CASES = [(\"G\", (), \"ulp\")]\n{header}");
    assert!(
        case_rows(&STAGE, &gamma, "")
            .unwrap_err()
            .contains("GAMMA_ULP")
    );
}

#[test]
fn the_reader_takes_the_heads_tables_over_several_lines() {
    let src = "BITWISE = {\"A\", \"B\",\n           \"C\"}  # fmt: skip\n\n# ulps\nTOLERANCE = {\"D\": 1,\n    \"E\": 2}\n\
               ATOL = {\"F\": 2e-6}\n";
    let rows = heads_rows(src).expect("readable");
    let want = [
        ("A", Bitwise),
        ("B", Bitwise),
        ("C", Bitwise),
        ("D", UlpBound(1)),
        ("E", UlpBound(2)),
        ("F", RelPeak(2e-6)),
    ];
    assert_eq!(rows, want.map(|(n, c)| (format!("stage:{n}"), c)));
    assert!(
        heads_rows("BITWISE = {\"A\"}\nTOLERANCE = {}\n")
            .unwrap_err()
            .contains("no ATOL")
    );
    assert!(heads_rows("BITWISE = {X}\nTOLERANCE = {}\nATOL = {}\n").is_err());
}

#[test]
fn evidence_that_is_absent_or_does_not_name_the_op_goes_red() {
    let rows: &[Row] = &[
        ("stage:Pad", Bitwise, "a.py"),
        ("degrade:twin_native/b1", RelPeak(5e-5), "b.py"),
    ];
    let read = |f: &str| match f {
        "a.py" => Some("gpu_stage.stage(\"CropOrPad\", x)\n".to_string()),
        _ => None,
    };
    assert_eq!(
        evidence_findings(rows, read),
        [
            "stage:Pad: evidence tests/a.py does not name Pad",
            "degrade:twin_native/b1: evidence tests/b.py does not exist"
        ]
    );
    let named = |_: &str| Some("[\"Pad\", \"b1\"]\n".to_string());
    assert!(evidence_findings(rows, named).is_empty());
}

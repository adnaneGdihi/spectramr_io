//! The per-op precision gate: every CUDA op (the set `coverage_tests` holds to a host op) has
//! exactly one row in `precision_table.rs`, declaring how close the device is to the host, or a
//! row in `UNDETERMINED`, whose length only falls. The declaration is held three ways:
//! - no device-parity case table (`precision_scan`) holds an op looser than its declared class;
//! - an op whose kernel calls CUDA's `acosf` (`rt_acosf`, the 2026-12-12 ruling) is `UlpBound`;
//! - a row's evidence file exists and names the op.
//!
//! Each rule has a planted violation in `precision_plants`.

use super::precision_scan::{Spec, case_rows, heads_rows};
use super::source_gates::{lines_naming, names, sources};
use super::{coverage_tests, subject};
use std::path::{Path, PathBuf};

/// How close the device output is to the host's, in the parity test's own measure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Class {
    /// Byte for byte, NaN payloads and signed zeros included.
    Bitwise,
    /// Within `n` float32 ulp per lane; NaN bytes and infinities exact.
    UlpBound(u32),
    /// `max |device - host| <= x * max |host|` over the finite values; non-finite lanes where the
    /// host has them. `RelPeak(0.0)` is equal values: signed zeros are not held.
    RelPeak(f64),
}

use Class::{Bitwise, RelPeak, UlpBound};

include!("precision_table.rs");

/// [`PRECISION`] and the solver lanes' rows, which each lane keeps in its own file.
fn precision() -> Vec<Row> {
    let lanes = super::solvers::precision();
    PRECISION.iter().copied().chain(lanes).collect()
}

/// Whether an op held at `test` is held at least as strictly as `declared`.
pub(super) fn implies(test: Class, declared: Class) -> bool {
    match (test, declared) {
        (Bitwise, _) => true,
        (UlpBound(m), UlpBound(n)) => m <= n,
        // An ulp of a float32 x is at most eps32 |x|, and |x| is at most the peak.
        (UlpBound(m), RelPeak(x)) => f64::from(m) * f64::from(f32::EPSILON) <= x,
        (RelPeak(r), RelPeak(x)) => r <= x,
        _ => false,
    }
}

pub(super) type Row = (&'static str, Class, &'static str);
pub(super) type Open = (&'static str, &'static str);

/// Rows missing, repeated, stale (no CUDA path), or past the `UNDETERMINED` ceiling.
pub(super) fn closure(rows: &[Row], open: &[Open], ceiling: usize, cuda: &[String]) -> Vec<String> {
    let mut bad = Vec::new();
    let all: Vec<&str> = rows
        .iter()
        .map(|r| r.0)
        .chain(open.iter().map(|o| o.0))
        .collect();
    for c in cuda {
        if !all.contains(&c.as_str()) {
            bad.push(format!("missing row: {c}"));
        }
    }
    for (i, n) in all.iter().enumerate() {
        if all[..i].contains(n) {
            bad.push(format!("duplicate row: {n}"));
        }
        if !cuda.iter().any(|c| c == n) {
            bad.push(format!("stale row (no CUDA path): {n}"));
        }
    }
    for (n, why) in open {
        if why.trim().is_empty() {
            bad.push(format!("UNDETERMINED {n} has no reason"));
        }
    }
    if open.len() > ceiling {
        bad.push(format!(
            "{} UNDETERMINED rows over the ceiling of {ceiling}",
            open.len()
        ));
    }
    bad
}

fn declared(rows: &[Row], op: &str) -> Option<Class> {
    rows.iter().find(|r| r.0 == op).map(|r| r.1)
}

/// Case-table rows (`precision_scan`) that hold an op looser than its row, name an op with no
/// row, or hold an `UNDETERMINED` one (which is then determinable).
pub(super) fn table_findings(held: &[(String, Class)], rows: &[Row], open: &[Open]) -> Vec<String> {
    let mut bad = Vec::new();
    for (op, t) in held {
        match declared(rows, op) {
            Some(d) if !implies(*t, d) => bad.push(format!(
                "{op} is declared {d:?} but a case table holds it only at {t:?}"
            )),
            Some(_) => {}
            None if open.iter().any(|o| o.0 == op) => bad.push(format!(
                "{op} is UNDETERMINED but a case table holds it at {t:?}"
            )),
            None => bad.push(format!("a case table names {op}, which has no row")),
        }
    }
    bad
}

/// Device sources `(path, text)` whose code names `rt_acosf` (outside its owner, `runtime/acos`),
/// as a call or as a macro argument (`B1_BODY(float, rt_acosf)`): each CUDA stage the file names
/// must be declared `UlpBound`, and a file that names none is unattributed.
pub(super) fn acos_findings(
    files: &[(String, String)],
    rows: &[Row],
    stages: &[&str],
) -> Vec<String> {
    let mut bad = Vec::new();
    for (rel, src) in files {
        if rel.starts_with("runtime/acos") || lines_naming(src, "rt_acosf", false).is_empty() {
            continue;
        }
        let named: Vec<&&str> = stages.iter().filter(|s| names(src, s, false)).collect();
        if named.is_empty() {
            bad.push(format!("{rel} calls rt_acosf but names no CUDA stage"));
        }
        for s in named {
            let op = format!("stage:{s}");
            match declared(rows, &op) {
                Some(UlpBound(_)) => {}
                d => bad.push(format!(
                    "{op} calls CUDA's acosf ({rel}) but is declared {d:?}, not UlpBound"
                )),
            }
        }
    }
    bad
}

/// Rows whose evidence file is absent from `tests/` or does not name the op.
pub(super) fn evidence_findings(
    rows: &[Row],
    read: impl Fn(&str) -> Option<String>,
) -> Vec<String> {
    let mut bad = Vec::new();
    for (op, _, file) in rows {
        let name = op.rsplit(['/', ':']).next().unwrap_or(op);
        match read(file) {
            None => bad.push(format!("{op}: evidence tests/{file} does not exist")),
            Some(src) if !names(&src, name, false) => {
                bad.push(format!("{op}: evidence tests/{file} does not name {name}"))
            }
            Some(_) => {}
        }
    }
    bad
}

/// The case tables the gate reads, each with how its tolerance column reads.
pub(super) const TABLES: [Spec; 6] = {
    const fn s(
        file: &'static str,
        degrade: bool,
        zero_bitwise: bool,
        ulp: Option<&'static str>,
    ) -> Spec {
        Spec {
            file,
            degrade,
            zero_bitwise,
            ulp,
        }
    }
    [
        s("test_degrade_cuda.py", true, false, None),
        s("test_degrade_cuda_core.py", true, false, None),
        s("test_degrade_cuda_kspace.py", true, false, None),
        s("test_degrade_cuda_phys.py", true, false, None),
        s("test_transform_cuda.py", false, true, None),
        s(
            "test_transform_cuda_intensity.py",
            false,
            true,
            Some("GAMMA_ULP"),
        ),
    ]
};

fn tests_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests")
}

fn read_test(file: &str) -> Option<String> {
    std::fs::read_to_string(tests_dir().join(file)).ok()
}

/// Every row any case table holds, or the first table the reader cannot read.
pub(super) fn held() -> Result<Vec<(String, Class)>, String> {
    let need = |f: &str| read_test(f).ok_or(format!("tests/{f} is missing"));
    let parity = need("_device_parity.py")?;
    let mut out = heads_rows(&need("_heads_cases.py")?)?;
    for spec in &TABLES {
        out.extend(case_rows(spec, &need(spec.file)?, &parity)?);
    }
    Ok(out)
}

#[test]
fn every_cuda_op_has_exactly_one_precision_row() {
    let bad = closure(
        &precision(),
        UNDETERMINED,
        UNDETERMINED_CEILING,
        &coverage_tests::cuda_ops(),
    );
    let count = |f: fn(&Class) -> bool| precision().iter().filter(|r| f(&r.1)).count();
    eprintln!(
        "precision rows: {} Bitwise, {} UlpBound, {} RelPeak, {} UNDETERMINED",
        count(|c| *c == Bitwise),
        count(|c| matches!(c, UlpBound(_))),
        count(|c| matches!(c, RelPeak(_))),
        UNDETERMINED.len()
    );
    assert!(bad.is_empty(), "{bad:#?}");
}

#[test]
fn no_case_table_holds_an_op_looser_than_its_declared_class() {
    let held = held().unwrap_or_else(|e| panic!("the case-table reader failed: {e}"));
    let bad = table_findings(&held, &precision(), UNDETERMINED);
    let checked = precision()
        .iter()
        .filter(|r| held.iter().any(|h| h.0 == r.0))
        .count();
    eprintln!(
        "{checked} of {} declared rows held by a case table",
        precision().len()
    );
    assert!(bad.is_empty(), "{bad:#?}");
}

#[test]
fn an_op_that_calls_cuda_acosf_is_declared_ulp_bound() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/backend/cuda");
    let mut paths = Vec::new();
    sources(&root, &mut paths);
    let files: Vec<(String, String)> = paths
        .iter()
        .map(|p| {
            let rel = p
                .strip_prefix(&root)
                .unwrap_or(p)
                .to_string_lossy()
                .replace('\\', "/");
            (
                rel,
                std::fs::read_to_string(p).expect("read a device source"),
            )
        })
        .collect();
    let callers = files.iter().filter(|(r, s)| {
        !r.starts_with("runtime/acos") && !lines_naming(s, "rt_acosf", false).is_empty()
    });
    assert!(
        callers.count() > 0,
        "no rt_acosf caller outside runtime/acos"
    );
    let bad = acos_findings(&files, &precision(), &subject::names());
    assert!(bad.is_empty(), "{bad:#?}");
}

#[test]
fn every_row_names_evidence_that_names_its_op() {
    let bad = evidence_findings(&precision(), read_test);
    assert!(bad.is_empty(), "{bad:#?}");
}

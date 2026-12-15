//! The CUDA coverage gate (ruling 2026-12-11: every feature has a CPU and a CUDA path). Every
//! host stage kind and every ported degradation is either run by the CUDA backend or listed in
//! [`MISSING`] with a reason. The list is a ratchet: a listed op that gains a CUDA path must leave
//! it (the test fails on a stale row), and its length may never exceed [`CEILING`], which only
//! moves down. A new host op without a CUDA path fails until it is listed, and listing it means
//! raising the ceiling in the same diff, in plain view of the reviewer.

use super::{degrade, subject};
use crate::degrade::table::{Source, Status, listing};
use crate::transforms::stage_kinds::STAGES;

include!("coverage_missing.rs");

/// The host ops: `stage:<kind>` for every stage kind, `degrade:<source>/<name>` for every
/// ported degradation.
fn host_ops() -> Vec<String> {
    let mut v: Vec<String> = STAGES.iter().map(|r| format!("stage:{}", r.name)).collect();
    v.extend(
        listing()
            .into_iter()
            .filter(|l| l.status == Status::Ported)
            .map(|l| format!("degrade:{}/{}", l.source.label(), l.name)),
    );
    v
}

/// The CUDA ops, keyed as [`host_ops`] keys them (the set `precision_tests` covers too).
pub(super) fn cuda_ops() -> Vec<String> {
    let mut v: Vec<String> = subject::names()
        .into_iter()
        .map(|n| format!("stage:{n}"))
        .collect();
    v.extend(
        degrade::names()
            .into_iter()
            .map(|(s, n)| format!("degrade:{}/{n}", s)),
    );
    v
}

#[test]
fn every_host_op_has_a_cuda_path_or_a_listed_reason() {
    let (host, cuda) = (host_ops(), cuda_ops());
    let unlisted: Vec<&String> = host
        .iter()
        .filter(|h| !cuda.contains(h) && !MISSING.iter().any(|(m, _)| m == h))
        .collect();
    let ported = host.iter().filter(|h| cuda.contains(h)).count();
    eprintln!("CUDA coverage: {ported} of {} host ops", host.len());
    for h in &host {
        let s = if cuda.contains(h) {
            "cuda"
        } else {
            "host only"
        };
        eprintln!("  {h:<60} {s}");
    }
    assert!(
        unlisted.is_empty(),
        "host ops without a CUDA path and not in MISSING (add a CUDA path, or a row with a \
         reason and raise CEILING): {unlisted:?}"
    );
}

#[test]
fn the_missing_list_only_shrinks() {
    let (host, cuda) = (host_ops(), cuda_ops());
    let stale: Vec<&str> = MISSING
        .iter()
        .filter(|(m, _)| cuda.iter().any(|c| c == m) || !host.iter().any(|h| h == m))
        .map(|(m, _)| *m)
        .collect();
    assert!(
        stale.is_empty(),
        "MISSING rows that are ported or not host ops: {stale:?}"
    );
    assert!(MISSING.iter().all(|(_, why)| !why.trim().is_empty()));
    let mut names: Vec<&str> = MISSING.iter().map(|(m, _)| *m).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), MISSING.len(), "a MISSING row is repeated");
    // saturating_sub, as for the modes: the ceiling is now 0.
    let over = MISSING.len().saturating_sub(CEILING);
    assert_eq!(over, 0, "{over} rows over the ceiling of {CEILING}");
}

#[test]
fn every_missing_mode_names_a_host_stage_and_only_shrinks() {
    let host = host_ops();
    for (m, why) in MISSING_MODES {
        let base = m.split('[').next().unwrap_or_default();
        assert!(
            host.iter().any(|h| h == base),
            "{m}: {base} is not a host stage"
        );
        assert!(m.ends_with(']') && !why.trim().is_empty(), "{m}");
    }
    // saturating_sub: a `len() <= 0` comparison is a clippy error once the ceiling reaches 0.
    let over = MISSING_MODES.len().saturating_sub(MODES_CEILING);
    assert_eq!(
        over, 0,
        "{over} mode rows over the ceiling of {MODES_CEILING}"
    );
}

#[test]
fn every_cuda_stage_name_is_a_host_op() {
    let host = host_ops();
    let extra: Vec<String> = cuda_ops()
        .into_iter()
        .filter(|c| !host.contains(c))
        .collect();
    assert!(extra.is_empty(), "CUDA ops with no host stage: {extra:?}");
    let _ = Source::Registry;
}

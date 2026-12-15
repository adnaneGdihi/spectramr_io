//! The CUDA coverage gate (ruling 2026-12-11: every feature has a CPU and a CUDA path). Every
//! host stage kind and every ported degradation is run by the CUDA backend; there is no list of
//! exceptions, so a new host op without a CUDA path fails until it has one.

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

/// The host ops that `cuda` does not run.
fn without_cuda<'a>(host: &'a [String], cuda: &[String]) -> Vec<&'a String> {
    host.iter().filter(|h| !cuda.contains(h)).collect()
}

#[test]
fn every_host_op_has_a_cuda_path() {
    let (host, cuda) = (host_ops(), cuda_ops());
    let ported = host.len() - without_cuda(&host, &cuda).len();
    eprintln!("CUDA coverage: {ported} of {} host ops", host.len());
    for h in &host {
        let s = if cuda.contains(h) {
            "cuda"
        } else {
            "host only"
        };
        eprintln!("  {h:<60} {s}");
    }
    let bare = without_cuda(&host, &cuda);
    assert!(bare.is_empty(), "host ops without a CUDA path: {bare:?}");
}

#[test]
fn a_planted_host_op_without_a_cuda_path_is_red() {
    let mut host = host_ops();
    host.push("stage:planted_host_only".to_owned());
    assert_eq!(
        without_cuda(&host, &cuda_ops()),
        ["stage:planted_host_only"]
    );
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

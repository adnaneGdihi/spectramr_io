//! The CUDA coverage gate (ruling 2026-12-11: every feature has a CPU and a CUDA path). Every
//! host stage kind and every ported degradation is run by the CUDA backend; there is no list of
//! exceptions, so a new host op without a CUDA path fails until it has one.

use super::{degrade, subject};
use crate::degrade::table::{Source, Status, listing};
use crate::solvers::denoised;
use crate::transforms::stage_kinds::STAGES;

/// The host ops: `stage:<kind>` for every stage kind, `degrade:<source>/<name>` for every
/// ported degradation, `solver:<name>` for every reconstruction method.
fn host_ops() -> Vec<String> {
    let mut v: Vec<String> = STAGES.iter().map(|r| format!("stage:{}", r.name)).collect();
    v.extend(
        listing()
            .into_iter()
            .filter(|l| l.status == Status::Ported)
            .map(|l| format!("degrade:{}/{}", l.source.label(), l.name)),
    );
    v.extend(solvers());
    v
}

/// One generic function runs a method on both backends, so the registry is the set of either.
fn solvers() -> impl Iterator<Item = String> {
    denoised::every_row().map(|m| format!("solver:{}", m.name))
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
    v.extend(solvers());
    v
}

/// The host ops that `cuda` does not run.
fn without_cuda<'a>(host: &'a [String], cuda: &[String]) -> Vec<&'a String> {
    host.iter().filter(|h| !cuda.contains(h)).collect()
}

#[test]
fn every_host_op_has_a_cuda_path() {
    let (host, cuda) = (host_ops(), cuda_ops());
    let bare = without_cuda(&host, &cuda);
    let ported = host.len() - bare.len();
    eprintln!("CUDA coverage: {ported} of {} host ops", host.len());
    for h in &host {
        let s = if cuda.contains(h) {
            "cuda"
        } else {
            "host only"
        };
        eprintln!("  {h:<60} {s}");
    }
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
fn every_cuda_stage_name_is_a_host_op() {
    let host = host_ops();
    let extra: Vec<String> = cuda_ops()
        .into_iter()
        .filter(|c| !host.contains(c))
        .collect();
    // The call the frame stages are planned as; their host form is `frame_moves::Moves::apply`.
    assert_eq!(extra, ["stage:FrameGather"], "CUDA ops with no host stage");
    let _ = Source::Registry;
}

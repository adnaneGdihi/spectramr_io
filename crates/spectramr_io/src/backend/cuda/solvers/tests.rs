//! What can be held without a device: the scalar table by number, and the measuring space.
//! Parity with the host runs on a GPU node (`tests/test_solvers_cuda.py`).

use super::*;
use crate::solvers::space::{Op, Space, num, per};

/// `sv_map` has a case for every [`Op`], and no other.
#[test]
fn the_kernel_holds_every_scalar_operation() {
    let cases: Vec<u32> = include_str!("vec.cu")
        .lines()
        .filter_map(|l| {
            l.trim()
                .strip_prefix("case ")?
                .split(':')
                .next()?
                .parse()
                .ok()
        })
        .collect();
    let last = Op::Root32 as u32;
    assert_eq!(cases, (0..=last).collect::<Vec<_>>());
}

#[test]
fn a_measuring_space_adds_up_its_buffers_and_the_largest_reduction_tree() {
    let s = CudaSpace::measuring(0, 3);
    let (x, out) = (s.vector(10_000).unwrap(), s.scalars(1.0).unwrap());
    s.dot(&x, &x, &out).unwrap();
    s.map(Op::Div, num(1.0), per(&out), &out).unwrap();
    let need = s.need();
    assert_eq!(need.buffers, aligned(8 * 30_000) + aligned(24));
    // Three chunks per item before the last level.
    assert_eq!((need.tree, need.fft), (aligned(8 * 3 * 3), 0));
    assert!(s.read(&out).unwrap().is_none());
}

/// A resumed space goes on where the method stopped, as one uninterrupted.
#[test]
fn a_resumed_space_places_new_buffers_after_the_live_ones() {
    let need = Need {
        buffers: 4096,
        fft: 0,
        tree: 0,
    };
    let at = |used| CudaSpace::placed((0, 2), (need, used), (1 << 20, 4096));
    let whole = at(Need::default()).unwrap();
    let live = whole.vector(50).unwrap();
    let mut used = whole.need();
    let next = whole.vector(50).unwrap();
    let resumed = at(used).unwrap();
    let after = resumed.vector(50).unwrap();
    assert_eq!(after.ptr, next.ptr);
    assert!(after.ptr >= live.ptr + 8 * live.len as u64);
    used.buffers = 8192;
    assert!(at(used).is_err());
}

#[test]
fn a_short_or_misaligned_workspace_is_refused_before_any_launch() {
    let need = Need {
        buffers: 1024,
        fft: 256,
        tree: 256,
    };
    for work in [(256, 1535), (128, 1536)] {
        assert!(CudaSpace::running((0, 0), 1, need, work).is_err());
    }
}

/// A name that no module lists fails only when the kernel is first launched, on a device: every
/// entry point of a module's source is listed, and every name the Rust side spells is one of them.
#[test]
fn every_launched_and_every_defined_kernel_is_listed() {
    let modules: Vec<_> = [&MODULE].into_iter().chain(modules()).collect();
    let listed: Vec<&str> = modules.iter().flat_map(|m| m.kernels).copied().collect();
    for m in &modules {
        for entry in m.source.split("__global__ void ").skip(1) {
            let name = entry.split('(').next().unwrap().trim();
            // `NAME` is a macro's parameter; its instances are spelled by the Rust side.
            assert!(
                name == "NAME" || m.kernels.contains(&name),
                "{}: {name} is not listed",
                m.name
            );
        }
    }
    let prefixes: Vec<&str> = listed
        .iter()
        .filter_map(|k| k.split_inclusive('_').next())
        .collect();
    let folder = concat!(env!("CARGO_MANIFEST_DIR"), "/src/backend/cuda/solvers");
    for file in std::fs::read_dir(folder).unwrap() {
        let path = file.unwrap().path();
        if path.extension().is_none_or(|e| e != "rs") || path.ends_with("tests.rs") {
            continue;
        }
        let code = std::fs::read_to_string(&path).unwrap();
        // The odd pieces of a split on quotes are the string literals.
        for text in code.split('"').skip(1).step_by(2) {
            let word = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_';
            if text.chars().all(word) && prefixes.iter().any(|p| text.starts_with(p)) {
                assert!(listed.contains(&text), "{}: {text}", path.display());
            }
        }
    }
}

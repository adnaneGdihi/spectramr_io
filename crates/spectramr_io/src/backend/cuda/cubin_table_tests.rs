//! Planted violations of the cubin table: each kind turns it red and names its module.

use super::super::cubin_table::{Rows, key, problems, recorded};
use super::super::runtime::rt::{FLAGS, Module, compile};
use super::nvrtc;
use crate::core::sha256::sha256_hex;

const NVRTC: &str = "12.6 100";

fn rows(of: &[(&str, &str)]) -> Rows {
    let row =
        |&(module, text): &(&str, &str)| (key(NVRTC, (6, 0), module), sha256_hex(text.as_bytes()));
    of.iter().map(row).collect()
}

fn found(text: &str, built: &Rows) -> Vec<String> {
    problems(text, NVRTC, built)
}

#[test]
fn a_changed_a_missing_and_a_stale_row_are_each_named() {
    let two = rows(&[("a.cu", "1"), ("b.cu", "1")]);
    let table = recorded("", NVRTC, &two);
    assert!(found(&table, &two).is_empty());
    let changed = rows(&[("a.cu", "2"), ("b.cu", "1")]);
    assert_eq!(found(&table, &changed), ["changed: 12.6 100 sm_60 a.cu"]);
    let added = rows(&[("a.cu", "1"), ("b.cu", "1"), ("c.cu", "1")]);
    assert_eq!(found(&table, &added), ["no row: 12.6 100 sm_60 c.cu"]);
    let removed = rows(&[("a.cu", "1")]);
    assert_eq!(found(&table, &removed), ["stale row: 12.6 100 sm_60 b.cu"]);
}

#[test]
fn an_unrecorded_nvrtc_and_an_unmerged_table_fail() {
    let one = rows(&[("a.cu", "1")]);
    let table = recorded("", NVRTC, &one);
    for id in ["12.9 100", "12.6 1000", "12.6 10"] {
        assert_eq!(
            problems(&table, id, &one),
            [format!("no row for NVRTC {id}: nothing was checked")]
        );
    }
    let row = table.lines().last().unwrap();
    for planted in ["<<<<<<< HEAD", "", row] {
        let bad = found(&format!("{table}{planted}\n"), &one);
        let want = format!("not a row, or a second one: {planted}");
        assert_eq!(bad, [want]);
    }
}

#[test]
fn recording_replaces_this_builds_rows_and_keeps_anothers() {
    let old = rows(&[("a.cu", "1"), ("gone.cu", "1")]);
    let other = recorded("", NVRTC, &old).replace(NVRTC, "12.9 100");
    let new = rows(&[("a.cu", "2")]);
    let table = recorded(&recorded(&other, NVRTC, &old), NVRTC, &new);
    let kept: Vec<_> = table
        .lines()
        .skip(1)
        .map(|l| l.rsplit_once(' ').unwrap().0)
        .collect();
    assert_eq!(kept, ["12.6 100 sm_60 a.cu", "12.9 100 sm_60 a.cu"]);
    assert!(found(&table, &new).is_empty());
    assert_eq!(recorded(&table, NVRTC, &new), table);
}

#[test]
fn a_changed_constant_moves_the_cubin_and_a_comment_does_not() {
    let (f, id) = nvrtc();
    let built = |source| {
        let m = Module {
            name: "probe.cu",
            source,
            kernels: &["k"],
        };
        let bin = compile(&f, &m, (6, 0), &FLAGS).unwrap();
        Rows::from([(key(&id, (6, 0), m.name), sha256_hex(&bin))])
    };
    let one = built("extern \"C\" __global__ void k(int* o) { o[0] = 1; }\n");
    let table = recorded("", &id, &one);
    let again = built("// note\n\nextern \"C\" __global__ void k(int* o) { o[0] = 1; }\n");
    assert!(problems(&table, &id, &again).is_empty());
    let two = built("extern \"C\" __global__ void k(int* o) { o[0] = 2; }\n");
    let want = format!("changed: {id} sm_60 probe.cu");
    assert_eq!(problems(&table, &id, &two), [want]);
}

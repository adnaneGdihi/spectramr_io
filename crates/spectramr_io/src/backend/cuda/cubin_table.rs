//! The committed SHA-256 of every compiled kernel module (`cubins.txt`), so a change that should
//! not move the GPU code shows when it does. One row per line, `<nvrtc version> <nvrtc library
//! bytes> <arch> <module> <sha256>`; a build without rows fails instead of passing unchecked. Test
//! code only: `nvrtc_tests.rs` compares its compiles with it.

use std::collections::{BTreeMap, BTreeSet};

pub const PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src/backend/cuda/cubins.txt");
pub const RECORD: &str =
    "SPECTRAMR_BLESS=1 cargo test --profile gate --features cuda --lib every_module_compiles";

/// `<nvrtc id> <arch> <module>` to the cubin's digest.
pub type Rows = BTreeMap<String, String>;

pub fn key(nvrtc: &str, (major, minor): (i32, i32), module: &str) -> String {
    format!("{nvrtc} sm_{major}{minor} {module}")
}

/// The rows of `text`, and the lines that are not one (a merge conflict) or repeat a key.
fn parse(text: &str) -> (Rows, Vec<String>) {
    let (mut rows, mut bad) = (Rows::new(), Vec::new());
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let row = line
            .rsplit_once(' ')
            .filter(|(k, sha)| k.split(' ').count() == 4 && sha.len() == 64);
        let fresh = row.is_some_and(|(k, sha)| rows.insert(k.into(), sha.into()).is_none());
        if !fresh {
            bad.push(format!("not a row, or a second one: {line}"));
        }
    }
    (rows, bad)
}

fn module(key: &str) -> &str {
    key.rsplit(' ').next().unwrap_or(key)
}

/// Whether `key` is a row `built`, every compile of the NVRTC build `nvrtc`, says nothing backs:
/// one of that build it did not produce, or of another build for a module that is gone.
fn is_stale(key: &str, nvrtc: &str, built: &Rows, modules: &BTreeSet<&str>) -> bool {
    let ours = key.starts_with(&format!("{nvrtc} "));
    !modules.contains(module(key)) || (ours && !built.contains_key(key))
}

/// Every way the table `text` disagrees with `built`.
pub fn problems(text: &str, nvrtc: &str, built: &Rows) -> Vec<String> {
    let (rows, mut out) = parse(text);
    let modules = built.keys().map(|k| module(k)).collect();
    if !rows.keys().any(|k| k.starts_with(&format!("{nvrtc} "))) {
        out.push(format!("no row for NVRTC {nvrtc}: nothing was checked"));
        return out;
    }
    for (k, sha) in built {
        match rows.get(k) {
            Some(have) if have == sha => {}
            Some(_) => out.push(format!("changed: {k}")),
            None => out.push(format!("no row: {k}")),
        }
    }
    let stale = rows.keys().filter(|k| is_stale(k, nvrtc, built, &modules));
    out.extend(stale.map(|k| format!("stale row: {k}")));
    out
}

/// The table with `built` in place of this build's rows; another build's rows stay as they were.
pub fn recorded(text: &str, nvrtc: &str, built: &Rows) -> String {
    let modules = built.keys().map(|k| module(k)).collect();
    let (mut rows, _) = parse(text);
    rows.retain(|k, _| !is_stale(k, nvrtc, built, &modules));
    rows.extend(built.clone());
    let head = format!("# Generated; after an intended kernel change: {RECORD}\n");
    let lines = rows.iter().map(|(k, sha)| format!("{k} {sha}\n"));
    std::iter::once(head).chain(lines).collect()
}

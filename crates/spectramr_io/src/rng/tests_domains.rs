//! The one table of Philox counter domains: what the host constants and every number in the device
//! sources must equal. A domain is part of the published draws, so none may be renumbered.

use std::path::{Path, PathBuf};

/// Every `D_*` constant of `rng/*.rs`.
const DOMAINS: [(&str, u32); 10] = [
    ("D_U32", 1),
    ("D_U64", 2),
    ("D_F32", 3),
    ("D_F64", 4),
    ("D_NORMAL", 5),
    ("D_BELOW", 6),
    ("D_PERM", 7),
    ("D_WEIGHTED", 8),
    ("D_CDF", 9),
    ("D_NORMAL_F32", 9),
];

/// The names that share a number, kept because renumbering either moves published draws. No stream
/// may draw both.
const KNOWN_DUPLICATE: [&str; 2] = ["D_CDF", "D_NORMAL_F32"];

/// The domain of every Philox counter a device source spells as a number, in file order.
const DEVICE: [(&str, &[&str]); 3] = [
    ("masks/rep2d.cu", &["D_U64"]),
    ("masks/rep_traj.cu", &["D_F64"]),
    ("runtime/rng.cu", &["D_F32", "D_NORMAL_F32", "D_NORMAL"]),
];

type Row = (String, u32);

/// The `D_NAME` numbers of `text`: `const D_X: u32 = 1;` or `#define D_X 1u`.
fn defined(text: &str) -> Vec<Row> {
    let row = |l: &str| {
        let (_, rest) = l
            .split_once("const D_")
            .or_else(|| l.split_once("#define D_"))?;
        let name = rest.split([':', ' ']).next()?;
        let number = rest.split(' ').next_back()?.trim_end_matches([';', 'u']);
        Some((format!("D_{name}"), number.parse().ok()?))
    };
    text.lines().filter_map(row).collect()
}

/// The third word of every `u32 c[4] = {..}` counter of `text` that is a number.
fn literals(text: &str) -> Vec<u32> {
    let word = |l: &str| {
        let words = l.split_once("u32 c[4] = {")?.1;
        words.split(", ").nth(2)?.strip_suffix('u')?.parse().ok()
    };
    text.lines().filter_map(word).collect()
}

/// The pairs of `rows` that share a number, but for the known one.
fn new_duplicates(rows: &[Row]) -> Vec<[&str; 2]> {
    let mut out = Vec::new();
    for (i, (a, x)) in rows.iter().enumerate() {
        for (b, y) in &rows[..i] {
            let known = [a, b].iter().all(|n| KNOWN_DUPLICATE.contains(&n.as_str()));
            if x == y && !known {
                out.push([b.as_str(), a.as_str()]);
            }
        }
    }
    out
}

/// Every file of `dir` ending in `.ext`, as its path below `dir` and its text.
fn texts(dir: &str, ext: &str) -> Vec<(String, String)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join(dir);
    let (mut out, mut todo): (Vec<_>, Vec<PathBuf>) = (Vec::new(), vec![root.clone()]);
    while let Some(p) = todo.pop() {
        if p.is_dir() {
            todo.extend(std::fs::read_dir(&p).unwrap().map(|e| e.unwrap().path()));
        } else if p.extension().is_some_and(|x| x == ext) {
            let name = p.strip_prefix(&root).unwrap().display().to_string();
            out.push((name, std::fs::read_to_string(&p).unwrap()));
        }
    }
    out.sort();
    out
}

fn table() -> Vec<Row> {
    DOMAINS.iter().map(|&(n, d)| (n.to_owned(), d)).collect()
}

#[test]
fn every_host_domain_is_in_the_table_and_no_new_one_repeats() {
    let mut host: Vec<Row> = texts("rng", "rs")
        .iter()
        .filter(|(name, _)| !name.starts_with("tests"))
        .flat_map(|(_, t)| defined(t))
        .collect();
    let mut want = table();
    host.sort();
    want.sort();
    assert_eq!(host, want, "rng/*.rs against DOMAINS");
    assert_eq!(new_duplicates(&host), Vec::<[&str; 2]>::new());
}

#[test]
fn every_device_domain_is_the_hosts() {
    let rows = table();
    let mut found = Vec::new();
    for (name, text) in texts("backend/cuda", "cu") {
        for d in defined(&text) {
            assert!(rows.contains(&d), "{name}: {d:?} is not the host's");
        }
        // A counter spelled another way would escape `literals`.
        let calls = text.matches(" philox(c, ").count();
        let counters = text.matches("u32 c[4] = {").count();
        assert_eq!(
            calls, counters,
            "{name}: a Philox call without `u32 c[4] = {{..}}`"
        );
        let l = literals(&text);
        if !l.is_empty() {
            found.push((name, l));
        }
    }
    let number = |n: &&str| rows.iter().find(|(m, _)| m == n).unwrap().1;
    let want: Vec<(String, Vec<u32>)> = DEVICE
        .iter()
        .map(|(f, names)| ((*f).to_owned(), names.iter().map(number).collect()))
        .collect();
    assert_eq!(found, want, "device literals against DEVICE");
}

#[test]
fn planted_duplicates_and_drifted_literals_are_seen() {
    let mut rows = table();
    rows.extend(defined("pub(super) const D_GAMMA: u32 = 7;\n"));
    assert_eq!(new_duplicates(&rows), [["D_PERM", "D_GAMMA"]]);
    // A third name on the known pair's number is new.
    let mut rows = table();
    rows.extend(defined("const D_GAMMA: u32 = 9;"));
    assert_eq!(new_duplicates(&rows).len(), 2);
    assert_eq!(defined("#define D_PERM 8u\n"), [("D_PERM".to_owned(), 8)]);
    assert_eq!(
        literals("    u32 c[4] = {(u32)b, (u32)(b >> 32), 4u, 0u};"),
        [4]
    );
    assert_eq!(
        literals("    u32 c[4] = {(u32)b, (u32)(b >> 32), domain, j++};"),
        [0u32; 0]
    );
}

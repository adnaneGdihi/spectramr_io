//! `bart_kspace_radial` alone (its heads are `plan/heads_bart_radial_tests.rs`): one entry reads
//! only its `(slice, repetition)` block and serves the owner's `kspace` channels bitwise with the
//! size and layout metadata for the heads. Planted: an index outside the header, a missing index
//! for a declared role or one given for an undeclared role, a non-unit role between readout and
//! spoke, and a map without a spoke role.

use super::super::super::core::error::Result;
use super::super::super::sample::{Entry as Slot, Meta};
use super::super::bart::ROLES;
use super::super::family::{self, Family, Missing};
use super::super::index::Entry;
use super::super::options::Options;
use super::{BartRadial, LAYOUT_KEY, REPETITION, SIZE_KEY, SLICE};
use std::fs;

/// Header order as the arms': readout 8 (dim 1), spoke 5 (2), coil 2 (3), echo 2 (6), slice 3
/// (10), repetition 2 (13); dim 0 is 2 only in the planted phase file.
pub const DIMS: [usize; 14] = [1, 8, 5, 2, 1, 1, 2, 1, 1, 1, 3, 1, 1, 2];
pub const MAP: [(&str, i64); 6] = [
    ("readout", 1),
    ("spoke", 2),
    ("coil", 3),
    ("echo", 6),
    ("slice", 10),
    ("repetition", 13),
];

/// The sample at header index `i`: distinct per index, so a wrong block or order shows.
pub fn value(i: &[usize]) -> (f32, f32) {
    let t =
        (i[1] + 8 * i[2] + 40 * i[3] + 80 * i[6] + 160 * i[10] + 480 * i[13] + 960 * i[0]) as f32;
    ((t * 0.013).sin() + 0.1 * t.sqrt(), (t * 0.029).cos())
}

/// Writes `dims` column-major with `value`; returns the basename.
pub fn pair(tag: &str, dims: &[usize]) -> String {
    let dir = std::env::temp_dir().join(format!("spectramr_bartr_{tag}_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let base = dir.join("scan");
    let text: Vec<String> = dims.iter().map(usize::to_string).collect();
    fs::write(
        base.with_extension("hdr"),
        format!("# Dimensions\n{}\n", text.join(" ")),
    )
    .unwrap();
    let n: usize = dims.iter().product();
    let mut out = Vec::with_capacity(n * 8);
    for lin in 0..n {
        let (mut rest, mut idx) = (lin, vec![0; dims.len()]);
        for (i, &d) in dims.iter().enumerate() {
            idx[i] = rest % d;
            rest /= d;
        }
        let (re, im) = value(&idx);
        out.extend_from_slice(&re.to_le_bytes());
        out.extend_from_slice(&im.to_le_bytes());
    }
    fs::write(base.with_extension("cfl"), out).unwrap();
    base.to_string_lossy().into_owned()
}

pub fn options(map: &[(&str, i64)]) -> Vec<(String, Meta)> {
    let dims = ROLES
        .iter()
        .map(|r| Meta::Int(map.iter().find(|(n, _)| n == r).map_or(-1, |&(_, d)| d)))
        .collect();
    vec![
        ("role_dims".to_owned(), Meta::List(dims)),
        ("precision".into(), Meta::Str("single".into())),
        ("compute".into(), Meta::None),
    ]
}

fn radial(map: &[(&str, i64)]) -> Result<BartRadial> {
    let o = options(map);
    let opts = Options::new(family::spec("bart_kspace_radial")?, &o)?;
    let b = BartRadial::parse(&opts)?;
    opts.finish()?;
    Ok(b)
}

pub fn entry(path: &str, sel: &[(&str, i64)]) -> Entry {
    let mut e = Entry::new(path.to_owned(), None);
    e.meta = sel
        .iter()
        .map(|&(k, v)| (k.to_owned(), Meta::Int(v)))
        .collect();
    e
}

fn item_err(b: &BartRadial, e: &Entry) -> String {
    b.item(0, e, &Err(Missing::Scope))
        .err()
        .unwrap()
        .to_string()
}

#[test]
fn one_entry_serves_its_block_as_the_owners_channels_with_the_head_metadata() {
    let path = pair("block", &DIMS);
    let b = radial(&MAP).unwrap();
    for (s, r) in [(1usize, 1usize), (2, 0)] {
        let e = entry(&path, &[(SLICE, s as i64), (REPETITION, r as i64)]);
        let item = b.item(0, &e, &Err(Missing::Scope)).unwrap();
        assert_eq!(item.order, ["input", "target", "kspace"]);
        let k = item.subject.image("kspace").unwrap().data();
        assert_eq!(k.shape(), &[8, 8, 5, 1]);
        let got = k.view::<f32>().unwrap();
        for (c, ec, ro, sp) in itertools(2, 2, 8, 5) {
            let mut idx = [0usize; 14];
            (idx[1], idx[2], idx[3], idx[6], idx[10], idx[13]) = (ro, sp, c, ec, s, r);
            let (re, im) = value(&idx);
            let ch = 2 * (c * 2 + ec);
            assert_eq!(got[(ch * 8 + ro) * 5 + sp].to_bits(), re.to_bits());
            assert_eq!(got[((ch + 1) * 8 + ro) * 5 + sp].to_bits(), im.to_bits());
        }
        let meta = |k: &str| match item.subject.get(k) {
            Some(Slot::Meta(m)) => m.clone(),
            _ => panic!("{k}"),
        };
        assert_eq!(meta(SIZE_KEY), Meta::List(vec![Meta::Int(4), Meta::Int(4)]));
        assert_eq!(
            meta(LAYOUT_KEY),
            Meta::List(vec![Meta::Int(2), Meta::Int(2)])
        );
    }
}

fn itertools(c: usize, e: usize, ro: usize, sp: usize) -> Vec<(usize, usize, usize, usize)> {
    let mut v = Vec::new();
    for a in 0..c {
        for b in 0..e {
            for x in 0..ro {
                for y in 0..sp {
                    v.push((a, b, x, y));
                }
            }
        }
    }
    v
}

#[test]
fn an_index_outside_the_header_or_missing_or_undeclared_is_refused() {
    let path = pair("index", &DIMS);
    let b = radial(&MAP).unwrap();
    let e = item_err(&b, &entry(&path, &[(SLICE, 3), (REPETITION, 0)]));
    assert!(
        e.contains("slice index 3 is outside the header's 3 along BART dim 10"),
        "{e}"
    );
    let e = item_err(&b, &entry(&path, &[(SLICE, 0), (REPETITION, -1)]));
    assert!(e.contains("repetition index -1 is outside"), "{e}");
    let e = item_err(&b, &entry(&path, &[(SLICE, 0)]));
    assert!(
        e.contains("role \"repetition\" is declared but the entry gives"),
        "{e}"
    );
    let no_rep = radial(&MAP[..5]).unwrap();
    let e = item_err(&no_rep, &entry(&path, &[(SLICE, 0), (REPETITION, 0)]));
    assert!(e.contains("role \"repetition\" is not declared"), "{e}");
}

#[test]
fn a_non_unit_role_between_readout_and_spoke_and_a_map_without_spoke_are_refused() {
    let mut dims = DIMS;
    dims[0] = 2;
    let path = pair("phase", &dims);
    let mut map = MAP.to_vec();
    map.push(("phase", 0));
    let b = radial(&map).unwrap();
    let e = item_err(&b, &entry(&path, &[(SLICE, 0), (REPETITION, 0)]));
    assert!(
        e.contains("role \"phase\" of size 2 lies between 'readout' and 'spoke'"),
        "{e}"
    );
    let e = radial(&MAP[2..]).err().unwrap().to_string();
    assert!(e.contains("reads the 'readout' and 'spoke' roles"), "{e}");
}

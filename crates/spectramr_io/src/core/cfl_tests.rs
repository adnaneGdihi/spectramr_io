//! Unit tests of the `.cfl` reader: the column-major order, selections against a direct index
//! formula, and the refusals (header, size, overflow, stepped slices, keys).

use super::super::reader::Reader;
use super::super::select::{Ax, Form, Selector};
use super::{Cfl, parse_dims};
use std::fs;
use std::path::{Path, PathBuf};

/// Writes `dims` as a `.hdr` and `payload` (complex values, column-major) as a `.cfl`.
fn pair(tag: &str, dims: &str, payload: &[u8]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("spectramr_cfl_{tag}_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let base = dir.join("arr");
    fs::write(
        base.with_extension("hdr"),
        format!("# Dimensions\n{dims}\n"),
    )
    .unwrap();
    fs::write(base.with_extension("cfl"), payload).unwrap();
    base
}

/// The payload of `value(idx)` written in column-major order, as `complex64` pairs.
fn payload(shape: &[usize], value: impl Fn(&[usize]) -> (f32, f32)) -> Vec<u8> {
    let n: usize = shape.iter().product();
    let mut out = Vec::with_capacity(n * 8);
    for lin in 0..n {
        let idx = unravel_f(lin, shape);
        let (re, im) = value(&idx);
        out.extend_from_slice(&re.to_le_bytes());
        out.extend_from_slice(&im.to_le_bytes());
    }
    out
}

fn unravel_f(mut lin: usize, shape: &[usize]) -> Vec<usize> {
    shape
        .iter()
        .map(|&n| {
            let i = lin % n;
            lin /= n;
            i
        })
        .collect()
}

fn value(idx: &[usize]) -> (f32, f32) {
    let v: usize = idx
        .iter()
        .enumerate()
        .map(|(k, &i)| i * 7usize.pow(k as u32))
        .sum();
    (v as f32, -(v as f32) / 2.0)
}

fn sel(items: Vec<Ax>) -> Selector {
    Selector {
        items,
        form: Form::Tuple,
        repr: "test".into(),
        key: None,
    }
}

/// Decodes the selection to `(re, im)` pairs in the output's Fortran order.
fn decode(base: &Path, s: &Selector) -> super::super::error::Result<(Vec<usize>, Vec<u8>)> {
    let r = Cfl::open(base, s)?;
    let shape = r.layout().shape;
    let mut out = vec![0u8; r.layout().nbytes().unwrap()];
    r.read_into(&mut out)?;
    Ok((shape, out))
}

#[test]
fn full_read_is_the_file_in_fortran_order() {
    let shape = [3, 4, 2, 1];
    let base = pair("full", "3 4 2 1", &payload(&shape, value));
    let (got_shape, bytes) = decode(&base, &sel(vec![])).unwrap();
    assert_eq!(got_shape, shape);
    assert_eq!(bytes, payload(&shape, value));
}

#[test]
fn selection_matches_the_logical_index() {
    let shape = [5, 6, 3];
    let base = pair("sel", "5 6 3", &payload(&shape, value));
    let items = vec![Ax::Slice(Some(1), Some(4), None), Ax::Int(-2), Ax::Ellipsis];
    let (got_shape, bytes) = decode(&base, &sel(items)).unwrap();
    assert_eq!(got_shape, vec![3, 3]);
    let want: Vec<u8> = (0..9)
        .flat_map(|lin| {
            let idx = unravel_f(lin, &got_shape);
            let (re, im) = value(&[idx[0] + 1, 4, idx[1]]);
            [re.to_le_bytes(), im.to_le_bytes()].concat()
        })
        .collect();
    assert_eq!(bytes, want);
}

#[test]
fn parses_comments_and_rejects_bad_headers() {
    assert_eq!(
        parse_dims("# Dimensions\n\n2 3 1\n").unwrap(),
        vec![2, 3, 1]
    );
    assert!(parse_dims("# only a comment\n").is_err());
    assert!(parse_dims("2 -3\n").is_err());
    assert!(parse_dims("2 x\n").is_err());
    assert!(parse_dims(&"1 ".repeat(17)).is_err());
}

#[test]
fn size_and_overflow_are_refused_before_decoding() {
    let base = pair("short", "4 4", &payload(&[4, 3], value));
    assert!(Cfl::open(&base, &sel(vec![])).is_err());
    let base = pair("ovf", "4294967296 4294967296 4294967296", &[0u8; 8]);
    assert!(Cfl::open(&base, &sel(vec![])).is_err());
}

#[test]
fn refuses_stepped_slices_and_keys() {
    let base = pair("step", "4 4", &payload(&[4, 4], value));
    let stepped = sel(vec![Ax::Slice(None, None, Some(2))]);
    assert!(Cfl::open(&base, &stepped).is_err());
    let keyed = Selector {
        key: Some("x".into()),
        ..sel(vec![])
    };
    assert!(Cfl::open(&base, &keyed).is_err());
}

#[test]
fn missing_pair_raises() {
    let base = std::env::temp_dir().join("spectramr_cfl_no_such_pair");
    assert!(Cfl::open(&base, &sel(vec![])).is_err());
}

#[test]
fn an_oversized_header_is_refused_before_it_is_read_whole() {
    // A BART .hdr is one dims line and comments; 64 KiB of them is not a header.
    let base = pair("big_hdr", "1 2", &payload(&[1, 2], value));
    fs::write(
        base.with_extension("hdr"),
        format!("1 2\n{}", "#".repeat(70 * 1024)),
    )
    .unwrap();
    let err = decode(&base, &sel(vec![])).err().unwrap();
    assert!(err.to_string().contains("65536"), "{err}");
}

//! Unit tests of the MAT v5 reader on hand-built files: plain and compressed, little and big
//! endian, complex, converted types, struct fields, selections, and the refusals.

use super::super::reader::Reader;
use super::super::select::{Ax, Form, Selector};
use super::MatSource;
use flate2::Compression;
use flate2::write::ZlibEncoder;
use std::io::Write;
use std::path::{Path, PathBuf};

fn put_u32(out: &mut Vec<u8>, v: u32, big: bool) {
    out.extend_from_slice(&if big {
        v.to_be_bytes()
    } else {
        v.to_le_bytes()
    });
}

/// A standard data element: tag, bytes, padding to 8.
pub(in crate::core) fn elem(mi: u32, data: &[u8], big: bool) -> Vec<u8> {
    let mut out = Vec::new();
    put_u32(&mut out, mi, big);
    put_u32(&mut out, data.len() as u32, big);
    out.extend_from_slice(data);
    while out.len() % 8 != 0 {
        out.push(0);
    }
    out
}

/// A `miMATRIX` with flags, dims, name and the given content elements.
pub(in crate::core) fn matrix(
    class: u8,
    complex: bool,
    dims: &[i32],
    name: &str,
    content: &[Vec<u8>],
    big: bool,
) -> Vec<u8> {
    let mut flags = Vec::new();
    let word = u32::from(class) | if complex { 0x0800 } else { 0 };
    put_u32(&mut flags, word, big);
    put_u32(&mut flags, 0, big);
    let mut dv = Vec::new();
    for &d in dims {
        put_u32(&mut dv, d as u32, big);
    }
    let mut body = elem(6, &flags, big);
    body.extend(elem(5, &dv, big));
    body.extend(elem(1, name.as_bytes(), big));
    for c in content {
        body.extend_from_slice(c);
    }
    elem(14, &body, big)
}

fn f64s(v: &[f64], big: bool) -> Vec<u8> {
    v.iter()
        .flat_map(|x| {
            if big {
                x.to_be_bytes()
            } else {
                x.to_le_bytes()
            }
        })
        .collect()
}

/// A v5 file: header, then the top-level elements.
pub(in crate::core) fn file(elements: &[Vec<u8>], big: bool) -> Vec<u8> {
    let mut h = "MATLAB 5.0 MAT-file, synthetic".to_string().into_bytes();
    h.resize(116, b' ');
    h.extend_from_slice(&[0; 8]);
    h.extend_from_slice(if big { &[0x01, 0x00] } else { &[0x00, 0x01] });
    h.extend_from_slice(if big { b"MI" } else { b"IM" });
    for e in elements {
        h.extend_from_slice(e);
    }
    h
}

/// `matrix` wrapped in a `miCOMPRESSED` element.
pub(in crate::core) fn compressed(m: &[u8], big: bool) -> Vec<u8> {
    let mut z = ZlibEncoder::new(Vec::new(), Compression::default());
    z.write_all(m).unwrap();
    elem(15, &z.finish().unwrap(), big)
}

pub(in crate::core) fn write(tag: &str, bytes: &[u8]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("spectramr_mat_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = dir.join("v.mat");
    std::fs::write(&p, bytes).unwrap();
    p
}

pub(in crate::core) fn sel(key: &str, items: Vec<Ax>) -> Selector {
    Selector {
        items,
        form: Form::Tuple,
        repr: "test".into(),
        key: Some(key.into()),
    }
}

pub(in crate::core) fn read(
    p: &Path,
    s: &Selector,
) -> super::super::error::Result<(Vec<usize>, Vec<u8>)> {
    let src = MatSource::open(p, s)?;
    let layout = src.layout();
    let mut out = vec![0u8; layout.nbytes().unwrap()];
    src.read_into(&mut out)?;
    Ok((layout.shape, out))
}

/// A 2x3 double matrix, value = 10*row + col (MATLAB column-major storage).
fn grid(big: bool) -> (Vec<u8>, Vec<f64>) {
    let mut vals = Vec::new();
    for c in 0..3 {
        for r in 0..2 {
            vals.push((10 * (r + 1) + c + 1) as f64);
        }
    }
    (f64s(&vals, big), vals)
}

#[test]
fn plain_and_compressed_double_match_the_stored_values() {
    for (tag, big) in [("le", false), ("be", true)] {
        let (data, vals) = grid(big);
        let m = matrix(6, false, &[2, 3], "x", &[elem(9, &data, big)], big);
        let p = write(
            &format!("plain_{tag}"),
            &file(std::slice::from_ref(&m), big),
        );
        let (shape, bytes) = read(&p, &sel("x", vec![])).unwrap();
        assert_eq!(shape, vec![2, 3]);
        assert_eq!(bytes, f64s(&vals, false));
        let p = write(&format!("comp_{tag}"), &file(&[compressed(&m, big)], big));
        assert_eq!(read(&p, &sel("x", vec![])).unwrap().1, bytes);
    }
}

#[test]
fn selection_is_a_unit_box_in_matlab_axes() {
    let (data, _) = grid(false);
    let m = matrix(6, false, &[2, 3], "x", &[elem(9, &data, false)], false);
    let p = write("sel", &file(&[compressed(&m, false)], false));
    let s = sel("x", vec![Ax::Int(1), Ax::Slice(Some(1), Some(3), None)]);
    let (shape, bytes) = read(&p, &s).unwrap();
    assert_eq!(shape, vec![2]);
    assert_eq!(bytes, f64s(&[22.0, 23.0], false));
}

#[test]
fn stored_int16_converts_to_the_class_double() {
    let vals: Vec<u8> = [1i16, -2, 3, 4, 5, 6]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let m = matrix(6, false, &[2, 3], "x", &[elem(3, &vals, false)], false);
    let p = write("conv", &file(&[m], false));
    let (_, bytes) = read(&p, &sel("x", vec![])).unwrap();
    assert_eq!(bytes, f64s(&[1.0, -2.0, 3.0, 4.0, 5.0, 6.0], false));
}

#[test]
fn complex_single_interleaves_the_planar_parts() {
    let re: Vec<u8> = [1f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let im: Vec<u8> = [-1f32, 0.5].iter().flat_map(|v| v.to_le_bytes()).collect();
    let m = matrix(
        7,
        true,
        &[1, 2],
        "z",
        &[elem(7, &re, false), elem(7, &im, false)],
        false,
    );
    let p = write("cplx", &file(&[compressed(&m, false)], false));
    let (shape, bytes) = read(&p, &sel("z", vec![])).unwrap();
    assert_eq!(shape, vec![1, 2]);
    let want: Vec<u8> = [(1f32, -1f32), (2.0, 0.5)]
        .iter()
        .flat_map(|(a, b)| [a.to_le_bytes(), b.to_le_bytes()].concat())
        .collect();
    assert_eq!(bytes, want);
}

#[test]
fn struct_field_by_name_and_refusals_name_the_class() {
    let (data, _) = grid(false);
    let field = matrix(6, false, &[2, 3], "", &[elem(9, &data, false)], false);
    let names = b"x\0\0\0".to_vec();
    let body = [
        elem(5, &4u32.to_le_bytes(), false),
        elem(1, &names, false),
        field,
    ];
    let mut content = Vec::new();
    for b in &body {
        content.extend_from_slice(b);
    }
    let s = matrix(2, false, &[1, 1], "s", &[content.clone()], false);
    let p = write("struct", &file(&[compressed(&s, false)], false));
    let (shape, bytes) = read(&p, &sel("s/x", vec![])).unwrap();
    assert_eq!(shape, vec![2, 3]);
    assert_eq!(bytes.len(), 48);
    let cell = matrix(1, false, &[1, 1], "c", &[], false);
    let p = write("cell", &file(&[cell], false));
    let err = read(&p, &sel("c", vec![])).err().unwrap();
    assert!(err.to_string().contains("cell"), "{err}");
    let p = write(
        "char",
        &file(&[matrix(4, false, &[1, 2], "t", &[], false)], false),
    );
    assert!(
        read(&p, &sel("t", vec![]))
            .err()
            .unwrap()
            .to_string()
            .contains("char")
    );
    assert!(read(&p, &sel("nope", vec![])).is_err());
}

#[test]
fn refuses_bombs_truncation_and_size_lies() {
    // A compressed matrix tag that declares 4 GiB from a few compressed bytes.
    let mut inner = Vec::new();
    inner.extend_from_slice(&14u32.to_le_bytes());
    inner.extend_from_slice(&u32::MAX.to_le_bytes());
    let mut z = ZlibEncoder::new(Vec::new(), Compression::best());
    z.write_all(&inner).unwrap();
    let p = write(
        "bomb",
        &file(&[elem(15, &z.finish().unwrap(), false)], false),
    );
    let err = read(&p, &sel("x", vec![])).err().unwrap();
    assert!(err.to_string().contains("expand"), "{err}");

    // Declared element count disagrees with the dims.
    let (data, _) = grid(false);
    let m = matrix(6, false, &[3, 3], "x", &[elem(9, &data, false)], false);
    let p = write("size", &file(&[m], false));
    assert!(
        read(&p, &sel("x", vec![]))
            .err()
            .unwrap()
            .to_string()
            .contains("dims give")
    );

    // Dims product overflows.
    let m = matrix(
        6,
        false,
        &[i32::MAX, i32::MAX],
        "x",
        &[elem(9, &[0u8; 8], false)],
        false,
    );
    let p = write("ovf", &file(&[m], false));
    assert!(read(&p, &sel("x", vec![])).is_err());

    // Truncated after the header.
    let (data, _) = grid(false);
    let mut bytes = file(
        &[matrix(
            6,
            false,
            &[2, 3],
            "x",
            &[elem(9, &data, false)],
            false,
        )],
        false,
    );
    bytes.truncate(bytes.len() - 20);
    let p = write("trunc", &bytes);
    assert!(read(&p, &sel("x", vec![])).is_err());
}

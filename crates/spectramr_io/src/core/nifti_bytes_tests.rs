use super::*;
use crate::core::dtype::DType;
use crate::core::nifti_qform::Affine;
use crate::core::nifti_writer::{Recipe, Spec, write};
use crate::core::strided::View;
use crate::core::volume_select::Select;
use flate2::Compression;
use flate2::write::GzEncoder;
use std::io::Write;

const EYE: Affine = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn volume() -> Vec<u8> {
    let vals: Vec<u8> = (0..24i16).flat_map(|v| v.to_le_bytes()).collect();
    let shape = [2usize, 3, 4];
    let view = View::contiguous(&vals, shape.to_vec(), 2).unwrap();
    let spec = Spec {
        dtype: DType::I16,
        shape: &shape,
        affine: &EYE,
        zooms: None,
        units: None,
        recipe: Recipe::Image,
    };
    let mut out = Vec::new();
    write(&mut out, &view, false, &spec).unwrap();
    out
}

fn decode(data: &[u8]) -> Result<Vec<u8>> {
    let (o, stream) = open_bytes(data, Select::All)?;
    let mut out = vec![0u8; o.n_elems * 2];
    o.fill_from(&stream, &mut out)?;
    Ok(out)
}

#[test]
fn a_plain_and_a_gzip_buffer_decode_to_the_same_voxels() {
    let raw = volume();
    let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
    gz.write_all(&raw).unwrap();
    let packed = gz.finish().unwrap();
    let plain = decode(&raw).unwrap();
    assert_eq!(&plain[..4], &[0, 0, 12, 0]);
    assert_eq!(decode(&packed).unwrap(), plain);
}

#[test]
fn planted_bad_buffers_raise() {
    let raw = volume();
    assert!(decode(&raw[..100]).is_err());
    assert!(decode(&raw[..raw.len() - 2]).is_err());
    let mut pair = raw.clone();
    pair[344..348].copy_from_slice(b"ni1\0");
    assert!(matches!(decode(&pair), Err(Error::Value(m)) if m.contains("pair")));
    assert!(matches!(decode(&[0x1f, 0x8b, 1, 2, 3]), Err(Error::Value(m)) if m.contains("gzip")));
}

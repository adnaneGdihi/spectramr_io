use super::*;
use libdeflater::{CompressionLvl, Compressor};
use std::sync::atomic::{AtomicUsize, Ordering};

static N: AtomicUsize = AtomicUsize::new(0);

fn tmp(name: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!(
        "cifti_{}_{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&d).unwrap();
    d.join(name)
}

const XML: &str = "<?xml version=\"1.0\"?><CIFTI Version=\"2\"><Matrix/></CIFTI>";

struct Spec<'a> {
    dims: Vec<i64>,
    datatype: i16,
    slope: f64,
    inter: f64,
    exts: Vec<(i32, &'a str)>,
    data: Vec<u8>,
}

fn spec<'a>(dims: &[i64], datatype: i16, data: Vec<u8>) -> Spec<'a> {
    Spec {
        dims: dims.to_vec(),
        datatype,
        slope: 1.0,
        inter: 0.0,
        exts: vec![(32, XML)],
        data,
    }
}

fn build(s: &Spec, gz: bool) -> Vec<u8> {
    let mut exts = Vec::new();
    for &(code, xml) in &s.exts {
        let size = (xml.len() + 8).next_multiple_of(16);
        exts.extend((size as i32).to_le_bytes());
        exts.extend(code.to_le_bytes());
        exts.extend(xml.as_bytes());
        exts.resize(exts.len() + size - 8 - xml.len(), 0);
    }
    let mut h = vec![0u8; 544];
    h[..4].copy_from_slice(&540i32.to_le_bytes());
    h[4..12].copy_from_slice(b"n+2\0\r\n\x1a\n");
    h[12..14].copy_from_slice(&s.datatype.to_le_bytes());
    h[16..24].copy_from_slice(&(s.dims.len() as i64).to_le_bytes());
    for (i, d) in s.dims.iter().enumerate() {
        h[24 + 8 * i..32 + 8 * i].copy_from_slice(&d.to_le_bytes());
    }
    for i in 0..8 {
        h[104 + 8 * i..112 + 8 * i].copy_from_slice(&1f64.to_le_bytes());
    }
    h[168..176].copy_from_slice(&((544 + exts.len()) as i64).to_le_bytes());
    h[176..184].copy_from_slice(&s.slope.to_le_bytes());
    h[184..192].copy_from_slice(&s.inter.to_le_bytes());
    h[540] = if s.exts.is_empty() { 0 } else { 1 };
    let mut out = h;
    out.extend(exts);
    out.extend(&s.data);
    if !gz {
        return out;
    }
    let mut c = Compressor::new(CompressionLvl::default());
    let mut z = vec![0u8; c.gzip_compress_bound(out.len())];
    let n = c.gzip_compress(&out, &mut z).unwrap();
    z.truncate(n);
    z
}

fn put(s: &Spec, name: &str) -> std::path::PathBuf {
    let p = tmp(name);
    std::fs::write(&p, build(s, name.ends_with(".gz"))).unwrap();
    p
}

fn f32le(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn the_leading_dims_are_dropped_and_values_keep_file_order() {
    let v = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    for name in ["a.dscalar.nii", "a.dscalar.nii.gz"] {
        let p = put(&spec(&[1, 1, 1, 1, 2, 3], 16, f32le(&v)), name);
        let c = read_cifti(&p).unwrap();
        assert_eq!(c.shape, [2, 3], "{name}");
        assert_eq!(c.data, v, "{name}");
    }
}

#[test]
fn scaling_is_rounded_as_float64_then_float32() {
    let mut s = spec(
        &[1, 1, 1, 1, 3],
        4,
        [100i16, -7, 32767]
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect(),
    );
    s.slope = 0.1;
    s.inter = 0.3;
    let got = read_cifti(&put(&s, "s.nii")).unwrap().data;
    let want: Vec<f32> = [100i16, -7, 32767]
        .iter()
        .map(|&x| (f64::from(x) * 0.1 + 0.3) as f32)
        .collect();
    assert_eq!(got, want);
}

#[test]
fn unscaled_integers_go_through_float64() {
    let raw: Vec<u8> = [-3i16, 9].iter().flat_map(|x| x.to_le_bytes()).collect();
    let c = read_cifti(&put(&spec(&[1, 1, 1, 1, 2], 4, raw), "i.nii")).unwrap();
    assert_eq!(c.data, [-3.0, 9.0]);
    let f64s: Vec<u8> = [0.1f64, -0.0]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let c = read_cifti(&put(&spec(&[1, 1, 1, 1, 2], 64, f64s), "d.nii")).unwrap();
    assert_eq!((c.data[0], c.data[1].to_bits()), (0.1f32, 1 << 31));
}

fn fails(s: &Spec, name: &str) -> String {
    read_cifti(&put(s, name))
        .err()
        .expect("must raise")
        .to_string()
}

#[test]
fn a_file_that_is_not_cifti_2_raises() {
    let d = f32le(&[1.0, 2.0]);
    let mut s = spec(&[1, 1, 1, 1, 2], 16, d.clone());
    s.exts.clear();
    assert!(fails(&s, "a.nii").contains("no CIFTI-2 extension"));
    s.exts = vec![(4, "<x/>")];
    assert!(fails(&s, "b.nii").contains("no CIFTI-2 extension"));
    s.exts = vec![(32, "<CIFTI Version=\"1\"/>")];
    assert!(fails(&s, "c.nii").contains("Version"));
    s.exts = vec![(32, "<Other Version=\"2\"/>")];
    assert!(fails(&s, "d.nii").contains("not <CIFTI>"));
    s.exts = vec![(32, "no markup")];
    assert!(fails(&s, "e.nii").contains("no <CIFTI>"));
    let s = spec(&[1, 1, 2, 1, 1], 16, d.clone());
    assert!(fails(&s, "f.nii").contains("not (1, 1, 1, 1"));
    assert!(fails(&spec(&[2], 16, d), "g.nii").contains("not (1, 1, 1, 1"));
}

#[test]
fn the_first_extension_with_code_32_is_the_one_read() {
    let mut s = spec(&[1, 1, 1, 1, 2], 16, f32le(&[1.0, 2.0]));
    s.exts = vec![
        (4, "<other>padding</other>"),
        (32, XML),
        (32, "<CIFTI Version=\"9\"/>"),
    ];
    assert_eq!(read_cifti(&put(&s, "m.nii")).unwrap().data, [1.0, 2.0]);
}

#[test]
fn complex_data_and_a_nifti1_header_raise() {
    let s = spec(&[1, 1, 1, 1, 1], 32, vec![0; 8]);
    assert!(fails(&s, "c.nii").contains("complex64"));
    let p = tmp("n1.nii");
    let mut h = vec![0u8; 352];
    h[..4].copy_from_slice(&348i32.to_le_bytes());
    h[40..42].copy_from_slice(&5i16.to_le_bytes());
    for i in 0..5 {
        h[42 + 2 * i..44 + 2 * i].copy_from_slice(&1i16.to_le_bytes());
    }
    h[70..72].copy_from_slice(&16i16.to_le_bytes());
    h[108..112].copy_from_slice(&352f32.to_le_bytes());
    h[344..348].copy_from_slice(b"n+1\0");
    h.extend([0u8; 4]);
    std::fs::write(&p, h).unwrap();
    assert!(
        read_cifti(&p)
            .err()
            .unwrap()
            .to_string()
            .contains("NIfTI-2 header")
    );
}

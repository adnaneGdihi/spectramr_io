use super::*;
use libdeflater::{CompressionLvl, Compressor};
use std::sync::atomic::{AtomicUsize, Ordering};

static N: AtomicUsize = AtomicUsize::new(0);

pub(super) fn dir() -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!(
        "gifti_{}_{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&d).unwrap();
    d
}

pub(super) fn b64(raw: &[u8]) -> String {
    const A: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::new();
    for g in raw.chunks(3) {
        let w = g
            .iter()
            .enumerate()
            .fold(0u32, |w, (i, &b)| w | u32::from(b) << (16 - 8 * i));
        for k in 0..4 {
            s.push(if k <= g.len() {
                A[(w >> (18 - 6 * k) & 63) as usize] as char
            } else {
                '='
            });
        }
    }
    s
}

pub(super) fn zlib(raw: &[u8]) -> Vec<u8> {
    let mut c = Compressor::new(CompressionLvl::default());
    let mut out = vec![0u8; c.zlib_compress_bound(raw.len())];
    let n = c.zlib_compress(raw, &mut out).unwrap();
    out.truncate(n);
    out
}

pub(super) fn attrs(dtype: &str, enc: &str, endian: &str, order: &str, dims: &[usize]) -> String {
    let d: String = dims
        .iter()
        .enumerate()
        .map(|(i, n)| format!(" Dim{i}=\"{n}\""))
        .collect();
    format!(
        "Intent=\"NIFTI_INTENT_NONE\" DataType=\"{dtype}\" ArrayIndexingOrder=\"{order}\" \
         Dimensionality=\"{}\"{d} Encoding=\"{enc}\" Endian=\"{endian}\"",
        dims.len()
    )
}

/// A file whose second array is garbage, which a first-array read must never look at.
pub(super) fn write(dir: &std::path::Path, attrs: &str, data: &str) -> std::path::PathBuf {
    let xml = format!(
        "<?xml version=\"1.0\"?><GIFTI Version=\"1.0\"><MetaData/><DataArray {attrs}>\
         <MetaData><MD><Name>a</Name><Value>b</Value></MD></MetaData><Data>{data}</Data>\
         </DataArray><DataArray DataType=\"BAD\"><Data>!</Data></DataArray></GIFTI>"
    );
    let p = dir.join("a.gii");
    std::fs::write(&p, xml).unwrap();
    p
}

pub(super) fn f32s(v: &[f32], be: bool) -> Vec<u8> {
    v.iter()
        .flat_map(|x| if be { x.to_be_bytes() } else { x.to_le_bytes() })
        .collect()
}

pub(super) const V: [f32; 6] = [1.5, -2.25, 0.1, 3.0e10, -0.0, 7.0];

#[test]
fn every_encoding_and_byte_order_gives_the_same_values() {
    for be in [false, true] {
        let endian = if be { "BigEndian" } else { "LittleEndian" };
        let raw = f32s(&V, be);
        let ascii = "1.5 -2.25\n0.1 3.0e10\n-0.0 7";
        let cases = [
            ("ASCII", ascii.to_string()),
            ("Base64Binary", b64(&raw)),
            ("GZipBase64Binary", b64(&zlib(&raw))),
        ];
        for (enc, data) in cases {
            let d = dir();
            let p = write(
                &d,
                &attrs("NIFTI_TYPE_FLOAT32", enc, endian, "RowMajorOrder", &[2, 3]),
                &data,
            );
            let s = read_gifti(&p).unwrap();
            assert_eq!(s.shape, [2, 3], "{enc}");
            assert!(!s.fortran);
            let bits: Vec<u32> = s.data.iter().map(|x| x.to_bits()).collect();
            let want: Vec<u32> = V.iter().map(|x| x.to_bits()).collect();
            assert_eq!(bits, want, "{enc} be={be}");
        }
    }
}

#[test]
fn external_file_with_offset_and_column_major() {
    let d = dir();
    let mut bytes = vec![0xAA; 5];
    bytes.extend(f32s(&V, false));
    std::fs::write(d.join("v.bin"), bytes).unwrap();
    let a = attrs(
        "NIFTI_TYPE_FLOAT32",
        "ExternalFileBinary",
        "LittleEndian",
        "ColumnMajorOrder",
        &[3, 2],
    );
    let p = write(
        &d,
        &format!("{a} ExternalFileName=\"v.bin\" ExternalFileOffset=\"5\""),
        "",
    );
    let s = read_gifti(&p).unwrap();
    assert!(s.fortran && s.shape == [3, 2]);
    assert_eq!(s.data, V);
}

#[test]
fn integer_types_cast_to_float32() {
    let d = dir();
    let raw: Vec<u8> = [-5i32, 70000, 3]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    let p = write(
        &d,
        &attrs(
            "NIFTI_TYPE_INT32",
            "Base64Binary",
            "LittleEndian",
            "RowMajorOrder",
            &[3],
        ),
        &b64(&raw),
    );
    assert_eq!(read_gifti(&p).unwrap().data, [-5.0, 70000.0, 3.0]);
    let p = write(
        &d,
        &attrs(
            "NIFTI_TYPE_UINT8",
            "ASCII",
            "LittleEndian",
            "RowMajorOrder",
            &[2],
        ),
        "7 255",
    );
    assert_eq!(read_gifti(&p).unwrap().data, [7.0, 255.0]);
}

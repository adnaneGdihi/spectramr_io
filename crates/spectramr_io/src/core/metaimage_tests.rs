//! MetaImage core: header refusals, the LPS affine, raw and zlib bodies, and path refusals.

use super::error::Error;
use super::metaimage::{MetaImage, header_affine};
use super::reader::Reader;
use super::select::{Ax, Form, Selector};
use super::text_header::sibling_path;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// A scratch directory for one test, removed when the guard drops, so no run leaves files in /tmp.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("dMH_mha_{}_{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn header(dims: &str, extra: &str, data: &str) -> String {
    format!(
        "ObjectType = Image\nNDims = 3\nDimSize = {dims}\nElementType = MET_UCHAR\n{extra}ElementDataFile = {data}\n"
    )
}

fn write_mha(dir: &Scratch, name: &str, head: &str, body: &[u8]) -> PathBuf {
    let p = dir.file(name);
    let mut b = head.as_bytes().to_vec();
    b.extend_from_slice(body);
    std::fs::write(&p, b).unwrap();
    p
}

fn last_axis(k: i64) -> Selector {
    Selector {
        items: vec![Ax::Ellipsis, Ax::Int(k)],
        form: Form::Tuple,
        repr: format!("(Ellipsis, {k})"),
        key: None,
    }
}

fn read_all<R: Reader>(p: &Path, sel: &Selector) -> (super::reader::Layout, Vec<u8>) {
    let src = R::open(p, sel).unwrap();
    let lay = src.layout();
    let mut out = vec![0u8; lay.nbytes().unwrap()];
    src.read_into(&mut out).unwrap();
    (lay, out)
}

#[test]
fn raw_local_round_trip_and_last_axis_slice() {
    let dir = Scratch::new();
    let data: Vec<u8> = (0..12).collect();
    let p = write_mha(&dir, "raw.mha", &header("3 2 2", "", "LOCAL"), &data);
    let (lay, all) = read_all::<MetaImage>(&p, &Selector::all());
    assert_eq!(lay.shape, vec![3, 2, 2]);
    assert_eq!(all, data);
    let (lay, slice) = read_all::<MetaImage>(&p, &last_axis(1));
    assert_eq!(lay.shape, vec![3, 2]);
    assert_eq!(slice, data[6..12]);
}

#[test]
fn zlib_body_round_trips_and_a_wrong_declared_size_raises() {
    let dir = Scratch::new();
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    let data: Vec<u8> = (0..64u8).cycle().take(256).collect();
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(&data).unwrap();
    let z = enc.finish().unwrap();
    let good = header(
        "8 8 4",
        &format!("CompressedData = True\nCompressedDataSize = {}\n", z.len()),
        "LOCAL",
    );
    let p = write_mha(&dir, "zlib_ok.mha", &good, &z);
    assert_eq!(read_all::<MetaImage>(&p, &Selector::all()).1, data);

    let long = header(
        "8 8 4",
        &format!(
            "CompressedData = True\nCompressedDataSize = {}\n",
            z.len() + 1
        ),
        "LOCAL",
    );
    let mut bytes = z.clone();
    bytes.push(0);
    let p = write_mha(&dir, "zlib_long.mha", &long, &bytes);
    let err = MetaImage::open(&p, &Selector::all())
        .and_then(|s| {
            let mut out = vec![0u8; s.layout().nbytes().unwrap()];
            s.read_into(&mut out)
        })
        .unwrap_err();
    assert!(
        matches!(err, Error::Value(ref m) if m.contains("declared compressed")),
        "{err}"
    );
}

#[test]
fn refuses_rotation_long_and_multichannel() {
    let dir = Scratch::new();
    for (extra, want) in [
        ("Rotation = 0 0 1\n", "Rotation"),
        ("ElementNumberOfChannels = 2\n", "ElementNumberOfChannels"),
    ] {
        let p = write_mha(
            &dir,
            "refuse.mha",
            &header("2 2 2", extra, "LOCAL"),
            &[0; 8],
        );
        let err = MetaImage::open(&p, &Selector::all()).err().unwrap();
        assert!(err.to_string().contains(want), "{err}");
    }
    let p = write_mha(
        &dir,
        "long.mha",
        "NDims = 3\nDimSize = 2 2 2\nElementType = MET_LONG\nElementDataFile = LOCAL\n",
        &[0; 8],
    );
    assert!(matches!(
        MetaImage::open(&p, &Selector::all()).err(),
        Some(Error::Unsupported(_))
    ));
}

#[test]
fn lps_affine_follows_transform_rows_and_spacing() {
    let dir = Scratch::new();
    let p = write_mha(
        &dir,
        "affine.mha",
        &header(
            "6 5 4",
            "ElementSpacing = 0.5 0.7 2\nTransformMatrix = 0 -1 0 1 0 0 0 0 1\nOffset = 10 -20 30\n",
            "LOCAL",
        ),
        &[0; 120],
    );
    let src = MetaImage::open(&p, &Selector::all()).unwrap();
    let attrs = src.attrs().unwrap();
    let aff = attrs.iter().find(|(k, _)| k == "affine").unwrap();
    let mat = super::metaimage::header_affine(&parse_for_test(&p)).unwrap();
    assert_eq!(mat[0][0], 0.0);
    assert!(
        (mat[1][0] - (-0.5)).abs() < 1e-12,
        "column 0 is TransformMatrix row 0 times spacing 0.5"
    );
    assert!((mat[0][1] - 0.7).abs() < 1e-12);
    assert_eq!(mat[2][2], 2.0);
    assert_eq!([mat[0][3], mat[1][3], mat[2][3]], [10.0, -20.0, 30.0]);
    assert!(matches!(aff.1, super::reader::Attr::Array(..)));
}

fn parse_for_test(p: &Path) -> super::metaimage_header::Header {
    let file = std::fs::File::open(p).unwrap();
    super::metaimage_header::parse(&mut std::io::BufReader::new(file)).unwrap()
}

#[test]
fn affine_is_absent_for_four_dimensions() {
    let dir = Scratch::new();
    let h = parse_for_test(&write_mha(
        &dir,
        "four.mha",
        "NDims = 4\nDimSize = 2 2 2 2\nElementType = MET_UCHAR\nElementDataFile = LOCAL\n",
        &[0; 16],
    ));
    assert!(header_affine(&h).is_none());
}

#[test]
fn external_data_file_path_is_refused_outside_the_directory() {
    let h = Scratch::new().file("ignored.mhd");
    for bad in ["../secret.raw", "/etc/passwd", "", "a/../../b.raw"] {
        assert!(sibling_path(&h, bad).is_err(), "{bad:?} must be refused");
    }
    assert!(sibling_path(&h, "sub/data.zraw").is_ok());
}

/// `HeaderSize = -1` sizes the data from the element count times the element width. A count of
/// `u64::MAX` at eight bytes overflows `u64`: a refusal, not a panic or a wrapped start.
#[test]
fn header_size_minus_one_refuses_a_byte_count_that_overflows() {
    let dir = Scratch::new();
    let head = "ObjectType = Image\nNDims = 1\nDimSize = 18446744073709551615\n\
                ElementType = MET_DOUBLE\nHeaderSize = -1\nElementDataFile = data.raw\n";
    write_mha(&dir, "data.raw", "", &[0u8; 64]);
    let p = write_mha(&dir, "v.mha", head, b"");
    match MetaImage::open(&p, &Selector::all()) {
        Err(Error::Value(_)) => {}
        Err(e) => panic!("wanted a ValueError, got {e}"),
        Ok(_) => panic!("an overflowing byte count was accepted"),
    }
}

#[test]
fn a_repeated_header_key_raises() {
    let dir = Scratch::new();
    let head = header("2 2 2", "DimSize = 2 2 2\n", "LOCAL");
    let p = write_mha(&dir, "dup.mha", &head, &[0; 8]);
    let err = MetaImage::open(&p, &Selector::all()).err().unwrap();
    assert!(format!("{err}").contains("repeats dimsize"), "{err}");
}

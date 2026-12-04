//! `Stream` against a raw DEFLATE encoding of known bytes: forward reads, a restart on a backwards
//! read, and the two tail checks (more output than declared, fewer).

use super::Stream;
use flate2::Compression;
use flate2::write::DeflateEncoder;
use std::io::Write;

fn sample(n: usize) -> Vec<u8> {
    (0..n)
        .map(|i| ((i * i) % 251) as u8 ^ (i / 97) as u8)
        .collect()
}

/// A file holding `packed` raw-deflate bytes of `data`, and the file opened for reading.
fn deflated(tag: &str, data: &[u8]) -> (std::fs::File, u64, u64, std::path::PathBuf) {
    let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
    enc.write_all(data).unwrap();
    let packed = enc.finish().unwrap();
    let path = std::env::temp_dir().join(format!("npz_stream_{tag}_{}", std::process::id()));
    let mut f = std::fs::File::create(&path).unwrap();
    f.write_all(b"PREFIX").unwrap();
    f.write_all(&packed).unwrap();
    drop(f);
    let f = std::fs::File::open(&path).unwrap();
    (f, 6, packed.len() as u64, path)
}

#[test]
fn forward_then_backward_reads_match_the_bytes() {
    let data = sample(70_000);
    let (f, start, packed, path) = deflated("fwd", &data);
    let mut s = Stream::new(f, start, packed, data.len() as u64).unwrap();
    let mut got = vec![0u8; 1000];
    for pos in (0..data.len() - 1000).step_by(4096) {
        s.read_exact_at(pos as u64, &mut got, "a").unwrap();
        assert_eq!(got, data[pos..pos + 1000]);
    }
    // A backwards read restarts the decoder and still returns the right bytes.
    s.read_exact_at(5, &mut got, "a").unwrap();
    assert_eq!(got, data[5..1005]);
    // The last bytes reach the member's end, where the tail is verified.
    let tail = data.len() - 300;
    let mut last = vec![0u8; 300];
    s.read_exact_at(tail as u64, &mut last, "a").unwrap();
    assert_eq!(last, data[tail..]);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn declared_size_short_of_the_output_is_refused_at_the_end() {
    let data = sample(5000);
    let (f, start, packed, path) = deflated("short", &data);
    let mut s = Stream::new(f, start, packed, data.len() as u64 - 16).unwrap();
    let mut buf = vec![0u8; data.len() - 16];
    let err = s.read_exact_at(0, &mut buf, "a").unwrap_err();
    assert!(format!("{err}").contains("past its declared size"), "{err}");
    std::fs::remove_file(path).unwrap();
}

#[test]
fn declared_size_beyond_the_output_is_refused() {
    let data = sample(5000);
    let (f, start, packed, path) = deflated("long", &data);
    let mut s = Stream::new(f, start, packed, data.len() as u64 + 16).unwrap();
    let mut buf = vec![0u8; data.len() + 16];
    let err = s.read_exact_at(0, &mut buf, "a").unwrap_err();
    assert!(
        format!("{err}").contains("ends before its declared size"),
        "{err}"
    );
    std::fs::remove_file(path).unwrap();
}

#[test]
fn read_past_the_declared_size_is_refused_before_decoding() {
    let data = sample(100);
    let (f, start, packed, path) = deflated("past", &data);
    let mut s = Stream::new(f, start, packed, 100).unwrap();
    let mut buf = [0u8; 8];
    assert!(s.read_exact_at(96, &mut buf, "a").is_err());
    std::fs::remove_file(path).unwrap();
}

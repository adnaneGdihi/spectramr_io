use super::*;
use std::io::Write;

fn gz(members: &[&[u8]]) -> Vec<u8> {
    let mut raw = Vec::new();
    for m in members {
        let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(6));
        e.write_all(m).unwrap();
        raw.extend(e.finish().unwrap());
    }
    raw
}

fn file(tag: &str, bytes: &[u8]) -> (std::path::PathBuf, File) {
    let p = std::env::temp_dir().join(format!("spectramr_gzidx_{tag}_{}", std::process::id()));
    std::fs::write(&p, bytes).unwrap();
    let f = File::open(&p).unwrap();
    (p, f)
}

fn data(n: usize) -> Vec<u8> {
    // Compressible but not trivial: a slow ramp with an LCG's noise in the low bits.
    let mut x = 12345u32;
    (0..n)
        .map(|i| {
            x = x.wrapping_mul(1_103_515_245).wrapping_add(12345);
            ((i / 300) as u8).wrapping_add((x >> 28) as u8)
        })
        .collect()
}

#[test]
fn any_range_through_the_index_is_the_stream() {
    let d = data(3 << 20);
    let (p, f) = file("ranges", &gz(&[&d]));
    let idx = build(&f, 64 << 10).unwrap().expect("single member");
    assert_eq!(idx.len, d.len() as u64);
    assert!(idx.points.len() > 40, "{}", idx.points.len());
    for (at, n) in [
        (0usize, 10usize),
        (65_536, 70_000),
        (1_000_003, 1),
        (d.len() - 5, 5),
        (2_500_000, 400_000),
    ] {
        let mut out = vec![0u8; n];
        assert_eq!(read_at(&f, &idx, at as u64, &mut out).unwrap(), n);
        assert_eq!(out, d[at..at + n], "at {at}");
    }
    let mut past = vec![0u8; 10];
    assert_eq!(read_at(&f, &idx, d.len() as u64 - 4, &mut past).unwrap(), 4);
    std::fs::remove_file(&p).unwrap();
}

#[test]
fn multi_member_is_not_indexed_and_corruption_raises() {
    let d = data(200_000);
    let (p, f) = file("multi", &gz(&[&d[..100_000], &d[100_000..]]));
    assert!(build(&f, 1 << 16).unwrap().is_none());
    std::fs::remove_file(&p).unwrap();
    let mut raw = gz(&[&d]);
    let n = raw.len();
    raw[n - 6] ^= 0xFF; // CRC byte
    let (p, f) = file("crc", &raw);
    assert!(build(&f, 1 << 16).is_err());
    std::fs::remove_file(&p).unwrap();
    let mut padded = gz(&[&d]);
    padded.extend_from_slice(&[0u8; 512]);
    let (p, f) = file("pad", &padded);
    assert_eq!(build(&f, 1 << 16).unwrap().unwrap().len, d.len() as u64);
    std::fs::remove_file(&p).unwrap();
}

#[test]
fn the_index_is_built_once_per_file_identity() {
    let d = data(300_000);
    let (p, f) = file("memo", &gz(&[&d]));
    let fresh = memoised(&f).unwrap().expect("indexed");
    let again = memoised(&f).unwrap().expect("indexed");
    assert!(
        !Arc::ptr_eq(&fresh, &again),
        "a racy file's index is built and not kept"
    );
    // Past the racy window the memo keeps it.
    std::thread::sleep(std::time::Duration::from_nanos(
        read_cache::RACY_NS as u64 + 100_000_000,
    ));
    let a = memoised(&f).unwrap().expect("indexed");
    let b = memoised(&f).unwrap().expect("indexed");
    assert!(Arc::ptr_eq(&a, &b));
    let (q, g) = file("memo_multi", &gz(&[&d[..10], &d[10..]]));
    assert!(memoised(&g).unwrap().is_none());
    std::fs::remove_file(&p).unwrap();
    std::fs::remove_file(&q).unwrap();
}

#[test]
fn a_truncated_or_corrupt_stream_is_not_indexed() {
    let d = data(300_000);
    let raw = gz(&[&d]);
    let (p, f) = file("trunc", &raw[..raw.len() / 2]);
    assert!(build(&f, 1 << 16).is_err());
    assert!(memoised(&f).unwrap().is_none());
    std::fs::remove_file(&p).unwrap();
}

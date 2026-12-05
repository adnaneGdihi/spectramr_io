use super::*;
use libdeflater::Decompressor;

fn sample(n: usize) -> Vec<u8> {
    // Compressible but not constant: a slow ramp with a pseudo-random low bit.
    (0..n)
        .map(|i| ((i / 97) as u8).wrapping_add((i.wrapping_mul(2654435761) >> 7) as u8 & 1))
        .collect()
}

fn gunzip_one(gz: &[u8], n: usize) -> Vec<u8> {
    let mut out = vec![0u8; n];
    let got = Decompressor::new().gzip_decompress(gz, &mut out).unwrap();
    out.truncate(got);
    out
}

#[test]
fn one_thread_is_one_member_that_round_trips() {
    for n in [0, 1, 4097, MIN_BLOCK + 3] {
        let data = sample(n);
        let gz = compress(&data, 6, 1).unwrap();
        assert_eq!(gunzip_one(&gz, n), data);
    }
}

#[test]
fn header_is_fixed_so_bytes_are_reproducible() {
    let data = sample(10_000);
    let a = compress(&data, 6, 1).unwrap();
    assert_eq!(&a[..4], &[0x1f, 0x8b, 8, 0]); // magic, deflate, no FNAME/FEXTRA
    assert_eq!(&a[4..8], &[0, 0, 0, 0]); // MTIME 0
    assert_eq!(a, compress(&data, 6, 1).unwrap());
}

#[test]
fn threads_split_into_members_of_at_least_min_block() {
    let data = sample(3 * MIN_BLOCK + 11);
    let gz = compress(&data, 6, 4).unwrap();
    let block = block_len(data.len(), 4);
    assert!(block >= MIN_BLOCK);
    let expected: Vec<u8> = data
        .chunks(block)
        .flat_map(|c| compress(c, 6, 1).unwrap())
        .collect();
    assert_eq!(gz, expected);
    // Small inputs stay one member even when threads are asked for.
    let small = sample(1000);
    assert_eq!(
        compress(&small, 6, 8).unwrap(),
        compress(&small, 6, 1).unwrap()
    );
}

#[test]
fn levels_outside_1_to_12_and_zero_threads_are_rejected() {
    for bad in [0, 13, -1] {
        assert!(compress(b"x", bad, 1).is_err());
    }
    assert!(compress(b"x", 6, 0).is_err());
    for ok in 1..=12 {
        assert_eq!(gunzip_one(&compress(b"abc", ok, 1).unwrap(), 3), b"abc");
    }
}

#[test]
fn write_file_creates_then_truncates_the_given_path() {
    let d = std::env::temp_dir().join(format!("spectramr_native_wf_{}", std::process::id()));
    fs::create_dir_all(&d).unwrap();
    let target = d.join("x.nii.gz");
    write_file(&target, b"a longer payload").unwrap();
    write_file(&target, b"short").unwrap();
    assert_eq!(fs::read(&target).unwrap(), b"short");
    assert_eq!(fs::read_dir(&d).unwrap().count(), 1);
    assert!(write_file(&d.join("missing").join("y"), b"z").is_err());
    fs::remove_dir_all(d).unwrap();
}

fn gunzip_all(gz: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    std::io::Read::read_to_end(&mut flate2::read::MultiGzDecoder::new(gz), &mut out).unwrap();
    out
}

#[test]
fn members_stream_fixed_blocks_whatever_the_thread_count() {
    let data = sample(2 * MIN_BLOCK + 5);
    let run = |threads: usize, piece: usize| {
        let mut m = Members::new(Vec::new(), 1, threads).unwrap();
        for c in data.chunks(piece) {
            m.write_all(c).unwrap();
        }
        m.finish().unwrap()
    };
    let one = run(1, 7777);
    assert_eq!(
        one,
        run(3, MIN_BLOCK + 1),
        "bytes depend on the data and level only"
    );
    assert_eq!(gunzip_all(&one), data);
    assert_eq!(gunzip_one(&one, MIN_BLOCK), data[..MIN_BLOCK]);
}

#[test]
fn members_of_nothing_is_one_empty_member() {
    let gz = Members::new(Vec::new(), 1, 1).unwrap().finish().unwrap();
    assert_eq!(&gz[..2], &[0x1f, 0x8b]);
    assert!(gunzip_all(&gz).is_empty());
    assert!(Members::new(Vec::new(), 0, 1).is_err());
    assert!(Members::new(Vec::new(), 1, 0).is_err());
}

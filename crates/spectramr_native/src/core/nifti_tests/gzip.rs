use super::super::super::nifti_gzip::{Stream, inflate_into, isize_hint};
use super::*;
use libdeflater::{CompressionLvl, Compressor};

#[test]
fn the_stream_spans_members_and_stops_where_asked() {
    let parts: Vec<Vec<u8>> = (0..4u8).map(|i| vec![i; 100_000]).collect();
    let mut c = Compressor::new(CompressionLvl::new(6).unwrap());
    let gz: Vec<u8> = parts
        .iter()
        .flat_map(|p| {
            let mut z = vec![0u8; c.gzip_compress_bound(p.len())];
            let n = c.gzip_compress(p, &mut z).unwrap();
            z.truncate(n);
            z
        })
        .collect();
    let whole = parts.concat();
    let mut s = Stream::new(gz.as_slice());
    assert_eq!(s.skip(90_000).unwrap(), 90_000);
    let mut mid = vec![0u8; 60_000]; // crosses the first member boundary
    assert_eq!(s.read_up_to(&mut mid).unwrap(), 60_000);
    assert_eq!((mid.as_slice(), s.pos), (&whole[90_000..150_000], 150_000));
    // Asking past the end is a short count, not an error.
    assert_eq!(s.skip(1_000_000).unwrap(), 250_000);
    assert_eq!(s.read_up_to(&mut mid).unwrap(), 0);
    // A stream cut inside a member raises once the read reaches the cut.
    let mut all = vec![0u8; 400_000];
    assert!(
        Stream::new(&gz[..gz.len() / 2])
            .read_up_to(&mut all)
            .is_err()
    );
    // Zero padding after the last member is the end of the stream; other bytes there raise.
    let mut padded = gz.clone();
    padded.extend_from_slice(&[0u8; 700]);
    let mut s = Stream::new(padded.as_slice());
    assert_eq!(s.read_up_to(&mut all).unwrap(), 400_000);
    s.verify_if_ended().unwrap();
    let mut junk = padded.clone();
    junk.push(7);
    let mut s = Stream::new(junk.as_slice());
    assert_eq!(s.read_up_to(&mut all).unwrap(), 400_000);
    assert!(s.verify_if_ended().is_err());
}

#[test]
fn a_read_that_ends_on_a_member_verifies_its_crc() {
    // flate2 checks a member on the read after its last byte, so a buffer that the stream fills
    // exactly returned corrupted bytes without an error until the read asked for the check.
    let data: Vec<u8> = (0..50_000u32).map(|i| (i % 251) as u8).collect();
    let mut c = Compressor::new(CompressionLvl::new(1).unwrap());
    let mut gz = vec![0u8; c.gzip_compress_bound(data.len())];
    let n = c.gzip_compress(&data, &mut gz).unwrap();
    gz.truncate(n);
    let at = gz.len() - 6; // inside the CRC field
    gz[at] ^= 0x55;
    let mut out = vec![0u8; data.len()];
    let mut s = Stream::new(gz.as_slice());
    assert_eq!(s.read_up_to(&mut out).unwrap(), data.len());
    assert_eq!(out, data); // the voxels inflate; only the check can tell
    assert!(s.verify_if_ended().is_err());
    // A read that stops inside the member does not reach the check and does not raise.
    let mut s = Stream::new(gz.as_slice());
    assert_eq!(s.read_up_to(&mut out[..100]).unwrap(), 100);
    s.verify_if_ended().unwrap();
}

#[test]
fn inflate_into_fills_a_caller_buffer_or_declines() {
    let mut c = Compressor::new(CompressionLvl::new(6).unwrap());
    let gzip = |d: &[u8], c: &mut Compressor| {
        let mut z = vec![0u8; c.gzip_compress_bound(d.len())];
        let n = c.gzip_compress(d, &mut z).unwrap();
        z.truncate(n);
        z
    };
    let (a, b) = (vec![7u8; 5000], vec![9u8; 3000]);
    let one = gzip(&a, &mut c);
    assert_eq!(isize_hint(&one), 5000);
    let mut out = vec![0u8; 5000];
    assert_eq!(inflate_into(&one, &mut out).unwrap(), Some(5000));
    assert_eq!(out, a);
    // Two members: ISIZE names the last one only, so its buffer is too small and the call declines.
    let two = [one, gzip(&b, &mut c)].concat();
    let mut small = vec![0u8; isize_hint(&two)];
    assert_eq!(inflate_into(&two, &mut small).unwrap(), None);
    let mut big = vec![0u8; 8000];
    assert_eq!(inflate_into(&two, &mut big).unwrap(), Some(8000));
    assert_eq!(big, [a, b].concat());
}

#[test]
fn a_gz_read_inflates_what_the_header_declares_and_no_more() {
    // 2x3 int16 declared, then 64 MiB of zeros in the same member (a 62 KiB file).
    let mut file = header1(&[2, 3], 4, false, |_, _| {});
    file.extend((0..6i16).flat_map(i16::to_le_bytes));
    file.resize(file.len() + (64 << 20), 0);
    let mut c = Compressor::new(CompressionLvl::new(1).unwrap());
    let mut z = vec![0u8; c.gzip_compress_bound(file.len())];
    let n = c.gzip_compress(&file, &mut z).unwrap();
    let dir = std::env::temp_dir().join(format!("nifti_declared_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("b.nii.gz");
    std::fs::write(&path, &z[..n]).unwrap();
    for (sel, want) in [(Select::All, 0..6i16), (Select::Last(2), 4..6)] {
        let started = std::time::Instant::now();
        let p = open(read_input(&path, sel).unwrap(), sel).unwrap();
        let mut out = vec![0u8; p.n_elems * 2];
        p.fill(&mut out).unwrap();
        let want: Vec<u8> = want.flat_map(i16::to_le_bytes).collect();
        assert_eq!(out, want);
        // Loose on purpose (debug builds, loaded nodes): the bound that matters is the
        // allocation, which `plan_gz` refuses from the header.
        assert!(
            started.elapsed().as_millis() < 2000,
            "{:?}",
            started.elapsed()
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

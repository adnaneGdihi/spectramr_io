use super::super::super::nifti_gzip::{inflate, inflate_into, isize_hint};
use libdeflater::{CompressionLvl, Compressor};

#[test]
fn inflate_spans_members_and_stops_once_the_target_is_covered() {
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
    let all = inflate(&gz, |_| Ok(None)).unwrap();
    assert_eq!(all, parts.concat());
    let head = inflate(&gz, |b| Ok((b.len() >= 10).then_some(150_000))).unwrap();
    assert_eq!(head, parts[..2].concat());
    let padded = [gz.clone(), vec![0u8; 8]].concat();
    assert_eq!(inflate(&padded, |_| Ok(None)).unwrap().len(), 400_000);
    let junk = [gz, b"junk".to_vec()].concat();
    assert!(inflate(&junk, |_| Ok(None)).is_err());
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
fn inflate_bounds_a_header_driven_target() {
    let mut gz = Compressor::new(CompressionLvl::new(1).unwrap());
    let src = vec![3u8; 5000];
    let mut z = vec![0u8; gz.gzip_compress_bound(src.len())];
    let n = gz.gzip_compress(&src, &mut z).unwrap();
    // A target no stream can reach inflates what there is instead of reserving it.
    let got = inflate(&z[..n], |_| Ok(Some(usize::MAX))).unwrap();
    assert_eq!(got, src);
}

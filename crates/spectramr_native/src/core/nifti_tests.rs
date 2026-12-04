use super::super::convert::{scale_into, swap_in_place};
use super::super::nifti_affine::quat_to_rotation;
use super::super::nifti_data::{Opened, Select, open, read_input};
use super::super::nifti_gzip::{Stream, inflate_into, isize_hint};
use super::*;
use libdeflater::{CompressionLvl, Compressor};

/// A single-file NIfTI-1 header (348 bytes + 4-byte extension flag) in either byte order.
fn header1(dims: &[i16], datatype: i16, be: bool, f: impl Fn(&mut Vec<u8>, bool)) -> Vec<u8> {
    let mut h = vec![0u8; 352];
    let put = |h: &mut Vec<u8>, at: usize, b: &[u8]| {
        let mut b = b.to_vec();
        if be {
            b.reverse();
        }
        h[at..at + b.len()].copy_from_slice(&b);
    };
    put(&mut h, 0, &348i32.to_le_bytes());
    put(&mut h, 40, &(dims.len() as i16).to_le_bytes());
    for (i, d) in dims.iter().enumerate() {
        put(&mut h, 42 + 2 * i, &d.to_le_bytes());
    }
    put(&mut h, 70, &datatype.to_le_bytes());
    for i in 0..8 {
        put(&mut h, 76 + 4 * i, &1f32.to_le_bytes());
    }
    put(&mut h, 108, &352f32.to_le_bytes());
    put(&mut h, 112, &1f32.to_le_bytes());
    h[344..348].copy_from_slice(b"n+1\0");
    f(&mut h, be);
    h
}

fn set_f32(h: &mut [u8], at: usize, v: f32, be: bool) {
    let b = if be { v.to_be_bytes() } else { v.to_le_bytes() };
    h[at..at + 4].copy_from_slice(&b);
}

fn set_i16(h: &mut [u8], at: usize, v: i16, be: bool) {
    let b = if be { v.to_be_bytes() } else { v.to_le_bytes() };
    h[at..at + 2].copy_from_slice(&b);
}

fn open_path(p: &std::path::Path, sel: Select) -> Result<Opened> {
    open(read_input(p)?, sel)
}

#[test]
fn both_byte_orders_parse_to_the_same_header() {
    for be in [false, true] {
        let h = header1(&[4, 5, 6], 4, be, |h, be| {
            set_f32(h, 80, 2.5, be);
            set_f32(h, 112, 0.5, be);
            set_f32(h, 116, -3.0, be);
            set_i16(h, 254, 2, be);
            set_f32(h, 280, 7.0, be);
        });
        let p = parse_header(&h).unwrap();
        assert_eq!(p.big_endian, be);
        assert_eq!(
            (p.version, p.dims.clone(), p.dtype),
            (1, vec![4, 5, 6], DType::I16)
        );
        assert_eq!((p.pixdim[1], p.vox_offset), (2.5, 352));
        assert_eq!(p.scaling().unwrap(), Some((0.5, -3.0)));
        assert_eq!((p.sform_code, p.affine().unwrap()[0][0]), (2, 7.0));
    }
}

#[test]
fn load_time_fixes_match_nibabel() {
    let h = header1(&[2, 3, 4], 4, false, |h, be| {
        set_f32(h, 76, 0.0, be); // qfac 0 -> 1
        set_f32(h, 80, -2.0, be); // negative -> abs
        set_f32(h, 84, 0.0, be); // zero -> 1
        set_i16(h, 252, 6, be); // unknown qform code -> 0
        set_i16(h, 254, -1, be); // unknown sform code -> 0
    });
    let p = parse_header(&h).unwrap();
    assert_eq!(&p.pixdim[..4], &[1.0, 2.0, 1.0, 1.0]);
    assert_eq!((p.qform_code, p.sform_code), (0, 0));
    assert_eq!(p.spacing(), vec![2.0, 1.0, 1.0]);
    // Base affine: x flipped, origin at the volume centre.
    let a = p.affine().unwrap();
    assert_eq!(a[0], [-2.0, 0.0, 0.0, 1.0]);
    assert_eq!(a[2], [0.0, 0.0, 1.0, -1.5]);
}

#[test]
fn scaling_follows_nibabel_rules() {
    let with = |s: f32, i: f32| {
        let h = header1(&[2], 4, false, |h, be| {
            set_f32(h, 112, s, be);
            set_f32(h, 116, i, be);
        });
        parse_header(&h).unwrap().scaling()
    };
    assert_eq!(with(0.0, 5.0).unwrap(), None);
    assert_eq!(with(f32::NAN, 5.0).unwrap(), None);
    assert_eq!(with(f32::INFINITY, 5.0).unwrap(), None);
    assert_eq!(with(1.0, 0.0).unwrap(), None);
    assert_eq!(with(1.0, 5.0).unwrap(), Some((1.0, 5.0)));
    assert!(with(2.0, f32::NAN).is_err());
}

#[test]
fn unsupported_inputs_raise_with_the_reason() {
    let msg = |b: Vec<u8>| parse_header(&b).unwrap_err().to_string();
    assert!(msg(header1(&[2], 32, false, |_, _| ())).contains("datatype code 32"));
    assert!(msg(header1(&[2], 128, false, |_, _| ())).contains("datatype code 128"));
    let mut pair = header1(&[2], 4, false, |_, _| ());
    pair[344..348].copy_from_slice(b"ni1\0");
    assert!(msg(pair).contains("pairs"));
    assert!(msg(header1(&[2], 4, false, |h, be| set_f32(h, 108, 0.0, be))).contains("vox_offset"));
    assert!(msg(vec![0u8; 400]).contains("sizeof_hdr"));
}

#[test]
fn quaternion_identity_and_invalid_norm() {
    let f64s = |r: [[super::super::nifti_x87::F80; 3]; 3]| r.map(|row| row.map(|v| v.to_f64()));
    let r = f64s(quat_to_rotation([0.0, 0.0, 0.0], 1).unwrap());
    assert_eq!(r, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
    assert!(quat_to_rotation([0.6, 0.6, 0.6], 1).is_err());
    // 180 degrees about z: b = c = 0, d = 1, so w = 0.
    let r = f64s(quat_to_rotation([0.0, 0.0, 1.0], 1).unwrap());
    assert_eq!((r[0][0], r[1][1]), (-1.0, -1.0));
}

#[test]
fn x87_ops_round_in_extended_precision() {
    use super::super::nifti_x87::F80;
    let (a, b) = (F80::from_f64(1.0), F80::from_f64(3.0));
    let third = a.div(b);
    // 1/3 in 64-bit mantissa, times 3, is 1 - 2^-64 -> rounds to exactly 1.0 as f64.
    assert_eq!(third.mul(b).to_f64(), 1.0);
    assert_eq!(b.sub(a).to_f64(), 2.0, "fsub must be a - b");
    assert_eq!(a.div(b).to_f64(), 1.0 / 3.0);
    assert_eq!(F80::from_f64(2.0).sqrt().to_f64(), 2f64.sqrt());
    // 1 + 2^-60 survives in 80-bit (64-bit mantissa) and vanishes in f64.
    let tiny = F80::from_f64(2f64.powi(-60));
    assert_eq!(a.add(tiny).sub(a).to_f64(), 2f64.powi(-60));
}

#[test]
fn slices_index_the_last_axis_and_reject_out_of_range() {
    let dims = [3usize, 4, 5];
    let total = 60;
    let mut gz = Compressor::new(CompressionLvl::new(1).unwrap());
    let h = header1(&[3, 4, 5], 512, false, |_, _| ());
    let data: Vec<u8> = (0..total as u16).flat_map(|v| v.to_le_bytes()).collect();
    let file = [h, data.clone()].concat();
    let dir = std::env::temp_dir().join(format!("nifti_rs_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let raw = dir.join("v.nii");
    std::fs::write(&raw, &file).unwrap();
    let mut z = vec![0u8; gz.gzip_compress_bound(file.len())];
    let n = gz.gzip_compress(&file, &mut z).unwrap();
    let zp = dir.join("v.nii.gz");
    std::fs::write(&zp, &z[..n]).unwrap();
    for p in [&raw, &zp] {
        for (k, want) in [(0i64, 0usize), (4, 4), (-1, 4), (-5, 0)] {
            let o = open_path(p, Select::Last(k)).unwrap();
            assert_eq!(o.out_shape, dims[..2].to_vec());
            let mut out = vec![0u8; 24];
            o.fill(&mut out).unwrap();
            assert_eq!(out, data[want * 24..(want + 1) * 24]);
        }
        assert!(matches!(
            open_path(p, Select::Last(5)),
            Err(Error::Index(_))
        ));
        assert!(matches!(
            open_path(p, Select::Last(-6)),
            Err(Error::Index(_))
        ));
    }
    std::fs::write(&raw, &file[..file.len() - 1]).unwrap();
    let err = open_path(&raw, Select::All)
        .err()
        .expect("a truncated file must raise");
    assert!(err.to_string().contains("truncated"));
    std::fs::remove_dir_all(&dir).unwrap();
}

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
fn scaling_is_two_rounded_f64_ops_then_a_cast() {
    let vals: [i16; 5] = [-32768, -1, 0, 1234, 32767];
    let (slope, inter) = (0.1f32 as f64, -3.3f32 as f64);
    for swap in [false, true] {
        let src: Vec<u8> = vals
            .iter()
            .flat_map(|v| {
                if swap {
                    v.to_be_bytes()
                } else {
                    v.to_ne_bytes()
                }
            })
            .collect();
        let mut dst = [0f32; 5];
        scale_into(DType::I16, &src, swap, slope, inter, &mut dst);
        for (v, o) in vals.iter().zip(dst) {
            assert_eq!(o.to_bits(), ((*v as f64 * slope + inter) as f32).to_bits());
        }
    }
}

#[test]
fn swap_reverses_each_element() {
    for size in [2usize, 4, 8] {
        let mut b: Vec<u8> = (0..size as u8 * 3).collect();
        let want: Vec<u8> = b
            .chunks(size)
            .flat_map(|c| c.iter().rev().copied())
            .collect();
        swap_in_place(&mut b, size);
        assert_eq!(b, want);
    }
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
fn vox_offset_beyond_the_data_raises_instead_of_wrapping() {
    let dir = std::env::temp_dir().join(format!("nifti_rs_off_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let data = vec![7u8; 60 * 2];
    let mut gz = Compressor::new(CompressionLvl::new(1).unwrap());
    // f32::MAX saturates to u64::MAX; 1e6 is finite but past the end of the file.
    for off in [f32::MAX, 1.8446744e19, 1.0e6, 472.0] {
        let h = header1(&[3, 4, 5], 512, false, |h, be| set_f32(h, 108, off, be));
        let file = [h, data.clone()].concat();
        let raw = dir.join("o.nii");
        std::fs::write(&raw, &file).unwrap();
        let mut z = vec![0u8; gz.gzip_compress_bound(file.len())];
        let n = gz.gzip_compress(&file, &mut z).unwrap();
        let zp = dir.join("o.nii.gz");
        std::fs::write(&zp, &z[..n]).unwrap();
        for p in [&raw, &zp] {
            for sel in [Select::All, Select::Last(4)] {
                // A `.nii.gz` learns its stream length only by inflating, so it raises in `fill`.
                let read = open_path(p, sel).and_then(|o| {
                    let mut out = vec![0u8; o.n_elems * 2];
                    o.fill(&mut out)
                });
                let err = read.expect_err("must raise");
                assert!(
                    matches!(err, Error::Value(ref m) if m.contains("vox_offset")),
                    "{off} {p:?} {sel:?}: {err}"
                );
            }
        }
        let plan = super::super::nifti_data::plan_stream(&file, Select::All);
        assert!(plan.is_err(), "{off}: plan_stream must raise");
    }
    std::fs::remove_dir_all(&dir).unwrap();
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
        let p = open(read_input(&path).unwrap(), sel).unwrap();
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

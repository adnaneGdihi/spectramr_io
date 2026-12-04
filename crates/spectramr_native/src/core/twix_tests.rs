//! The TWIX rules that need no Python: the EvalInfoMask classes, the line sizes of the two
//! layouts, the multiraid table bounds and the protocol scalars.

use super::error::Error;
use super::twix_mdh::{Class, Format, PATREFANDIMASCAN, PATREFSCAN, PHASCOR, bit, classify};
use super::twix_meas::{locate, protocol};
use std::path::PathBuf;

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("spectramr_twix_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&d).expect("scratch dir");
    d.join("f.dat")
}

#[test]
fn classes_follow_the_image_scan_rule() {
    assert_eq!(classify(0), Class::Imaging);
    assert_eq!(classify(bit(0)), Class::AcqEnd);
    assert_eq!(classify(bit(5) | bit(0)), Class::AcqEnd);
    assert_eq!(classify(bit(5)), Class::Sync);
    assert_eq!(classify(bit(1)), Class::Feedback);
    assert_eq!(classify(bit(25)), Class::Noise);
    assert_eq!(classify(bit(PHASCOR)), Class::PhaseCorrection);
    assert_eq!(classify(bit(PATREFSCAN)), Class::PatRef);
    assert_eq!(
        classify(bit(PATREFSCAN) | bit(PATREFANDIMASCAN)),
        Class::Imaging
    );
    assert_eq!(classify(bit(60)), Class::Other);
}

#[test]
fn line_size_follows_each_layout() {
    // VD: 192-byte scan header, then per channel 32 + 8 x samples.
    assert_eq!(Format::Vd.line_bytes(5, 1), Some(192 + 32 + 40));
    // VB: per channel a 128-byte MDH + 8 x samples, no separate line header.
    assert_eq!(Format::Vb.line_bytes(5, 1), Some(128 + 40));
    assert_eq!(
        Format::Vd.line_bytes(u16::MAX, u16::MAX),
        Some(192 + 65535 * (32 + 8 * 65535))
    );
}

#[test]
fn multiraid_entry_past_the_file_raises() {
    let path = scratch("multiraid_bounds");
    let mut b = Vec::new();
    b.extend_from_slice(&8u32.to_le_bytes()); // hdSize
    b.extend_from_slice(&1u32.to_le_bytes()); // count
    b.extend_from_slice(&[0u8; 8]); // measId, fileId
    b.extend_from_slice(&(1u64 << 40).to_le_bytes()); // off
    b.extend_from_slice(&64u64.to_le_bytes()); // len
    b.extend_from_slice(&[0u8; 128]); // names
    std::fs::write(&path, &b).expect("write");
    let f = std::fs::File::open(&path).expect("open");
    let len = f.metadata().expect("meta").len();
    match locate(&f, len) {
        Err(Error::Value(m)) => assert!(m.contains("past"), "{m}"),
        other => panic!("expected a ValueError, got {other:?}"),
    }
}

#[test]
fn multiraid_table_past_the_file_raises() {
    let path = scratch("multiraid_table");
    let mut b = Vec::new();
    b.extend_from_slice(&8u32.to_le_bytes());
    b.extend_from_slice(&64u32.to_le_bytes()); // 64 entries cannot fit in 16 bytes
    std::fs::write(&path, &b).expect("write");
    let f = std::fs::File::open(&path).expect("open");
    let len = f.metadata().expect("meta").len();
    assert!(matches!(locate(&f, len), Err(Error::Value(_))));
}

#[test]
fn protocol_scalars_are_read_or_none() {
    let text = b"### ASCCONV BEGIN ###\nsKSpace.lBaseResolution = 256\n\
        sSliceArray.asSlice[0].dReadoutFOV = 220.5\nalTR[0] = 2500000\n\
        alTE[0] = \"x\"\n### ASCCONV END ###\n";
    let p = protocol(text);
    assert_eq!(p.base_resolution, Some(256));
    assert_eq!(p.readout_fov_mm, Some(220.5));
    assert_eq!(p.tr_us, Some(2_500_000));
    assert_eq!(p.te_us, None);
    assert_eq!(p.flip_deg, None);
}

use super::*;
use libdeflater::{CompressionLvl, Compressor};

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
        let plan = super::super::super::nifti_data::plan_stream(&file, Select::All);
        assert!(plan.is_err(), "{off}: plan_stream must raise");
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

//! A converted plain run long enough to be split over threads, against index arithmetic.

use super::super::dtype::DType;
use super::{BLOCK, Lane, convert_plain};

#[test]
fn a_split_run_converts_every_element_in_place() {
    let n = 3 * BLOCK / 2 + 77;
    let (pos, at) = (5u64, 2usize);
    let mut bytes = vec![0u8; pos as usize];
    bytes.extend((0..n).flat_map(|i| ((i % 30_011) as i16).to_le_bytes()));
    let path = std::env::temp_dir().join(format!("spectramr_mat_split_{}", std::process::id()));
    std::fs::write(&path, &bytes).expect("write");
    let file = std::fs::File::open(&path).expect("open");
    let lane = Lane {
        dt: DType::F64,
        esz: 8,
        off: 0,
        w: 8,
        complex: false,
        big: false,
        mi: 3,
    };
    let mut out = vec![0u8; (at + n) * 8];
    convert_plain(&file, pos, lane, &mut out, at, n).expect("convert");
    std::fs::remove_file(&path).ok();
    for (i, got) in out.as_chunks::<8>().0.iter().enumerate() {
        let want = i.checked_sub(at).map_or(0, |k| k % 30_011);
        assert_eq!(f64::from_le_bytes(*got), want as f64, "element {i}");
    }
}

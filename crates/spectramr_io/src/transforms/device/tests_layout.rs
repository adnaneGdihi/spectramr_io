//! The plan `_EnsureMinimumSpatialSize` describes: per-axis constant-pad maps repeated per item,
//! `[o0, o1, o2, 0]` params, and the acquired-extent shift appended as params 4..7.

use super::super::super::core::dtype::DType;
use super::super::super::core::meta::Meta;
use super::tests::{call, t};
use super::*;

const N: &str = "_EnsureMinimumSpatialSize";

fn plan(inputs: &[(String, TensorDesc)], min: [i64; 3]) -> Result<Plan> {
    let b = inputs[0].1.shape[0];
    let o = vec![(
        "min_size".to_string(),
        Meta::Tuple(min.iter().map(|&v| Meta::Int(v)).collect()),
    )];
    let items = vec![o; b];
    Ok(describe(&call(N, inputs, &items, &[]))?.unwrap())
}

/// The table bytes: every item's three maps, padded to 16, then one zeroed 16-byte fill per
/// item and key.
fn tables(maps: [&[i32]; 3], b: usize, keys: usize) -> Vec<u8> {
    let mut v = Vec::new();
    for _ in 0..b {
        v.extend(
            maps.iter()
                .flat_map(|m| m.iter().flat_map(|x| x.to_ne_bytes())),
        );
    }
    v.resize(v.len().div_ceil(16) * 16 + 16 * b * keys, 0);
    v
}

fn img(shape: &[usize]) -> [(String, TensorDesc); 1] {
    [("input".into(), t(shape, DType::F32))]
}

#[test]
fn the_maps_follow_the_minimum_per_axis() {
    type Row = ([usize; 5], [i64; 3], [&'static [i32]; 3], [f64; 3]);
    let rows: [Row; 4] = [
        // an odd diff leads with the smaller half
        (
            [1, 1, 4, 3, 2],
            [7, 1, 2],
            [&[-1, 0, 1, 2, 3, -1, -1], &[0, 1, 2], &[0, 1]],
            [7.0, 3.0, 2.0],
        ),
        // an even diff splits in half and z pads too
        (
            [1, 1, 4, 3, 2],
            [8, 3, 4],
            [&[-1, -1, 0, 1, 2, 3, -1, -1], &[0, 1, 2], &[-1, 0, 1, -1]],
            [8.0, 3.0, 4.0],
        ),
        // a minimum of at most one, or not above the extent, is the identity
        (
            [1, 1, 4, 3, 2],
            [0, 1, 2],
            [&[0, 1, 2, 3], &[0, 1, 2], &[0, 1]],
            [4.0, 3.0, 2.0],
        ),
        // a singleton z pads in 5-D
        (
            [1, 1, 2, 2, 1],
            [2, 2, 3],
            [&[0, 1], &[0, 1], &[-1, 0, -1]],
            [2.0, 2.0, 3.0],
        ),
    ];
    for (shape, min, maps, o) in rows {
        let p = plan(&img(&shape), min).unwrap();
        assert_eq!(p.tables, tables(maps, 1, 1), "{shape:?} {min:?}");
        assert_eq!(p.params, [o[0], o[1], o[2], 0.0], "{shape:?} {min:?}");
    }
    let p = plan(&img(&[1, 1, 4, 3, 2]), [7, 1, 2]).unwrap();
    assert_eq!(p.reads, ["input"]);
    assert_eq!(p.outputs[0].shape, [1, 1, 7, 3, 2]);
}

#[test]
fn a_four_d_batch_repeats_the_maps_per_item_and_refuses_a_z_pad() {
    let inputs = [
        ("input".to_string(), t(&[2, 3, 4, 3], DType::F32)),
        ("target".to_string(), t(&[2, 1, 4, 3], DType::I16)),
        ("other".to_string(), t(&[2, 1, 5, 3], DType::F32)),
    ];
    let p = plan(&inputs, [5, 3, 1]).unwrap();
    assert_eq!(
        p.tables,
        tables([&[0, 1, 2, 3, -1], &[0, 1, 2], &[0]], 2, 2)
    );
    assert_eq!(p.params, [5.0, 3.0, 1.0, 0.0]);
    assert_eq!(p.reads, ["input", "target"]);
    assert_eq!(p.outputs[0].shape, [2, 3, 5, 3]);
    assert_eq!(p.outputs[1].dtype, DType::I16);
    let e = plan(&inputs, [4, 3, 3]).unwrap_err();
    assert!(e.to_string().contains("not a 2-D batch"), "{e}");
}

#[test]
fn the_acquired_extent_adds_the_leading_pads_only_when_one_is_nonzero() {
    let mut inputs = vec![
        ("input".to_string(), t(&[2, 1, 4, 3, 2], DType::F32)),
        ("acquired_extent".to_string(), t(&[2, 3], DType::I64)),
    ];
    let p = plan(&inputs, [7, 1, 4]).unwrap();
    assert_eq!(p.params, [7.0, 3.0, 4.0, 0.0, 1.0, 0.0, 1.0]);
    assert_eq!(p.reads, ["input", "acquired_extent"]);
    assert_eq!(p.outputs[1].shape, [2, 3]);
    assert_eq!(p.outputs[1].dtype, DType::I64);
    assert_eq!(
        p.tables,
        tables(
            [&[-1, 0, 1, 2, 3, -1, -1], &[0, 1, 2], &[-1, 0, 1, -1]],
            2,
            1
        )
    );
    let p = plan(&inputs, [4, 3, 2]).unwrap();
    assert_eq!((p.params.len(), p.reads.len()), (4, 1));
    inputs[1].1.dtype = DType::I32;
    let e = plan(&inputs, [7, 1, 4]).unwrap_err();
    assert!(e.to_string().contains("must be int64"), "{e}");
}

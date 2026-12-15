//! The plan `_EnsureMinimumSpatialSize` describes: per-axis constant-pad maps repeated per item,
//! `[o0, o1, o2, 0]` params, and the acquired-extent shift appended as params 4..7.

use super::super::super::core::dtype::DType;
use super::super::super::core::meta::Meta;
use super::*;

const N: &str = "_EnsureMinimumSpatialSize";

fn t(shape: &[usize], dtype: DType) -> TensorDesc {
    TensorDesc {
        shape: shape.to_vec(),
        dtype,
    }
}

fn plan(inputs: &[(String, TensorDesc)], min: [i64; 3]) -> Result<Plan> {
    let b = inputs[0].1.shape[0];
    let o = vec![(
        "min_size".to_string(),
        Meta::Tuple(min.iter().map(|&v| Meta::Int(v)).collect()),
    )];
    let items = vec![o; b];
    let call = Call {
        name: N,
        inputs,
        items: &items,
        meta: &[],
        seeds: None,
        image: "input",
        res: &[],
    };
    Ok(describe(&call)?.unwrap())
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
fn an_odd_diff_leads_with_the_smaller_half() {
    let p = plan(&img(&[1, 1, 4, 3, 2]), [7, 1, 2]).unwrap();
    let m0 = [-1, 0, 1, 2, 3, -1, -1];
    assert_eq!(p.tables, tables([&m0, &[0, 1, 2], &[0, 1]], 1, 1));
    assert_eq!(p.params, [7.0, 3.0, 2.0, 0.0]);
    assert_eq!(p.reads, ["input"]);
    assert_eq!(p.outputs[0].shape, [1, 1, 7, 3, 2]);
}

#[test]
fn an_even_diff_splits_in_half_and_z_pads_too() {
    let p = plan(&img(&[1, 1, 4, 3, 2]), [8, 3, 4]).unwrap();
    let m0 = [-1, -1, 0, 1, 2, 3, -1, -1];
    assert_eq!(p.tables, tables([&m0, &[0, 1, 2], &[-1, 0, 1, -1]], 1, 1));
    assert_eq!(p.params, [8.0, 3.0, 4.0, 0.0]);
}

#[test]
fn a_minimum_of_at_most_one_or_not_above_the_extent_is_the_identity() {
    let p = plan(&img(&[1, 1, 4, 3, 2]), [0, 1, 2]).unwrap();
    assert_eq!(p.tables, tables([&[0, 1, 2, 3], &[0, 1, 2], &[0, 1]], 1, 1));
    assert_eq!(p.params, [4.0, 3.0, 2.0, 0.0]);
}

#[test]
fn a_singleton_z_pads_in_five_d() {
    let p = plan(&img(&[1, 1, 2, 2, 1]), [2, 2, 3]).unwrap();
    assert_eq!(p.tables, tables([&[0, 1], &[0, 1], &[-1, 0, -1]], 1, 1));
    assert_eq!(p.params, [2.0, 2.0, 3.0, 0.0]);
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

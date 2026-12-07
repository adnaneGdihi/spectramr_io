//! `graph_encoding.rs`: the scalar reference, the subsample, refusals, the options, thread bytes.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::Error;
use super::super::super::masks::traj::linspace_f32;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::sample::{Domain as ImageDomain, Image, Kind};
use super::super::stage::{DrawKey, Missing, Stage, StageCtx};
use super::graph_encoding::GraphEncoding;
use num_complex::Complex;

const EYE: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn stage(max_nodes: i64, normalize_coords: bool) -> GraphEncoding {
    GraphEncoding {
        k_neighbors: 8,
        max_nodes,
        normalize_coords,
        run_seed: Some(3),
    }
}

/// `(C, H, W, D)` values, element `q` at `q` in C order, so each sample is distinct.
fn values(shape: [usize; 4]) -> Vec<f32> {
    let n: usize = shape.iter().product();
    (0..n).map(|q| (q % 97) as f32 * 0.25 - 3.0).collect()
}

fn subject_f32(shape: [usize; 4], file_id: bool) -> Subject<'static> {
    let data = Array::owned(&shape, values(shape)).unwrap();
    let img = Image::held(data, EYE, Kind::Scalar, ImageDomain::Image).unwrap();
    let mut s = Subject::new(vec![("kspace".into(), Entry::Image(img))]).unwrap();
    if file_id {
        s.insert("file_id".into(), Entry::Meta(Meta::Str("scan".into())));
    }
    s
}

fn ctx(scope: bool, threads: usize) -> StageCtx {
    let key = DrawKey {
        root: "7".into(),
        pass: 0,
        sample: "s".into(),
    };
    StageCtx::new(
        if scope { Ok(key) } else { Err(Missing::Scope) },
        0,
        threads,
    )
}

fn nodes_f32(s: &Subject<'_>) -> (Vec<usize>, Vec<f32>) {
    let (a, _) = s.array("graph_nodes").expect("graph_nodes");
    (a.shape().to_vec(), a.view::<f32>().unwrap().to_vec())
}

/// Scalar reference of the owner's `_encode_slice` without subsampling: direct index math.
fn reference(shape: [usize; 4], normalize: bool, c_in: &[f32]) -> Vec<f32> {
    let [c, h, w, d] = shape;
    let kx: Vec<f32> = if normalize {
        linspace_f32(-1.0, 1.0, w)
    } else {
        (0..w).map(|i| i as f32).collect()
    };
    let ky: Vec<f32> = if normalize {
        linspace_f32(-1.0, 1.0, h)
    } else {
        (0..h).map(|i| i as f32).collect()
    };
    let mut out = Vec::new();
    for dd in 0..d {
        for hi in 0..h {
            for wi in 0..w {
                let at = |ch: usize| c_in[((ch * h + hi) * w + wi) * d + dd];
                let re = at(0);
                let im = if c >= 2 { at(1) } else { 0.0 };
                out.extend([re, im, kx[wi], ky[hi], 1.0]);
            }
        }
    }
    out
}

#[test]
fn full_grid_matches_the_scalar_reference_bitwise() {
    for shape in [[1, 4, 5, 2], [2, 3, 4, 3], [3, 2, 2, 1]] {
        for normalize in [true, false] {
            let mut s = subject_f32(shape, false);
            stage(1 << 20, normalize)
                .apply(&mut s, &mut ctx(false, 1))
                .unwrap();
            let (dims, got) = nodes_f32(&s);
            let [_, h, w, d] = shape;
            assert_eq!(dims, vec![d, h * w, 5]);
            assert_eq!(got, reference(shape, normalize, &values(shape)));
        }
    }
}

#[test]
fn single_column_pads_a_zero_imaginary_channel_and_wide_keeps_two() {
    let mut s = subject_f32([1, 2, 2, 1], false);
    stage(4096, true).apply(&mut s, &mut ctx(false, 1)).unwrap();
    let (_, got) = nodes_f32(&s);
    assert_eq!(got[1], 0.0);
    let mut s3 = subject_f32([3, 2, 2, 1], false);
    stage(4096, true)
        .apply(&mut s3, &mut ctx(false, 1))
        .unwrap();
    let (_, got3) = nodes_f32(&s3);
    assert_eq!(
        got3[..5],
        [
            values([3, 2, 2, 1])[0],
            values([3, 2, 2, 1])[4],
            -1.0,
            -1.0,
            1.0
        ]
    );
}

#[test]
fn float64_input_stays_float64_with_exact_coordinates() {
    let shape = [2, 2, 3, 1];
    let vals: Vec<f64> = values(shape).iter().map(|&v| f64::from(v) * 0.1).collect();
    let data = Array::owned(&shape, vals.clone()).unwrap();
    let img = Image::held(data, EYE, Kind::Scalar, ImageDomain::Image).unwrap();
    let mut s = Subject::new(vec![("kspace".into(), Entry::Image(img))]).unwrap();
    stage(4096, true).apply(&mut s, &mut ctx(false, 1)).unwrap();
    let (a, _) = s.array("graph_nodes").unwrap();
    let got = a.view::<f64>().unwrap();
    assert_eq!(a.shape(), &[1, 6, 5]);
    assert_eq!(got[2], f64::from(-1.0f32));
    assert_eq!(got[3], f64::from(-1.0f32));
    assert_eq!(got[4], 1.0);
    assert_eq!(got[0], vals[0]);
}

#[test]
fn subsample_keeps_distinct_grid_nodes_and_writes_the_metadata() {
    let shape = [1, 8, 8, 3];
    let mut s = subject_f32(shape, true);
    stage(10, true).apply(&mut s, &mut ctx(true, 1)).unwrap();
    let (dims, got) = nodes_f32(&s);
    assert_eq!(dims, vec![3, 10, 5]);
    let full = reference(shape, true, &values(shape));
    let grid = |row: &[f32]| (row[2].to_bits(), row[3].to_bits());
    for dd in 0..3 {
        let mut seen = Vec::new();
        for k in 0..10 {
            let row = &got[(dd * 10 + k) * 5..(dd * 10 + k + 1) * 5];
            // Each kept row is an untouched grid node of the same slice.
            let hit = (0..64).find(|&q| {
                let f = &full[(dd * 64 + q) * 5..(dd * 64 + q + 1) * 5];
                f[..2] == row[..2] && grid(f) == grid(row)
            });
            let q = hit.expect("kept row is a grid node");
            assert!(!seen.contains(&q), "node kept twice in one slice");
            seen.push(q);
        }
    }
    let int = |k: &str| match s.get(k) {
        Some(Entry::Meta(Meta::Int(v))) => *v,
        other => panic!("{k}: {}", other.is_some()),
    };
    assert_eq!(
        (int("graph_k_neighbors"), int("graph_h"), int("graph_w")),
        (8, 8, 8)
    );
}

#[test]
fn subsample_is_a_function_of_the_sample_keys() {
    let run = |fid: &str| {
        let mut s = subject_f32([1, 8, 8, 2], false);
        s.insert("file_id".into(), Entry::Meta(Meta::Str(fid.into())));
        stage(16, true).apply(&mut s, &mut ctx(true, 1)).unwrap();
        nodes_f32(&s).1
    };
    assert_eq!(run("a"), run("a"));
    assert_ne!(run("a"), run("b"));
}

#[test]
fn one_and_four_threads_give_the_same_bytes() {
    let shape = [2, 64, 64, 8];
    for max in [4096, 1000] {
        let bytes = |threads: usize| {
            let mut s = subject_f32(shape, true);
            stage(max, true)
                .apply(&mut s, &mut ctx(true, threads))
                .unwrap();
            nodes_f32(&s)
                .1
                .iter()
                .map(|x| x.to_bits())
                .collect::<Vec<u32>>()
        };
        assert_eq!(bytes(1), bytes(4), "max_nodes {max}");
    }
}

#[test]
fn subsample_outside_a_draw_scope_raises() {
    let mut s = subject_f32([1, 8, 8, 1], true);
    let err = stage(16, true)
        .apply(&mut s, &mut ctx(false, 1))
        .unwrap_err();
    assert!(matches!(err, Error::Runtime(_)), "{err:?}");
    assert!(err.to_string().contains("draw_scope"), "{err}");
    assert!(s.get("graph_nodes").is_none());
}

#[test]
fn full_grid_draws_nothing_so_it_needs_no_scope() {
    let mut s = subject_f32([1, 8, 8, 1], false);
    stage(64, true).apply(&mut s, &mut ctx(false, 1)).unwrap();
    assert!(s.get("graph_nodes").is_some());
}

#[test]
fn subsample_without_file_id_raises() {
    let mut s = subject_f32([1, 8, 8, 1], false);
    let err = stage(16, true)
        .apply(&mut s, &mut ctx(true, 1))
        .unwrap_err();
    assert!(err.to_string().contains("file_id"), "{err}");
}

#[test]
fn bad_options_raise_by_name() {
    let mut s = subject_f32([1, 4, 4, 1], true);
    let e = stage(0, true).apply(&mut s, &mut ctx(true, 1)).unwrap_err();
    assert!(e.to_string().contains("max_nodes"), "{e}");
    let mut k0 = stage(64, true);
    k0.k_neighbors = 0;
    let e = k0.apply(&mut s, &mut ctx(true, 1)).unwrap_err();
    assert!(e.to_string().contains("k_neighbors"), "{e}");
}

#[test]
fn integer_kspace_becomes_float32_and_complex_stays_complex() {
    let data = Array::owned(&[2, 2, 2, 1], (0..8i32).collect()).unwrap();
    let img = Image::held(data, EYE, Kind::Scalar, ImageDomain::Image).unwrap();
    let mut s = Subject::new(vec![("kspace".into(), Entry::Image(img))]).unwrap();
    stage(4096, true).apply(&mut s, &mut ctx(false, 1)).unwrap();
    let (a, _) = s.array("graph_nodes").unwrap();
    assert_eq!(a.dtype(), DType::F32);
    // Node 0: channel 0 at index 0, channel 1 at index 4.
    assert_eq!(a.view::<f32>().unwrap()[..5], [0.0, 4.0, -1.0, -1.0, 1.0]);

    let z: Vec<Complex<f32>> = (0..8)
        .map(|q| Complex::new(q as f32, 0.5 * q as f32))
        .collect();
    let data = Array::owned(&[2, 2, 2, 1], z.clone()).unwrap();
    let img = Image::held(data, EYE, Kind::Scalar, ImageDomain::Image).unwrap();
    let mut c = Subject::new(vec![("kspace".into(), Entry::Image(img))]).unwrap();
    stage(4096, true).apply(&mut c, &mut ctx(false, 1)).unwrap();
    let (b, _) = c.array("graph_nodes").unwrap();
    assert_eq!(b.dtype(), DType::C64);
    let got = b.view::<Complex<f32>>().unwrap();
    assert_eq!(got[0], z[0]);
    assert_eq!(got[1], z[4]);
    assert_eq!(got[2], Complex::new(-1.0, 0.0));
    assert_eq!(got[4], Complex::new(1.0, 0.0));
}

#[test]
fn missing_kspace_passes_through() {
    let mut empty = Subject::fields(vec![]);
    stage(4096, true)
        .apply(&mut empty, &mut ctx(false, 1))
        .unwrap();
    assert!(empty.get("graph_nodes").is_none());
}

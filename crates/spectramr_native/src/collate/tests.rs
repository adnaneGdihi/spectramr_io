use super::super::core::dtype::DType;
use super::super::core::reader::as_bytes;
use super::super::sample::array::Array;
use super::super::sample::image::{Domain, Image, Kind};
use super::super::sample::precision::{Mode, PrecisionPlan};
use super::super::sample::subject::{Entry, Meta, Subject};
use super::column::{Column, prefix_mask, write};
use super::finite::{Bad, count};
use super::image::{ImageOptions, KeyPlan, check_finite, plan_key};
use super::{Strategy, graph, guard, physics, sequence, slab};

fn ramp(n: usize, seed: f32) -> Vec<f32> {
    (0..n).map(|i| seed + i as f32 * 0.25).collect()
}

fn run(col: &Column, items: &[Vec<f32>], shapes: &[Vec<usize>], fill: f32, t: usize) -> Vec<f32> {
    let n: usize = col.out_shape().iter().product();
    let mut out = vec![0f32; n];
    let b: Vec<&[u8]> = items.iter().map(|v| as_bytes(v)).collect();
    let s: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
    let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
    write(col, &b, &s, 4, as_bytes(&[fill]), dst, t).unwrap();
    out
}

fn image_case() -> (Vec<Vec<usize>>, Vec<Vec<f32>>) {
    let shapes = vec![vec![4, 250, 300], vec![4, 256, 290], vec![4, 256, 300]];
    let items = shapes
        .iter()
        .enumerate()
        .map(|(k, s)| ramp(s.iter().product(), k as f32))
        .collect();
    (shapes, items)
}

/// The owner's centre pad, element by element.
fn centre_pad_reference(shapes: &[Vec<usize>], items: &[Vec<f32>], fill: f32) -> Vec<f32> {
    let max: Vec<usize> = (0..3)
        .map(|a| shapes.iter().map(|s| s[a]).max().unwrap())
        .collect();
    let mut out = Vec::new();
    for (s, v) in shapes.iter().zip(items) {
        let off: Vec<isize> = (0..3).map(|a| ((max[a] - s[a]) / 2) as isize).collect();
        for c in 0..max[0] {
            for y in 0..max[1] {
                for x in 0..max[2] {
                    let (sc, sy, sx) = (
                        c as isize - off[0],
                        y as isize - off[1],
                        x as isize - off[2],
                    );
                    let inside = sc >= 0
                        && sy >= 0
                        && sx >= 0
                        && (sc as usize) < s[0]
                        && (sy as usize) < s[1]
                        && (sx as usize) < s[2];
                    out.push(if inside {
                        v[(sc as usize * s[1] + sy as usize) * s[2] + sx as usize]
                    } else {
                        fill
                    });
                }
            }
        }
    }
    out
}

#[test]
fn image_pad_matches_the_reference_at_every_thread_count() {
    let (shapes, items) = image_case();
    let s: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
    let o = ImageOptions::new("zeros", 1.5, "pad").unwrap();
    let KeyPlan::Tensor { col, record, .. } = plan_key("x", &s, &o).unwrap() else {
        panic!()
    };
    assert_eq!(record.unwrap()[0], Some(vec![(0, 0), (3, 3), (0, 0)]));
    let want = centre_pad_reference(&shapes, &items, 1.5);
    for t in [1, 3, 4, 7] {
        assert_eq!(run(&col, &items, &shapes, 1.5, t), want, "threads {t}");
    }
}

#[test]
fn equal_items_stack_and_unknown_options_raise() {
    let shapes = vec![vec![2, 3], vec![2, 3]];
    let s: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
    let o = ImageOptions::new("zeros", 0.0, "raise").unwrap();
    let KeyPlan::Tensor { col, record, .. } = plan_key("x", &s, &o).unwrap() else {
        panic!()
    };
    assert!(record.is_none());
    let items = [ramp(6, 0.0), ramp(6, 9.0)];
    assert_eq!(
        run(&col, &items, &shapes, 0.0, 2),
        [items[0].clone(), items[1].clone()].concat()
    );
    assert!(ImageOptions::new("mirror", 0.0, "pad").is_err());
    assert!(ImageOptions::new("zeros", 0.0, "drop").is_err());
    assert!(Strategy::parse("universal").is_err());
    assert!(slab::Target::parse("middl").is_err());
    assert!(sequence::SequenceOptions::new("wrap", None, 0).is_err());
}

#[test]
fn non_finite_counts_never_panic() {
    let v = [
        f32::NAN,
        f32::INFINITY,
        -f32::INFINITY,
        1.0,
        f32::MIN_POSITIVE / 2.0,
    ];
    assert_eq!(
        count(DType::F32, as_bytes(&v), 4),
        Some(Bad {
            nonfinite: 3,
            nan: 1
        })
    );
    let c = [f32::NAN, 1.0, 2.0, f32::INFINITY, 0.0, 0.0];
    assert_eq!(
        count(DType::C64, as_bytes(&c), 1),
        Some(Bad {
            nonfinite: 2,
            nan: 1
        })
    );
    let h: [u16; 4] = [0x7C00, 0x7E00, 0xFC00, 0x3C00];
    assert_eq!(
        count(DType::F16, as_bytes(&h), 1),
        Some(Bad {
            nonfinite: 3,
            nan: 1
        })
    );
    assert_eq!(count(DType::I64, &[0u8; 8], 1), None);
    let shapes = [vec![1, 2], vec![1, 3]];
    let s: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
    let o = ImageOptions::new("zeros", f64::NAN, "pad").unwrap();
    let plan = plan_key("x", &s, &o).unwrap();
    let items = [ramp(2, 0.0), ramp(3, 0.0)];
    let b: Vec<&[u8]> = items.iter().map(|v| as_bytes(v)).collect();
    let e = check_finite("x", &plan, &b, DType::F32, f64::NAN, 1).unwrap_err();
    assert!(
        e.to_string()
            .contains("carries 1/6 non-finite values (1 NaN, 0 +/-inf)"),
        "{e}"
    );
}

#[test]
fn sequences_pad_truncate_and_mask() {
    let shapes = vec![vec![2, 2], vec![5, 2]];
    let s: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
    let items = [ramp(4, 0.0), ramp(10, 10.0)];
    let o = sequence::SequenceOptions::new("repeat", Some(3), 7).unwrap();
    let p = sequence::plan(&s, &o).unwrap();
    assert_eq!(
        (p.max_len, p.kept.clone(), p.lengths.clone()),
        (3, vec![2, 3], vec![2, 5])
    );
    let got = run(&p.col, &items, &shapes, 7.0, 1);
    let mut want = items[0].clone();
    want.extend_from_slice(&items[0][2..4]);
    want.extend_from_slice(&items[1][..6]);
    assert_eq!(got, want);
    let mut m = vec![9u8; 6];
    prefix_mask(&p.kept, 3, &mut m).unwrap();
    assert_eq!(m, [1, 1, 0, 1, 1, 1]);
}

#[test]
fn physics_pads_the_varying_axis_and_refuses_the_rest() {
    let shapes = vec![vec![2, 3], vec![4, 3]];
    let s: Vec<&[usize]> = shapes.iter().map(Vec::as_slice).collect();
    let p = physics::plan(&s).unwrap();
    assert_eq!(p.mask, Some((vec![2, 4], 4)));
    let got = run(&p.col, &[ramp(6, 0.0), ramp(12, 1.0)], &shapes, 0.0, 3);
    assert_eq!(&got[6..12], &[0.0; 6]);
    let bad = [vec![2, 3, 4], vec![2, 4, 5]];
    let s: Vec<&[usize]> = bad.iter().map(Vec::as_slice).collect();
    let e = physics::plan(&s).unwrap_err().to_string();
    assert!(
        e.contains("[2, 3, 5] at entry 0 and [2, 4, 5] at entry 1"),
        "{e}"
    );
}

#[test]
fn graph_cat_offsets_edges_and_writes_the_batch_vector() {
    let e0: Vec<i64> = vec![0, 1, 1, 0];
    let e1: Vec<i64> = vec![0, 2, 1, 1, 2, 0];
    let shapes: [&[usize]; 2] = [&[2, 2], &[2, 3]];
    assert_eq!(graph::cat_shape(&shapes, 1).unwrap(), vec![2, 5]);
    let mut out = vec![0i64; 10];
    graph::cat_into(&[&e0, &e1], &shapes, 1, &mut out).unwrap();
    graph::offset(&mut out, &shapes, 1, &[0, 2]).unwrap();
    assert_eq!(out, [0, 1, 2, 4, 3, 1, 0, 3, 4, 2]);
    let mut b = vec![0i64; 5];
    graph::batch_vector(&[2, 3], &mut b).unwrap();
    assert_eq!(b, [0, 0, 1, 1, 1]);
    assert!(graph::cat_shape(&[&[2, 2], &[3, 2]], 1).is_err());
}

#[test]
fn guard_checks_payloads_against_the_plan() {
    let single = PrecisionPlan::new(Mode::Single, None).unwrap();
    assert!(guard::check_batch(&single, &[("input", DType::F32), ("mask", DType::F64)]).is_ok());
    let e = guard::check_batch(&single, &[("target", DType::F64)]).unwrap_err();
    assert!(
        e.to_string()
            .starts_with("batch['target']: data.precision.mode='single'"),
        "{e}"
    );
    let half = PrecisionPlan::new(Mode::Half, None).unwrap();
    assert!(guard::check_batch(&half, &[("input", DType::F16), ("kspace", DType::C64)]).is_ok());
    let header = PrecisionPlan::new(Mode::Header, None).unwrap();
    assert!(guard::check_batch(&header, &[("input", DType::F64)]).is_ok());
}

#[test]
fn subjects_take_the_same_plan_and_writer() {
    let mk = |shape: [usize; 4], seed: f32| {
        let n = shape.iter().product();
        let a = Array::owned(&shape, ramp(n, seed)).unwrap();
        let im = Image::new(a, None, Kind::Scalar, Domain::Image).unwrap();
        let id = Entry::Meta(Meta::Str(format!("{seed}")));
        Subject::new(vec![("x".into(), Entry::Image(im)), ("id".into(), id)]).unwrap()
    };
    let (a, b) = (mk([1, 4, 4, 1], 0.0), mk([1, 6, 4, 1], 1.0));
    let o = ImageOptions::new("zeros", 0.0, "pad").unwrap();
    let batch = super::subjects::collate_image(&[&a, &b], &["x"], &o, 2).unwrap();
    let x = batch.get("x").unwrap();
    assert_eq!(x.shape(), &[2, 1, 6, 4, 1]);
    let first = x.view::<f32>().unwrap();
    assert_eq!((&first[..4], first[4]), (&[0.0; 4][..], 0.0));
    assert_eq!(
        batch.padding[0].1,
        vec![Some(vec![(0, 0), (1, 1), (0, 0), (0, 0)]), None]
    );
    assert_eq!(batch.samples.len(), 2);
}

use super::extract::extract_bytes;
use super::{Blend, Edge, Plan};

/// The owner's placement written out as it reads (`sliding_window.py`), for one axis.
fn owner_axis(n: usize, p: usize, overlap: f64) -> (usize, usize, Vec<usize>) {
    let s = ((p as f64 * (1.0 - overlap)) as usize).max(1);
    let pad = if n > p { (s - (n - p) % s) % s } else { p - n };
    let starts = (0..)
        .map(|k| k * s)
        .take_while(|&o| o + p <= n + pad)
        .collect();
    (s, pad, starts)
}

#[test]
fn placement_is_the_owners_on_divisible_and_ragged_axes() {
    for n in 1..40 {
        for p in 1..12 {
            for ov in [0.0, 0.25, 0.5, 0.6, 0.75, 0.9] {
                let plan = Plan::new(&[n, 7], &[p, 3], ov).unwrap();
                let (s, pad, starts) = owner_axis(n, p, ov);
                assert_eq!(plan.stride[1], s, "n {n} p {p} ov {ov}");
                assert_eq!(plan.padded[1], n + pad);
                assert_eq!(plan.counts[1], starts.len());
                let last = *starts.last().unwrap();
                assert_eq!(last + p, n + pad, "the last window ends on the padded edge");
            }
        }
    }
}

#[test]
fn pinned_cases_and_the_edge_rule() {
    let p = Plan::new(&[10, 11, 3], &[4, 4, 4], 0.25).unwrap();
    assert_eq!(p.stride, [3, 3, 3]);
    assert_eq!(p.padded, [10, 13, 4]);
    assert_eq!(p.counts, [3, 4, 1]);
    assert_eq!(p.edge, Edge::Reflect);
    let p = Plan::new(&[2, 9], &[5, 4], 0.5).unwrap();
    assert_eq!(
        p.edge,
        Edge::Replicate,
        "a pad of 3 on an axis of 2 cannot mirror"
    );
    let p = Plan::new(&[8, 8], &[4, 4], 0.5).unwrap();
    assert_eq!(
        (p.edge, p.counts, p.size),
        (Edge::None, [1, 3, 3], [1, 8, 8])
    );
}

#[test]
fn bad_calls_raise() {
    assert!(Plan::new(&[8, 8], &[4, 4], 1.0).is_err());
    assert!(Plan::new(&[8, 8], &[4, 4], -0.1).is_err());
    assert!(Plan::new(&[8, 8], &[4, 4], f64::NAN).is_err());
    assert!(Plan::new(&[8, 8], &[4, 4, 4], 0.5).is_err());
    assert!(Plan::new(&[8], &[4], 0.5).is_err());
    assert!(Plan::new(&[0, 8], &[4, 4], 0.5).is_err());
    assert!(Blend::parse("average").is_err());
    assert!(
        Plan::new(&[8, 8], &[4, 4], 0.5)
            .unwrap()
            .check_range(8, 2)
            .is_err()
    );
}

#[test]
fn cover_lists_exactly_the_windows_over_each_position() {
    for (n, p, ov) in [(13, 4, 0.25), (9, 5, 0.5), (3, 4, 0.0), (17, 6, 0.9)] {
        let plan = Plan::new(&[n, 1], &[p, 1], ov).unwrap();
        for z in 0..plan.padded[1] {
            let brute: Vec<usize> = (0..plan.counts[1])
                .filter(|k| k * plan.stride[1] <= z && z < k * plan.stride[1] + p)
                .collect();
            let got: Vec<usize> = plan.cover(1, z).collect();
            assert_eq!(got, brute, "n {n} p {p} ov {ov} z {z}");
            assert!(!got.is_empty(), "every padded position is covered");
        }
    }
}

/// The owner's `F.pad` (end pads only) then slice, element by element.
fn naive_window(x: &[f32], plan: &Plan, bc: [usize; 2], l: usize) -> Vec<f32> {
    let src = |j: usize, a: usize| -> usize {
        let n = plan.size[a];
        match plan.edge {
            _ if j < n => j,
            Edge::Reflect => 2 * (n - 1) - j,
            _ => n - 1,
        }
    };
    let o = plan.origin(l);
    let [d, h, w] = plan.size;
    let mut out = Vec::new();
    for b in 0..bc[0] {
        for c in 0..bc[1] {
            for z in 0..plan.roi[0] {
                for y in 0..plan.roi[1] {
                    for xx in 0..plan.roi[2] {
                        let (sz, sy, sx) = (src(o[0] + z, 0), src(o[1] + y, 1), src(o[2] + xx, 2));
                        out.push(x[(((b * bc[1] + c) * d + sz) * h + sy) * w + sx]);
                    }
                }
            }
        }
    }
    out
}

fn ramp(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (i as f32 * 0.37).sin() + i as f32 * 1e-3)
        .collect()
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|f| f.to_ne_bytes()).collect()
}

#[test]
fn the_gather_is_the_padded_slice_on_every_edge_and_thread_count() {
    let cases: [(&[usize], &[usize], f64); 5] = [
        (&[7, 10, 9], &[4, 4, 4], 0.25),
        (&[3, 5, 6], &[4, 4, 4], 0.5),
        (&[2, 9, 9], &[5, 4, 3], 0.5),
        (&[11, 13], &[4, 6], 0.25),
        (&[8, 8], &[4, 4], 0.5),
    ];
    for (size, roi, ov) in cases {
        let plan = Plan::new(size, roi, ov).unwrap();
        let bc = [2, 3];
        let x = ramp(bc[0] * bc[1] * plan.voxels());
        let n = plan.windows();
        let mut want = Vec::new();
        for l in 0..n {
            want.extend(naive_window(&x, &plan, bc, l));
        }
        for threads in [1, 3, 8] {
            for (first, count) in [(0, n), (n / 2, n - n / 2), (n - 1, 1)] {
                let mut out = vec![0u8; count * want.len() / n * 4];
                extract_bytes(&plan, &bytes(&x), 4, bc, (first, count), &mut out, threads).unwrap();
                let lo = first * want.len() / n;
                assert_eq!(
                    out,
                    bytes(&want[lo..lo + count * want.len() / n]),
                    "{size:?} t{threads}"
                );
            }
        }
    }
}

#[test]
fn the_gather_refuses_wrong_buffers() {
    let plan = Plan::new(&[8, 8], &[4, 4], 0.5).unwrap();
    let x = vec![0u8; 64 * 4];
    let mut out = vec![0u8; 16 * 4];
    assert!(extract_bytes(&plan, &x, 4, [1, 1], (0, 2), &mut out, 1).is_err());
    assert!(extract_bytes(&plan, &x, 4, [1, 1], (9, 1), &mut out, 1).is_err());
    assert!(extract_bytes(&plan, &x, 4, [1, 1], (8, 1), &mut out, 1).is_ok());
}

#[test]
fn the_gaussian_is_the_owners_formula() {
    let g = Plan::gaussian_axis(5);
    let sigma = 5.0 * 0.125f64;
    for (i, &v) in g.iter().enumerate() {
        let c = i as f64 - 2.0;
        let want = (-(c * c) / (2.0 * sigma * sigma)).exp();
        assert!((f64::from(v) - want).abs() <= 2.0 * f64::from(f32::EPSILON) * want);
    }
    assert_eq!(Plan::gaussian_axis(1), vec![1.0]);
    let plan = Plan::new(&[9, 9], &[4, 6], 0.5).unwrap();
    let w = plan.weight(Blend::Gaussian);
    let (gh, gw) = (Plan::gaussian_axis(4), Plan::gaussian_axis(6));
    assert_eq!(w[6 + 2], gh[1] * gw[2], "a 2-D map is the depth-1 3-D map");
    assert!(plan.weight(Blend::Constant).iter().all(|&v| v == 1.0));
}

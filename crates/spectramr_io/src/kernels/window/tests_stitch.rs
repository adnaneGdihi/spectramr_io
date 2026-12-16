use super::stitch::{Accum, Norm, accumulate, finish};
use super::{Blend, COUNT_FLOOR, Plan};
use num_complex::Complex;

/// The owner's loop as it reads: padded buffers, every window `+=` in visiting order, divide,
/// crop. `pred(l)` is window `l`'s `(B, C, *roi)` prediction.
fn owner<A: Accum<P> + Norm + Default, P: Copy>(
    plan: &Plan,
    bc: [usize; 2],
    weight: &[f32],
    pred: impl Fn(usize) -> Vec<P>,
) -> Vec<A> {
    let [pd, ph, pw] = plan.padded;
    let [rd, rh, rw] = plan.roi;
    let mut acc = vec![A::default(); bc[0] * bc[1] * pd * ph * pw];
    let mut cnt = vec![0f32; pd * ph * pw];
    for l in 0..plan.windows() {
        let o = plan.origin(l);
        let p = pred(l);
        for bcix in 0..bc[0] * bc[1] {
            for z in 0..rd {
                for y in 0..rh {
                    for x in 0..rw {
                        let wi = (z * rh + y) * rw + x;
                        let vi = ((o[0] + z) * ph + o[1] + y) * pw + o[2] + x;
                        let a = &mut acc[bcix * pd * ph * pw + vi];
                        *a = a.accum(p[bcix * rd * rh * rw + wi], weight[wi]);
                        if bcix == 0 {
                            cnt[vi] += weight[wi];
                        }
                    }
                }
            }
        }
    }
    let [d, h, w] = plan.size;
    let mut out = Vec::new();
    for bcix in 0..bc[0] * bc[1] {
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let vi = (z * ph + y) * pw + x;
                    let c = cnt[vi].max(COUNT_FLOOR);
                    out.push(acc[bcix * pd * ph * pw + vi].over(c));
                }
            }
        }
    }
    out
}

/// A deterministic per-window prediction that depends on the window (so order matters).
pub(super) fn preds(plan: &Plan, bc: [usize; 2]) -> Vec<f32> {
    let n = bc[0] * bc[1] * plan.window_voxels();
    (0..plan.windows() * n)
        .map(|i| ((i as f32) * 0.731).sin() * 3.0 + (i % 7) as f32)
        .collect()
}

fn run<A: Accum<P> + Norm + Default, P: Copy + Send + Sync>(
    plan: &Plan,
    bc: [usize; 2],
    weight: &[f32],
    pred: &[P],
    chunk: usize,
    threads: usize,
) -> Vec<A> {
    let per = bc[0] * bc[1] * plan.window_voxels();
    let mut acc = vec![A::default(); bc[0] * bc[1] * plan.voxels()];
    let mut first = 0;
    while first < plan.windows() {
        let count = chunk.min(plan.windows() - first);
        let p = &pred[first * per..(first + count) * per];
        accumulate(plan, &mut acc, p, weight, bc, (first, count), threads).unwrap();
        first += count;
    }
    finish(plan, &mut acc, weight, threads).unwrap();
    acc
}

const CASES: [(&[usize], &[usize], f64); 5] = [
    (&[7, 10, 9], &[4, 4, 4], 0.25),
    (&[3, 5, 6], &[4, 4, 4], 0.5),
    (&[2, 9, 9], &[5, 4, 3], 0.5),
    (&[11, 13], &[4, 6], 0.25),
    (&[16, 16], &[8, 8], 0.5),
];

#[test]
fn chunked_threaded_overlap_add_is_the_owners_bits() {
    for (size, roi, ov) in CASES {
        let plan = Plan::new(size, roi, ov).unwrap();
        let bc = [2, 2];
        let per = bc[0] * bc[1] * plan.window_voxels();
        for blend in [Blend::Gaussian, Blend::Constant] {
            let w = plan.weight(blend);
            let p = preds(&plan, bc);
            let want: Vec<f32> = owner(&plan, bc, &w, |l| p[l * per..(l + 1) * per].to_vec());
            for (chunk, threads) in [(1, 1), (3, 4), (plan.windows(), 8), (2, 2)] {
                let got: Vec<f32> = run(&plan, bc, &w, &p, chunk, threads);
                let same = got
                    .iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(same, "{size:?} {blend:?} chunk {chunk} t{threads}");
            }
        }
    }
}

#[test]
fn every_dtype_pair_is_the_owners_bits() {
    let plan = Plan::new(&[3, 9, 7], &[2, 4, 4], 0.5).unwrap();
    let bc = [1, 2];
    let per = bc[0] * bc[1] * plan.window_voxels();
    let w = plan.weight(Blend::Gaussian);
    let p32 = preds(&plan, bc);
    let p64: Vec<f64> = p32.iter().map(|&v| f64::from(v) * 1.000_000_1).collect();
    let c32: Vec<Complex<f32>> = p32.iter().map(|&v| Complex::new(v, -0.5 * v)).collect();
    let c64: Vec<Complex<f64>> = p64.iter().map(|&v| Complex::new(v, 0.25 - v)).collect();
    let check = |got: Vec<u64>, want: Vec<u64>, what: &str| assert_eq!(got, want, "{what}");
    let o: Vec<f64> = owner(&plan, bc, &w, |l| p64[l * per..(l + 1) * per].to_vec());
    let g: Vec<f64> = run(&plan, bc, &w, &p64, 3, 4);
    check(bits(&g), bits(&o), "f64");
    let o: Vec<f32> = owner(&plan, bc, &w, |l| p64[l * per..(l + 1) * per].to_vec());
    let g: Vec<f32> = run(&plan, bc, &w, &p64, 1, 3);
    check(bits(&g), bits(&o), "f32 acc of f64 pred (the 2-D owner)");
    let o: Vec<Complex<f32>> = owner(&plan, bc, &w, |l| c32[l * per..(l + 1) * per].to_vec());
    let g: Vec<Complex<f32>> = run(&plan, bc, &w, &c32, 2, 2);
    check(cbits(&g), cbits(&o), "complex64");
    let o: Vec<Complex<f64>> = owner(&plan, bc, &w, |l| c64[l * per..(l + 1) * per].to_vec());
    let g: Vec<Complex<f64>> = run(&plan, bc, &w, &c64, 5, 8);
    check(cbits(&g), cbits(&o), "complex128");
}

pub(super) fn bits<T: Into<f64> + Copy>(v: &[T]) -> Vec<u64> {
    v.iter().map(|&x| x.into().to_bits()).collect()
}

fn cbits<T: Into<f64> + Copy>(v: &[Complex<T>]) -> Vec<u64> {
    v.iter()
        .flat_map(|c| [c.re.into().to_bits(), c.im.into().to_bits()])
        .collect()
}

#[test]
fn identity_predictions_stitch_back_to_the_input() {
    let plan = Plan::new(&[10, 13], &[4, 6], 0.25).unwrap();
    let x: Vec<f32> = (0..plan.voxels()).map(|i| i as f32 * 0.5 - 7.0).collect();
    let mut pred = Vec::new();
    for l in 0..plan.windows() {
        let o = plan.origin(l);
        for y in 0..4 {
            for xx in 0..6 {
                let (sy, sx) = ((o[1] + y).min(9), (o[2] + xx).min(12));
                // Values the crop discards; mirrored or not, they never reach the output.
                pred.push(x[sy * 13 + sx]);
            }
        }
    }
    let w = plan.weight(Blend::Gaussian);
    let out: Vec<f32> = run(&plan, [1, 1], &w, &pred, 4, 2);
    for (a, b) in out.iter().zip(&x) {
        assert!((a - b).abs() <= 1e-5 * b.abs().max(1.0), "{a} vs {b}");
    }
}

#[test]
fn non_finite_values_land_where_the_owner_puts_them() {
    let plan = Plan::new(&[9, 9], &[4, 4], 0.5).unwrap();
    let per = plan.window_voxels();
    let mut p = preds(&plan, [1, 1]);
    for (i, v) in [
        (5, f32::NAN),
        (17, f32::INFINITY),
        (40, f32::NEG_INFINITY),
        (41, f32::INFINITY),
    ] {
        p[i] = v;
    }
    let w = plan.weight(Blend::Gaussian);
    let want: Vec<f32> = owner(&plan, [1, 1], &w, |l| p[l * per..(l + 1) * per].to_vec());
    let got: Vec<f32> = run(&plan, [1, 1], &w, &p, 2, 3);
    assert!(want.iter().any(|v| v.is_nan()) && want.iter().any(|v| v.is_infinite()));
    for (a, b) in got.iter().zip(&want) {
        assert_eq!(
            (
                a.is_nan(),
                a.is_infinite(),
                a.is_sign_negative() && a.is_infinite()
            ),
            (
                b.is_nan(),
                b.is_infinite(),
                b.is_sign_negative() && b.is_infinite()
            )
        );
    }
}

/// A position-dependent predictor (a fixed per-column gain) on the owner's padded windows of `x`.
fn positional(plan: &Plan, x: &[f32]) -> Vec<f32> {
    let [_, h, w] = plan.size;
    let mut out = Vec::new();
    for l in 0..plan.windows() {
        let o = plan.origin(l);
        for y in 0..plan.roi[1] {
            for c in 0..plan.roi[2] {
                let (sy, sx) = ((o[1] + y).min(h - 1), (o[2] + c).min(w - 1));
                out.push(x[sy * w + sx] * (1.0 + 0.1 * c as f32));
            }
        }
    }
    out
}

#[test]
fn planted_violations_are_caught() {
    let plan = Plan::new(&[11, 13], &[4, 6], 0.25).unwrap();
    let x: Vec<f32> = (0..plan.voxels())
        .map(|i| (i as f32 * 0.3).cos() + 2.0)
        .collect();
    let per = plan.window_voxels();
    let w = plan.weight(Blend::Gaussian);
    let p = positional(&plan, &x);
    let want: Vec<f32> = owner(&plan, [1, 1], &w, |l| p[l * per..(l + 1) * per].to_vec());
    let close = |g: &[f32]| {
        g.iter()
            .zip(&want)
            .all(|(a, b)| (a - b).abs() <= 1e-5 * b.abs().max(1.0))
    };
    assert!(close(&run::<f32, f32>(&plan, [1, 1], &w, &p, 3, 2)));
    // No normalisation.
    let mut acc = vec![0f32; plan.voxels()];
    accumulate(&plan, &mut acc, &p, &w, [1, 1], (0, plan.windows()), 1).unwrap();
    assert!(!close(&acc), "a missing divide must be caught");
    // The last window dropped (an off-by-one edge window).
    let mut acc = vec![0f32; plan.voxels()];
    let n = plan.windows() - 1;
    accumulate(&plan, &mut acc, &p[..n * per], &w, [1, 1], (0, n), 1).unwrap();
    finish(&plan, &mut acc, &w, 1).unwrap();
    assert!(!close(&acc), "a dropped edge window must be caught");
    // A wrong overlap: the same predictor on another overlap's windows.
    let other = Plan::new(&[11, 13], &[4, 6], 0.5).unwrap();
    let wrong: Vec<f32> = run(
        &other,
        [1, 1],
        &other.weight(Blend::Gaussian),
        &positional(&other, &x),
        3,
        2,
    );
    assert!(!close(&wrong), "a wrong overlap must be caught");
}

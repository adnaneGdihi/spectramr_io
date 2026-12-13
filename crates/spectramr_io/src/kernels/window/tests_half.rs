//! The float16 pairs: the 3-D owner's float16 buffer (float32 product and add, rounded to float16)
//! and the 2-D owner's float32 buffer taking float16 predictions.

use super::super::super::core::half::F16;
use super::stitch::{Accum, accumulate};
use super::tests_stitch::{bits, preds};
use super::{Blend, Plan};

/// The owner's padded `+=` loop without the division, cropped: the accumulator it divides.
fn owner_sum<A: Accum<P> + Default, P: Copy>(plan: &Plan, bc: usize, w: &[f32], p: &[P]) -> Vec<A> {
    let [pd, ph, pw] = plan.padded;
    let [rd, rh, rw] = plan.roi;
    let (vol, per) = (pd * ph * pw, bc * plan.window_voxels());
    let mut acc = vec![A::default(); bc * vol];
    for l in 0..plan.windows() {
        let o = plan.origin(l);
        for k in 0..bc {
            for wi in 0..rd * rh * rw {
                let (z, y, x) = (wi / (rh * rw), (wi / rw) % rh, wi % rw);
                let a = &mut acc[k * vol + ((o[0] + z) * ph + o[1] + y) * pw + o[2] + x];
                *a = a.accum(p[l * per + k * rd * rh * rw + wi], w[wi]);
            }
        }
    }
    let [d, h, wd] = plan.size;
    let mut out = Vec::new();
    for k in 0..bc {
        for z in 0..d {
            for y in 0..h {
                out.extend_from_slice(&acc[k * vol + (z * ph + y) * pw..][..wd]);
            }
        }
    }
    out
}

fn sums<A: Accum<P> + Default, P: Copy + Send + Sync>(
    plan: &Plan,
    bc: [usize; 2],
    w: &[f32],
    p: &[P],
    (chunk, threads): (usize, usize),
) -> Vec<A> {
    let per = bc[0] * bc[1] * plan.window_voxels();
    let mut acc = vec![A::default(); bc[0] * bc[1] * plan.voxels()];
    let mut first = 0;
    while first < plan.windows() {
        let count = chunk.min(plan.windows() - first);
        let q = &p[first * per..(first + count) * per];
        accumulate(plan, &mut acc, q, w, bc, (first, count), threads).unwrap();
        first += count;
    }
    acc
}

/// A planted violation: the float32 product rounded to float16 before a float16-precision add.
#[derive(Clone, Copy, Default)]
struct HalfArith(F16);

impl Accum<F16> for HalfArith {
    fn accum(self, p: F16, w: f32) -> Self {
        let prod = F16::from_f32(p.to_f32() * w);
        HalfArith(F16::from_f32(self.0.to_f32() + prod.to_f32()))
    }
}

#[test]
fn float16_accumulates_through_float32_as_the_owner_does() {
    let plan = Plan::new(&[5, 11, 9], &[3, 4, 4], 0.5).unwrap();
    let bc = [2, 1];
    let w = plan.weight(Blend::Gaussian);
    let p: Vec<F16> = preds(&plan, bc).iter().map(|&v| F16::from_f32(v)).collect();
    let want: Vec<F16> = owner_sum(&plan, 2, &w, &p);
    for run in [(1, 1), (3, 4), (plan.windows(), 8), (2, 3)] {
        let got: Vec<F16> = sums(&plan, bc, &w, &p, run);
        assert!(
            got.iter().zip(&want).all(|(a, b)| a.0 == b.0),
            "f16 acc, chunk/threads {run:?}"
        );
    }
    let want: Vec<f32> = owner_sum(&plan, 2, &w, &p);
    let got: Vec<f32> = sums(&plan, bc, &w, &p, (2, 3));
    assert_eq!(
        bits(&got),
        bits(&want),
        "the 2-D owner's float32 acc of float16 predictions"
    );
    let plain: Vec<F16> = owner_sum(&plan, 2, &w, &p);
    let wrong: Vec<HalfArith> = owner_sum(&plan, 2, &w, &p);
    let moved = wrong
        .iter()
        .zip(&plain)
        .filter(|(a, b)| a.0.0 != b.0)
        .count();
    assert!(moved > 0, "rounding each product to float16 must be caught");
}

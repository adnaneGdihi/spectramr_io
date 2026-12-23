//! The segmented off-resonance operator against the exact sum.

use super::super::ops::Operator;
use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use super::super::tests::{C64, ONE, draw, inner, off, wide};
use super::sense_nufft::Off;
use super::tests::{H, W, coils, dense, points};

#[test]
fn the_segmented_off_resonance_operator_is_the_exact_sum_and_adjoint() {
    use super::sense_b0::{Field, SenseB0};
    let (c, m) = (coils(1, 2), 200);
    let s = CpuSpace::new(1, 2);
    let traj = points(21, 1, m);
    // 20 ms of readout and a field of +-150 Hz: three cycles of phase.
    let times: Vec<f32> = (0..m).map(|j| 0.02 * j as f32 / m as f32).collect();
    let map: Vec<f32> = (0..H * W)
        .map(|e| 150.0 * ((e / W) as f32 / 4.0 - 1.0 + (e % W) as f32 / 20.0).sin())
        .collect();
    let maps = draw(22, 2 * H * W);
    let off_grid = Off::<CpuSpace> {
        traj: &CpuWeights::In(&traj),
        items: 1,
        frames: 1,
        m,
    };
    let (map_w, times_w) = (CpuWeights::In(&map), CpuWeights::In(&times));
    let field = Field {
        map: &map_w,
        map_lead: ONE,
        times: &times_w,
        segments: 14,
    };
    let ones = vec![1.0f32; m];
    let root = (CpuWeights::In(&ones[..]), ONE);
    let stored = Some(CpuVector::In(&maps));
    let mut a = SenseB0::new(&s, c, stored, &off_grid, &field, root, true).unwrap();
    let (x, y) = (draw(23, H * W), draw(24, 2 * m));
    let mut ax = CpuVector::Own(vec![C32::default(); 2 * m]);
    let mut aty = CpuVector::Own(vec![C32::default(); H * W]);
    a.forward(&s, &CpuVector::In(&x), &mut ax).unwrap();
    a.adjoint(&s, &CpuVector::In(&y), &mut aty).unwrap();
    let (l, r) = (inner(ax.get(), &y), inner(&x, aty.get()));
    assert!((l - r).norm() <= 1e-5 * l.norm(), "{l} {r}");
    // The exact operator: the dense N S with exp(+i 2 pi f(r) t_j) on every entry.
    let mut exact = dense((H, W), &traj, &maps);
    for (k, row) in exact.iter_mut().enumerate() {
        let t = f64::from(times[k % m]);
        for (v, &f) in row.iter_mut().zip(&map) {
            *v *= C64::from_polar(1.0, std::f64::consts::TAU * f64::from(f) * t);
        }
    }
    let want: Vec<C32> = (exact.iter())
        .map(|row| {
            let v: C64 = row.iter().zip(&x).map(|(a, x)| a * wide(x)).sum();
            C32::new(v.re as f32, v.im as f32)
        })
        .collect();
    let err = off(ax.get(), &want);
    assert!(err < 1e-4, "{err}");
    // Conjugate phase is this adjoint: exp(-i 2 pi f t) on every term of the exact one.
    a.adjoint(&s, &CpuVector::In(&y), &mut aty).unwrap();
    let want: Vec<C32> = (0..H * W)
        .map(|e| {
            let v: C64 = (exact.iter().zip(&y))
                .map(|(r, y)| r[e].conj() * wide(y))
                .sum();
            C32::new(v.re as f32, v.im as f32)
        })
        .collect();
    let err = off(aty.get(), &want);
    assert!(err < 1e-4, "{err}");
}

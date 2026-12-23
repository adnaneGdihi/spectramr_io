//! The segmented off-resonance operator against the exact sum.

use super::super::ops::Operator;
use super::super::space::{C32, Coils, Grid, Lead, Space};
use super::super::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use super::super::tests::{C64, ONE, draw, inner, off, wide};
use super::pairs::{Keys, MOST, Segmented};
use super::sense_nufft::Off;
use super::tests::{H, W, coils, dense, points};
use super::transform::Ops;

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

/// Two frames on one trajectory whose field maps have interpolators of their own: the pair kernels
/// against the forward and then the adjoint.
#[test]
fn the_pair_kernels_take_each_field_map_s_interpolators() {
    let (m, l, hw) = (150, 3, H * W);
    let c = Coils {
        grid: Grid {
            frames: 2,
            ..coils(1, 2).grid
        },
        ..coils(1, 2)
    };
    let traj = points(31, 1, m);
    let traj_w = CpuWeights::In(&traj);
    let off_grid = Off::<CpuSpace> {
        traj: &traj_w,
        items: 1,
        frames: 1,
        m,
    };
    let root: Vec<f32> = draw(32, m).iter().map(|z| z.re.abs()).collect();
    let root_w = CpuWeights::In(&root);
    let (b, phase, x) = (draw(33, 2 * l * m), draw(34, 2 * l * hw), draw(35, 4 * hw));
    let map = Lead {
        items: 1,
        frames: 2,
    };
    let s = CpuSpace::new(1, 1);
    let spec = off_grid.spec(&c, (&root_w, ONE), false).unwrap();
    let mut t = s.transform(&spec).unwrap();
    // Planes are (frame, coil).
    let mut y = vec![C32::default(); 4 * m];
    let mut part = s.vector(4 * hw).unwrap();
    let mut samples = s.vector(4 * m).unwrap();
    for q in 0..l {
        let turned = (0..4 * hw).map(|e| x[e] * phase[(e / hw / 2 * l + q) * hw + e % hw]);
        let turned = CpuVector::Own(turned.collect());
        s.nufft(&mut t, false, &turned, &mut samples).unwrap();
        for (e, y) in y.iter_mut().enumerate() {
            *y += samples.get()[e] * b[(e / m / 2 * l + q) * m + e % m];
        }
    }
    let mut want = vec![C32::default(); 4 * hw];
    for q in 0..l {
        let back = (0..4 * m).map(|e| {
            let w = root[e % m] * root[e % m];
            y[e] * b[(e / m / 2 * l + q) * m + e % m].conj() * w
        });
        let back = CpuVector::Own(back.collect());
        s.nufft(&mut t, true, &back, &mut part).unwrap();
        for (e, want) in want.iter_mut().enumerate() {
            *want += part.get()[e] * phase[(e / hw / 2 * l + q) * hw + e % hw].conj();
        }
    }
    let run = |map, threads| {
        let s = CpuSpace::new(1, threads);
        let by = Segmented {
            l,
            b: &b,
            map,
            phase: &phase,
        };
        let spec = off_grid.spec(&c, (&root_w, ONE), false).unwrap();
        let keys = Keys::new(&spec, map);
        assert_eq!(keys.of.len(), map.frames);
        let mut t = s.segments(&spec, &by, keys).unwrap();
        let mut out = s.vector(4 * hw).unwrap();
        s.segmented(&mut t, &CpuVector::In(&x), &mut out).unwrap();
        out.get().to_vec()
    };
    let got = run(map, 1);
    let err = off(&got, &want);
    assert!(err < 1e-4, "{err}");
    assert!([2, 3, 9].iter().all(|&t| run(map, t) == got));
    // One map's interpolators for both frames is another operator.
    assert!(off(&run(ONE, 1), &want) > 1e-2);
}

/// Two frames on one trajectory with a field map each: `A^H A x` by the pair kernels against the
/// forward and then the adjoint.
#[test]
fn normal_takes_each_frame_s_field_map() {
    use super::sense_b0::{Field, SenseB0};
    let (m, hw) = (200, H * W);
    let c = Coils {
        grid: Grid {
            frames: 2,
            ..coils(1, 2).grid
        },
        ..coils(1, 2)
    };
    let traj = points(41, 1, m);
    let times: Vec<f32> = (0..m).map(|j| 0.02 * j as f32 / m as f32).collect();
    let field_at = |e: usize| 150.0 * ((e / W) as f32 / 4.0 - 1.0 + (e % W) as f32 / 20.0).sin();
    let two: Vec<f32> = (0..2 * hw)
        .map(|e| field_at(e % hw) * if e < hw { 1.0 } else { -0.5 })
        .collect();
    let ones = vec![1.0f32; m];
    let maps = draw(42, 2 * hw);
    let x = draw(43, 2 * hw);
    let times_w = CpuWeights::In(&times);
    let run = |map: &[f32], lead: Lead| {
        let s = CpuSpace::new(1, 2);
        let traj_w = CpuWeights::In(&traj);
        let off_grid = Off::<CpuSpace> {
            traj: &traj_w,
            items: 1,
            frames: 1,
            m,
        };
        let map_w = CpuWeights::In(map);
        let field = Field {
            map: &map_w,
            map_lead: lead,
            times: &times_w,
            segments: 12,
        };
        let root = (CpuWeights::In(&ones[..]), ONE);
        let stored = Some(CpuVector::In(&maps));
        let mut a = SenseB0::new(&s, c, stored, &off_grid, &field, root, true).unwrap();
        let mut normal = CpuVector::Own(vec![C32::default(); 2 * hw]);
        let mut y = CpuVector::Own(vec![C32::default(); 4 * m]);
        let mut twice = CpuVector::Own(vec![C32::default(); 2 * hw]);
        a.normal(&s, &CpuVector::In(&x), &mut normal).unwrap();
        a.forward(&s, &CpuVector::In(&x), &mut y).unwrap();
        a.adjoint(&s, &y, &mut twice).unwrap();
        let err = off(normal.get(), twice.get());
        assert!(err < 1e-4, "{err}");
        normal.get().to_vec()
    };
    let frames = Lead {
        items: 1,
        frames: 2,
    };
    let both = run(&two, frames);
    // One map for both frames is another operator on the second.
    assert!(off(&run(&two[..hw], ONE), &both) > 1e-2);
}

#[test]
fn the_pair_kernels_have_a_segment_and_a_byte_limit() {
    let keys = |n: usize| Keys {
        of: vec![(0, 0, 0); n],
        kernel: vec![0],
        planes: 1,
    };
    assert!(keys(1).fit(MOST, (256, 256)) && !keys(1).fit(MOST + 1, (8, 8)));
    // 285 MB each at 16 segments: three fit in 1 GiB.
    assert!(keys(3).fit(16, (256, 256)) && !keys(4).fit(16, (256, 256)));
    let source = include_str!("../../backend/cuda/solvers/noncart.cu");
    assert!(source.contains(&format!("#define NC_MOST {MOST}\n")));
}

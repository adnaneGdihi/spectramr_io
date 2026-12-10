//! D59 `offres.rs`: the coil-parallel kernel against the serial kernel it replaced, bitwise at
//! every thread count.

use super::super::super::kernels::math::axis::linspace_f32;
use super::super::super::kernels::nufft::{
    Geometry, Plan, adjoint_into, forward_into, image_to_grid, interp_at,
};
use super::super::super::masks::traj::{golden_angle_radial, ramp_dcf};
use super::super::offres::segment_weights;
use super::super::smooth::smooth_field;
use super::super::tests::run;
use super::super::tests_ops::bits;
use super::super::*;
use super::tests::{cplx, uniforms};

/// The kernel as it was before the coils ran in parallel: default options, one thread.
fn serial(x: &mut [C32], [b, c, h, w]: [usize; 4], theta: f64, u: &[f32]) {
    let t_ro = 5.0 * 1e-3;
    let sps = h.max(w);
    let spokes = (std::f64::consts::PI / 2.0 * sps as f64).ceil() as usize;
    let cycles = 2.0 * theta;
    let l = (((16.0 * cycles).ceil() + 1.0) as usize).max(2);
    let traj = golden_angle_radial(sps, spokes);
    let geo = Geometry::owner_default(h, w).unwrap();
    let plan = Plan::new(geo, &traj.kx, &traj.ky, 1).unwrap();
    let dcf = ramp_dcf(&traj, spokes);
    let two_pi = (2.0 * std::f64::consts::PI) as f32;
    let times: Vec<f32> = linspace_f32(-std::f32::consts::PI, std::f32::consts::PI, sps)
        .into_iter()
        .map(|v| v / two_pi * t_ro as f32)
        .collect();
    let (tau, by_seg) = segment_weights(&times, l);
    let idx: Vec<Vec<u32>> = by_seg
        .iter()
        .map(|seg| {
            (0..spokes)
                .flat_map(|s| seg.iter().map(move |&(p, _)| (s * sps + p) as u32))
                .collect()
        })
        .collect();
    let (m, hw, z) = (plan.samples(), h * w, C32::new(0.0, 0.0));
    let gain = {
        let mut delta = vec![z; hw];
        delta[(h / 2) * w + w / 2] = C32::new(1.0, 0.0);
        let mut y = vec![z; m];
        forward_into(&plan, &delta, &mut y, 1).unwrap();
        adjoint_into(&plan, &y, Some(&dcf), &mut delta, 1).unwrap();
        delta[(h / 2) * w + w / 2].re
    };
    let scale = (2.0 * std::f64::consts::PI * (cycles / t_ro)) as f32;
    let mut grid = vec![z; plan.geo.grid_len()];
    let (mut tmp, mut rec, mut acc, mut y0) = (vec![z; hw], vec![z; hw], vec![z; m], vec![z; m]);
    let mut kbin = vec![z; idx.iter().map(Vec::len).max().unwrap_or(0)];
    for s in 0..b {
        let omega: Vec<f32> = smooth_field(&u[16 * s..][..16], 1.5, h, w, 1)
            .unwrap()
            .into_iter()
            .map(|v| scale * v)
            .collect();
        for x in x[s * c * hw..][..c * hw].chunks_exact_mut(hw) {
            acc.fill(z);
            for ((seg, ix), &tl) in by_seg.iter().zip(&idx).zip(&tau) {
                if ix.is_empty() {
                    continue;
                }
                for ((d, &v), &om) in tmp.iter_mut().zip(x.iter()).zip(&omega) {
                    let (sn, cs) = (om * tl).sin_cos();
                    *d = v * C32::new(cs, -sn);
                }
                image_to_grid(&plan, &tmp, &mut grid, 1).unwrap();
                let out = &mut kbin[..ix.len()];
                interp_at(&plan, &grid, ix, out, 1).unwrap();
                for ((&j, k), q) in ix.iter().zip(out.iter()).zip(0..) {
                    acc[j as usize] += *k * seg[q % seg.len()].1;
                }
            }
            forward_into(&plan, x, &mut y0, 1).unwrap();
            acc.iter_mut().zip(&y0).for_each(|(a, y)| *a -= *y);
            adjoint_into(&plan, &acc, Some(&dcf), &mut rec, 1).unwrap();
            x.iter_mut().zip(&rec).for_each(|(v, r)| *v += *r / gain);
        }
    }
}

#[test]
fn the_coil_parallel_kernel_is_bitwise_the_serial_one_at_any_thread_count() {
    for (shape, theta) in [
        ([2, 5, 12, 10], 0.6),
        ([1, 16, 9, 13], 1.0),
        ([1, 1, 16, 16], 0.37),
    ] {
        let [b, c, h, w] = shape;
        let x = cplx(b * c * h * w, 0);
        let u = uniforms(16 * b);
        let mut want = x.clone();
        serial(&mut want, shape, theta, &u);
        let draws = Draws::new(vec![("rand".to_owned(), u)]);
        for threads in [1, 4, 16] {
            let got = run(
                Source::Registry,
                "offres_blur_noncartesian",
                shape,
                theta,
                Data::Complex(&x),
                &[],
                &draws,
                threads,
            )
            .unwrap();
            assert!(
                bits(got) == bits(Data::Complex(&want)),
                "{shape:?} theta {theta} threads {threads}"
            );
        }
    }
}

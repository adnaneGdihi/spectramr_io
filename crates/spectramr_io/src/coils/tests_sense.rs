use super::super::kernels::linalg::C64;
use super::alias::{AliasPlan, Pad, gather, scatter};
use super::maps_seeded::seeded_smooth_csm;
use super::sense::Sense;
use num_complex::Complex;

type C32 = Complex<f32>;

#[test]
fn the_sets_partition_the_padded_plane_and_scatter_inverts_gather() {
    for (h, r) in [(8, 2), (9, 2), (10, 4), (7, 1), (5, 5)] {
        let plan = AliasPlan::new(h, r).unwrap();
        let mut seen = vec![0u8; plan.sets() * r];
        for y0 in 0..plan.sets() {
            (0..r).for_each(|j| seen[plan.member(y0, j)] += 1);
        }
        assert!(seen.iter().all(|&v| v == 1), "h={h} r={r}");
        let w = 3;
        let src: Vec<f32> = (0..h * w).map(|i| i as f32 + 1.0).collect();
        let (mut dst, mut set) = (vec![0f32; h * w], vec![0f32; r]);
        for y0 in 0..plan.sets() {
            let rows: Vec<_> = plan.members(y0).collect();
            for x in 0..w {
                gather(&src, w, &rows, x, Pad::Zero, &mut set);
                scatter(&mut dst, w, &rows, x, &set);
            }
        }
        assert_eq!(dst, src, "h={h} r={r}");
    }
}

#[test]
fn a_padded_member_reads_the_edge_or_zero() {
    let plan = AliasPlan::new(5, 2).unwrap();
    let src = [1f32, 2.0, 3.0, 4.0, 5.0];
    let mut set = [0f32; 2];
    let rows: Vec<_> = plan.members(2).collect();
    gather(&src, 1, &rows, 0, Pad::Replicate, &mut set);
    assert_eq!(set, [3.0, 5.0]);
    gather(&src, 1, &rows, 0, Pad::Zero, &mut set);
    assert_eq!(set, [3.0, 0.0]);
}

#[test]
fn caipi_sets_partition_the_padded_plane_on_the_owners_lattice() {
    for (plane, rate, shift) in [
        ([4, 8], [2, 2], 1),
        ([5, 7], [2, 2], 1),
        ([6, 12], [3, 2], 2),
        ([3, 9], [3, 1], 0),
        ([4, 8], [2, 4], 7),
    ] {
        let plan = AliasPlan::caipi(plane, rate, shift).unwrap();
        let mut seen = vec![0u8; plan.sets() * plan.size()];
        for set in 0..plan.sets() {
            (0..plan.size()).for_each(|j| seen[plan.member(set, j)] += 1);
        }
        assert!(seen.iter().all(|&v| v == 1), "{plane:?} {rate:?} {shift}");
    }
    // Set (z0, y0) = (1, 0) of a 4 x 8 plane: partner q = 1 sits 2 slices on, H / (R_y R_z) = 2
    // rows back.
    let plan = AliasPlan::caipi([4, 8], [2, 2], 1).unwrap();
    let rows: Vec<usize> = (0..4).map(|j| plan.member(4, j)).collect();
    assert_eq!(rows, [8, 3 * 8 + 6, 8 + 4, 3 * 8 + 2]);
    let e = AliasPlan::caipi([4, 6], [2, 2], 1).unwrap_err().to_string();
    assert!(e.contains("CAIPI shift 1 needs"), "{e}");
}

/// Two coils that each see one of the two aliased rows only: the unfolding is exact, `g = 1`.
fn separable(h: usize, w: usize) -> Vec<C64> {
    let mut csm = vec![C64::new(0.0, 0.0); 2 * h * w];
    for y in 0..h {
        for x in 0..w {
            csm[(y / (h / 2)) * h * w + y * w + x] = C64::new(1.0, 0.0);
        }
    }
    csm
}

#[test]
fn separable_coils_have_unit_gfactor_and_collinear_ones_a_large_one() {
    let (h, w) = (8, 5);
    let plan = AliasPlan::new(h, 2).unwrap();
    let s = Sense {
        plan,
        coils: 2,
        w,
        psi_inv: None,
    };
    let g = s.gfactor(&separable(h, w), 1).unwrap();
    assert!(g.iter().all(|v| (v - 1.0).abs() < 1e-5), "{g:?}");
    let same = vec![C64::new(1.0, 0.0); 2 * h * w];
    let g = s.gfactor(&same, 1).unwrap();
    assert!(g.iter().all(|&v| v > 100.0), "{g:?}");
}

#[test]
fn unit_maps_with_eps_zero_leave_no_residual_and_the_residual_grows_with_eps() {
    let (h, w) = (8, 4);
    let s = Sense {
        plan: AliasPlan::new(h, 2).unwrap(),
        coils: 2,
        w,
        psi_inv: None,
    };
    let csm = separable(h, w);
    let x: Vec<C32> = (0..2 * h * w)
        .map(|i| C32::new(i as f32 * 0.1, 0.0))
        .collect();
    let zero = vec![0f32; csm.len()];
    let r0 = s.unfold_difference(&csm, &zero, &x, 1).unwrap();
    assert!(
        r0.iter()
            .all(|v| crate::kernels::math::exact::cabs(*v) < 1e-6)
    );
    let eps = vec![0.2f32; csm.len()];
    let r1 = s.unfold_difference(&csm, &eps, &x, 1).unwrap();
    assert!(
        r1.iter()
            .any(|v| crate::kernels::math::exact::cabs(*v) > 1e-3)
    );
}

#[test]
fn the_thread_count_does_not_change_a_result() {
    let (c, h, w) = (4, 64, 64);
    let mut u = vec![0f32; c * 8];
    (0..u.len()).for_each(|i| u[i] = ((i * 37 % 101) as f32) / 101.0);
    let axis = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|i| 2.0 * (i as f32 - (n / 2) as f32) / n as f32)
            .collect()
    };
    let m = seeded_smooth_csm(&u, &axis(h), &axis(w), 1).unwrap();
    assert_eq!(m, seeded_smooth_csm(&u, &axis(h), &axis(w), 5).unwrap());
    let csm: Vec<C64> = m
        .iter()
        .map(|z| C64::new(f64::from(z.re), f64::from(z.im)))
        .collect();
    let s = Sense {
        plan: AliasPlan::new(h, 2).unwrap(),
        coils: c,
        w,
        psi_inv: None,
    };
    assert_eq!(s.gfactor(&csm, 1).unwrap(), s.gfactor(&csm, 6).unwrap());
}

#[test]
fn seeded_maps_have_unit_sum_of_squares() {
    let (c, h, w) = (6, 16, 16);
    let u: Vec<f32> = (0..c * 8).map(|i| ((i * 53 % 97) as f32) / 97.0).collect();
    let axis = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|i| 2.0 * (i as f32 - (n / 2) as f32) / n as f32)
            .collect()
    };
    let m = seeded_smooth_csm(&u, &axis(h), &axis(w), 2).unwrap();
    for p in 0..h * w {
        let s: f32 = (0..c).map(|k| m[k * h * w + p].norm_sqr()).sum();
        assert!((s - 1.0).abs() < 1e-5, "pixel {p}: {s}");
    }
}

//! The host half of the device trajectory contract (`backend/cuda/traj`): the coordinates take
//! their `sin`/`cos` from `kernels::math::sincos` (the one the device transcribes), over the
//! whole argument range a trajectory reaches, and the density sums have the row definition the
//! device computes.

use super::super::kernels::math::axis::linspace_f32;
use super::super::kernels::math::sincos::sincos_f32;
use super::traj::{SpiralShape, golden_step_f32, radial, radial_dcf, spiral, spiral_dcf};

const PI32: f32 = std::f32::consts::PI;

fn ulps(a: f32, b: f32) -> u32 {
    (a.to_bits() as i32).abs_diff(b.to_bits() as i32)
}

/// The sweep the angles of a 20 000-spoke golden radial and a many-turn spiral cover, plus raw
/// bit patterns below 2^19.
fn sweep() -> impl Iterator<Item = f32> {
    let wide = (0..400_000).map(|i| -524_288.0f32 + 2.6 * i as f32);
    let fine = (0..400_000).map(|i| i as f32 * 0.001 - 200.0);
    let bits =
        (0..200_000u32).map(|i| f32::from_bits(0x3000_0000 + i.wrapping_mul(0x1234) % 0x1800_0000));
    wide.chain(fine).chain(bits.filter(|x| x.abs() < 524_288.0))
}

#[test]
fn the_shared_sincos_is_within_an_ulp_of_the_float64_truth_over_the_trajectory_range() {
    let mut off = 0usize;
    let mut n = 0usize;
    for x in sweep() {
        let (s, c) = sincos_f32(x);
        let (ts, tc) = (f64::from(x).sin() as f32, f64::from(x).cos() as f32);
        assert!(
            ulps(s, ts) <= 1 && ulps(c, tc) <= 1,
            "{x}: {s} {c} vs {ts} {tc}"
        );
        off += usize::from(s != ts) + usize::from(c != tc);
        n += 2;
    }
    assert!(
        off * 10_000 < n,
        "{off} of {n} results are not the rounded truth"
    );
}

#[test]
fn the_radial_coordinates_are_built_from_the_shared_sincos() {
    let (per, spokes) = (33, 700);
    let t = radial(per, spokes, true);
    let r = linspace_f32(-0.5, 0.5, per);
    let ga = golden_step_f32();
    for s in 0..spokes {
        let (sn, cs) = sincos_f32(s as f32 * ga);
        for (j, &v) in r.iter().enumerate() {
            assert_eq!(t.kx[s * per + j].to_bits(), (v * cs * 2.0 * PI32).to_bits());
            assert_eq!(t.ky[s * per + j].to_bits(), (v * sn * 2.0 * PI32).to_bits());
        }
    }
}

#[test]
fn the_spiral_coordinates_are_built_from_the_shared_sincos() {
    let (arms, per, turns) = (9, 64, 4.0f32);
    let t = spiral(arms, f64::from(turns), per, true);
    let th = linspace_f32(0.0, 1.0, per);
    let shape = SpiralShape::new(per);
    for a in 0..arms {
        let angle = (a as f64 * std::f64::consts::PI * (3.0 - 5f64.sqrt())) as f32;
        for (j, &v) in th.iter().enumerate() {
            let (sn, cs) = sincos_f32(v * 2.0 * PI32 * turns + angle);
            let r = shape.radius(v);
            assert_eq!(t.kx[a * per + j].to_bits(), (r * cs * 2.0 * PI32).to_bits());
            assert_eq!(t.ky[a * per + j].to_bits(), (r * sn * 2.0 * PI32).to_bits());
        }
    }
}

#[test]
fn a_density_is_normalised_to_its_count_and_repeats_its_row() {
    for (per, rows) in [(7usize, 5usize), (64, 33), (129, 3)] {
        let d = radial_dcf(per, rows).unwrap();
        let s = spiral_dcf(rows, per.max(2));
        for v in [&d, &s] {
            let n = v.len();
            assert!(v[..n / rows] == v[n / rows..2 * n / rows] || rows == 1);
            let sum: f64 = v.iter().map(|&x| f64::from(x)).sum();
            // A zero weight is replaced by the smallest positive one, so the mean sits a little above 1.
            assert!((sum / n as f64 - 1.0).abs() < 0.1, "{sum} over {n}");
            assert!(v.iter().all(|&x| x > 0.0));
        }
    }
}

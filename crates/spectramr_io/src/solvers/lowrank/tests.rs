//! The lane's operations against answers known in closed form.

use super::Ops;
use super::temporal::dft;
use super::tiles::Tiling;
use crate::solvers::space::{C32, Space};
use crate::solvers::space_cpu::CpuSpace;

/// Frames with disjoint supports are orthogonal columns: their norms are the singular values, so
/// thresholding scales frame `f` by `max(0, 1 - t / norm_f)`.
#[test]
fn thresholding_orthogonal_frames_scales_each_by_its_norm() {
    let (frames, plane) = (3, (2, 3));
    let s = CpuSpace::new(1, 2);
    let tiles = Tiling::new(frames, plane, plane);
    let norms = [5.0f32, 2.0, 0.5];
    let mut x = s.vector(frames * 6).unwrap();
    for (f, v) in norms.iter().enumerate() {
        x.get_mut().unwrap()[f * 6 + 2 * f] = C32::new(0.0, *v);
    }
    let mut work = s.vector(s.svt_work(&tiles)).unwrap();
    let out = s.scalars(0.0).unwrap();
    s.block_nuclear(&tiles, &mut work, &x, &out).unwrap();
    assert!((out.at(0) - 7.5).abs() < 1e-6);
    let t = s.scalars(1.0).unwrap();
    s.svt(&tiles, &t, &mut work, &mut x).unwrap();
    for (f, want) in [4.0f32, 1.0, 0.0].iter().enumerate() {
        let got = x.get()[f * 6 + 2 * f];
        assert!((got - C32::new(0.0, *want)).norm() < 1e-6, "{got}");
    }
}

/// A constant series has its DFT in frequency 0 alone, `sqrt(E)` times its value.
#[test]
fn the_frame_matrix_of_a_constant_series_is_its_dc_term() {
    let (e, plane) = (4, (1, 2));
    let s = CpuSpace::new(1, 1);
    let mut x = s.vector(e * 2).unwrap();
    x.get_mut().unwrap().fill(C32::new(3.0, 0.0));
    let mut y = s.vector(e * 2).unwrap();
    let f = s.weights(&dft(e, false)).unwrap();
    s.mix_frames(&f, (e, e), plane, &x, &mut y).unwrap();
    for (k, v) in y.get().iter().enumerate() {
        let want = if k < 2 { 6.0 } else { 0.0 };
        assert!((v - C32::new(want, 0.0)).norm() < 1e-6, "{k}: {v}");
    }
}

/// A block larger than the plane is the plane; the last tile of an axis is the remainder.
#[test]
fn tiles_cover_the_plane_once() {
    let t = Tiling::new(2, (5, 7), (4, 16));
    assert_eq!((t.grid(), t.blocks()), ((2, 1), 2));
}

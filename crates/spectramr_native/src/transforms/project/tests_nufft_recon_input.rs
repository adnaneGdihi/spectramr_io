//! The adjoint stage's inputs for BART radial (T9): the readout-major layout gives the samples
//! of the transposed acquisition-major k-space, and the built golden-angle coordinates are
//! `masks::traj::golden_angle_radial`. Planted: an unknown layout or trajectory mode, a key mode
//! with no key, a built mode given a key, and a golden-angle shape under 2 samples are refused.

use super::super::super::masks::traj::golden_angle_radial;
use super::super::super::sample::Array;
use super::nufft_recon_input::{Layout, MAX_RECON_BYTES, Source, budget, golden_angle, samples};

const C: usize = 2;
const A: usize = 3;
const S: usize = 5;

/// `(2C, A, S, 1)` and the same values stored `(2C, S, A, 1)`.
fn both() -> (Array<'static>, Array<'static>) {
    let n = A * S;
    let v: Vec<f32> = (0..2 * C * n).map(|i| (i as f32 * 0.29).cos()).collect();
    let mut t = vec![0.0f32; v.len()];
    for ch in 0..2 * C {
        for a in 0..A {
            for s in 0..S {
                t[ch * n + s * A + a] = v[ch * n + a * S + s];
            }
        }
    }
    (
        Array::owned(&[2 * C, A, S, 1], v).unwrap(),
        Array::owned(&[2 * C, S, A, 1], t).unwrap(),
    )
}

#[test]
fn the_readout_major_layout_reads_the_same_samples_through_strides() {
    let (acq, ro) = both();
    let (want, c, shape) = samples(&acq, Layout::AcquisitionMajor).unwrap();
    let (got, c2, shape2) = samples(&ro, Layout::ReadoutMajor).unwrap();
    assert_eq!((c, shape), (C, (A, S)));
    assert_eq!((c2, shape2), (C, (A, S)));
    assert_eq!(got, want);
}

#[test]
fn golden_angle_coordinates_are_the_mask_kernels_scaled() {
    let t = golden_angle_radial(S, A);
    let (k0, k1) = golden_angle((A, S), 1.0).unwrap();
    assert_eq!((k0, k1), (t.kx.clone(), t.ky.clone()));
    let (h0, _) = golden_angle((A, S), 0.5).unwrap();
    let want: Vec<f32> = t.kx.iter().map(|v| v * 0.5).collect();
    assert_eq!(h0, want);
}

#[test]
fn bad_layouts_and_trajectory_modes_are_refused_by_name() {
    let e = Layout::parse("spoke_major").unwrap_err().to_string();
    assert!(e.contains("kspace_layout \"spoke_major\""), "{e}");
    let e = Source::parse(Some("spiral"), None).unwrap_err().to_string();
    assert!(
        e.contains("trajectory \"spiral\": one of 'key', 'golden_angle'"),
        "{e}"
    );
    let e = Source::parse(None, None).unwrap_err().to_string();
    assert!(e.contains("trajectory 'key' needs a trajectory_key"), "{e}");
    let e = Source::parse(Some("golden_angle"), Some("traj".into()))
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("trajectory_key \"traj\" would be ignored"),
        "{e}"
    );
    assert_eq!(
        Source::parse(None, Some("t".into())).unwrap(),
        Source::Key("t".into())
    );
    assert_eq!(
        Source::parse(Some("golden_angle"), None).unwrap(),
        Source::GoldenAngle
    );
}

#[test]
fn a_golden_angle_shape_without_two_samples_or_a_spoke_is_refused() {
    for shape in [(A, 1), (0, S)] {
        let e = golden_angle(shape, 1.0).unwrap_err().to_string();
        assert!(e.contains("needs >= 1 spoke of >= 2 samples"), "{e}");
    }
}

#[test]
fn an_odd_channel_count_or_a_float64_kspace_is_refused() {
    let odd = Array::owned(&[3, A, S, 1], vec![0.0f32; 3 * A * S]).unwrap();
    let e = samples(&odd, Layout::ReadoutMajor).unwrap_err().to_string();
    assert!(e.contains("(2C, A, S, 1) or (2C, S, A, 1)"), "{e}");
    let wide = Array::owned(&[2, A, S, 1], vec![0.0f64; 2 * A * S]).unwrap();
    let e = samples(&wide, Layout::ReadoutMajor)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("precision 'double' (float64 k-space) is refused"),
        "{e}"
    );
}

#[test]
fn a_kspace_with_no_samples_left_is_refused_in_either_layout() {
    for (shape, layout) in [
        ([2, A, 0, 1], Layout::AcquisitionMajor),
        ([2, 0, S, 1], Layout::AcquisitionMajor),
        ([2, 0, A, 1], Layout::ReadoutMajor),
    ] {
        let empty = Array::owned(&shape, Vec::<f32>::new()).unwrap();
        let e = samples(&empty, layout).unwrap_err().to_string();
        assert!(e.contains("holds no samples"), "{shape:?}: {e}");
    }
}

#[test]
fn a_recon_past_the_byte_bound_or_overflowing_is_refused_before_allocating() {
    assert!(budget(32, (190, 230), 2, 2).is_ok());
    let e = budget(32, (100_000, 100_000), 2, 2)
        .unwrap_err()
        .to_string();
    assert!(e.contains("is the header's matrixSize corrupt?"), "{e}");
    assert!(budget(usize::MAX, (2, 2), 2, 2).is_err());
    assert!(budget(1, (usize::MAX, 2), 1, 2).is_err());
    let side = ((MAX_RECON_BYTES / 8 / 4) as f64).sqrt() as usize;
    assert!(budget(1, (side, side), 1, 1).is_ok());
    assert!(budget(1, (side + 2, side + 2), 1, 1).is_err());
}

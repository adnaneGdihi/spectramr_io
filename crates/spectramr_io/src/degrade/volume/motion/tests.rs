//! The motion axes against what a schedule must do; parity with the owner's torch code is
//! `tests/test_degrade_volume_motion.py`.

use super::super::geometry::{Fields, Geometry};
use super::super::{VolumeCall, apply_volume};
use crate::core::error::Result;
use crate::core::meta::Meta;
use crate::degrade::{C32, Data, DataMut, Draws, Inputs};

const SHAPE: [usize; 5] = [2, 2, 6, 9, 10];

fn geom(mode: &str, slice_order: &str) -> Geometry {
    Geometry::from_fields(&Fields {
        mode: Some(mode.into()),
        slice_order: Some(slice_order.into()),
        ..Fields::default()
    })
    .unwrap()
}

fn vol() -> Vec<C32> {
    let at = |i: usize| ((i * 37 % 23) as f32 - 7.0) * 0.25;
    (0..SHAPE.iter().product())
        .map(|i| C32::new(at(i), at(3 * i + 1)))
        .collect()
}

fn run(
    (name, g): (&str, &Geometry),
    threads: usize,
    x: &[C32],
    opts: &[(&str, f64)],
    draws: &Draws,
) -> Result<Vec<C32>> {
    let call = VolumeCall {
        name,
        shape: SHAPE,
        theta: 1.0,
        master_seed: Some(5),
        threads,
        geometry: g,
    };
    let mut out = vec![C32::new(0.0, 0.0); x.len()];
    let opts: Vec<_> = (opts.iter())
        .map(|(k, v)| ((*k).to_owned(), Meta::Float(*v)))
        .collect();
    let (from, to) = (Data::Complex(x), DataMut::Complex(&mut out));
    apply_volume(&call, from, to, &opts, draws, &Inputs::default())?;
    Ok(out)
}

fn worst(a: &[C32], b: &[C32]) -> f32 {
    a.iter().zip(b).fold(0.0, |m, (a, b)| m.max((a - b).norm()))
}

#[test]
fn a_motion_of_size_zero_is_the_identity_through_the_gather() {
    let x = vol();
    let still: [(&str, &[(&str, f64)]); 5] = [
        ("pulsatile_motion", &[("max_amplitude_px", 0.0)]),
        ("gradient_scaling_drift", &[("max_scale", 0.0)]),
        ("local_intermittent_motion", &[("peak_mm", 0.0)]),
        ("mechanical_vibration", &[("max_amplitude_mm", 0.0)]),
        (
            "rigid_motion",
            &[("max_translation", 0.0), ("max_rotation", 1e-30)],
        ),
    ];
    for (name, opts) in still {
        for g in [
            geom("volume_3d", "interleaved"),
            geom("multislice_2d", "sequential"),
        ] {
            let y = run((name, &g), 2, &x, opts, &Draws::default()).unwrap();
            let e = worst(&x, &y);
            assert!(e < 2e-5, "{name}: {e}");
        }
    }
}

#[test]
fn a_constant_line_shift_moves_the_image_by_whole_voxels() {
    // u = 1 for every line: dx = max_shift_px along the readout.
    let (x, g) = (vol(), geom("volume_3d", "interleaved"));
    let [b, _, d, h, w] = SHAPE;
    let draws = Draws::new(vec![("rand".to_owned(), vec![1.0; b * d * h])]);
    let y = run(
        ("random_motion", &g),
        2,
        &x,
        &[("max_shift_px", 3.0)],
        &draws,
    )
    .unwrap();
    let want: Vec<C32> = (0..x.len())
        .map(|i| x[i / w * w + (i % w + w - 3) % w])
        .collect();
    let e = worst(&want, &y);
    assert!(e < 2e-5, "{e}");
}

#[test]
fn the_result_does_not_depend_on_the_thread_count() {
    let x = vol();
    for name in super::ops().map(|o| o.name) {
        for g in [
            geom("volume_3d", "interleaved"),
            geom("multislice_2d", "sequential"),
        ] {
            let of = |n| run((name, &g), n, &x, &[], &Draws::default()).unwrap();
            assert_eq!(of(1), of(3), "{name}");
        }
    }
}

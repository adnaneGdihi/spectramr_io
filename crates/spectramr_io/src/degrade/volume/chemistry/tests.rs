//! The chemistry axes against what each must do; parity with the owner's torch code is
//! `tests/test_degrade_volume_chemistry.py`.

use super::super::geometry::{Fields, Geometry};
use super::super::{VolumeCall, apply_volume};
use crate::core::meta::Meta;
use crate::degrade::{Data, DataMut, Draws, Inputs};

const SHAPE: [usize; 5] = [2, 2, 4, 9, 8];
const AXES: [&str; 8] = [
    "metal_artifact",
    "chemical_shift_phase",
    "flow_ghosts",
    "flow_voids",
    "b0_drift",
    "gradient_delay",
    "gradwarp_residual",
    "offres_blur_noncartesian",
];

fn run(name: &str, mode: &str, theta: f64, x: &[f32], opts: &[(String, Meta)]) -> Vec<f32> {
    let geometry = Geometry::from_fields(&Fields {
        mode: Some(mode.into()),
        ..Fields::default()
    })
    .unwrap();
    let call = VolumeCall {
        name,
        shape: SHAPE,
        theta,
        master_seed: Some(5),
        threads: 2,
        geometry: &geometry,
    };
    let mut out = vec![f32::NAN; x.len()];
    let (draws, inputs) = (Draws::default(), Inputs::default());
    let io = (Data::Real(x), DataMut::Real(&mut out));
    apply_volume(&call, io.0, io.1, opts, &draws, &inputs).unwrap();
    out
}

fn image() -> Vec<f32> {
    (0..SHAPE.iter().product::<usize>())
        .map(|i| ((i * 37 % 23) as f32 - 11.5) * 0.25)
        .collect()
}

#[test]
fn theta_zero_returns_a_real_input_in_the_owners_domain() {
    let x = image();
    let abs: Vec<f32> = x.iter().map(|v| v.abs()).collect();
    for name in AXES {
        let signed = matches!(
            name,
            "metal_artifact" | "chemical_shift_phase" | "flow_voids" | "offres_blur_noncartesian"
        );
        for mode in ["multislice_2d", "volume_3d"] {
            let want = if signed { &x } else { &abs };
            assert_eq!(&run(name, mode, 0.0, &x, &[]), want, "{name} {mode}");
        }
    }
}

#[test]
fn metal_without_a_shift_only_voids_the_sphere() {
    let x = image();
    // A wide readout and RF bandwidth leaves every shift below the float32 rounding of a pixel.
    let opts = ["readout_bw_hz_per_px", "rf_bandwidth_hz"].map(|k| (k.into(), Meta::Float(1e30)));
    for mode in ["multislice_2d", "volume_3d"] {
        let y = run("metal_artifact", mode, 0.4, &x, &opts);
        let kept = y.iter().zip(&x).filter(|(a, b)| a == b).count();
        let void = y.iter().filter(|&&v| v == 0.0).count();
        assert_eq!(kept + void, x.len(), "{mode}");
        assert!(void > 0 && kept > void, "{mode}: {void} voided");
    }
}

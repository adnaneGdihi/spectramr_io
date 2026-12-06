//! The project stages that run kernels on threads give the same bytes at 1 and at 4 threads, on
//! subjects above the parallel threshold (`scoped_par::PAR_MIN_BYTES`), so the threaded paths run.

use super::super::super::rng::Stream;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::super::sample::{Domain as ImageDomain, Image, Kind};
use super::super::stage::{DrawKey, Stage, StageCtx};
use super::combine::{CoilCombine, Method, RealInput};
use super::espirit_stage::EspiritSensitivity;
use super::kspace_norm::KSpaceNormalization;
use super::kspace_scale::{Domain, PatchDims, ScaleSpec};
use super::multi_echo::BundleMultiEcho;
use super::noise_gate::NoiseGate;
use super::resample_ref::ResampleToReference;
use super::scout::ScoutAcquisition;
use super::sync::PhysicsSynchronization;
use super::truncation::KSpaceTruncation;
use super::undersample::ImageUndersampling;
use num_complex::Complex;

const EYE: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn normals(seed: u64, n: usize) -> Vec<f32> {
    let mut v = vec![0f32; n];
    Stream::from_seed(seed).fill_normal_f32(0, &mut v).unwrap();
    v
}

fn image(data: Array<'static>) -> Entry<'static> {
    Entry::Image(Image::held(data, EYE, Kind::Scalar, ImageDomain::Image).unwrap())
}

fn complex(seed: u64, shape: &[usize]) -> Array<'static> {
    let n: usize = shape.iter().product();
    let v = normals(seed, 2 * n);
    let z: Vec<Complex<f32>> = (v.as_chunks::<2>().0.iter())
        .map(|&[re, im]| Complex::new(re, im))
        .collect();
    Array::owned(shape, z).unwrap()
}

/// 8 coils of `(128, 96, 2)` complex64 (1.5 MiB per image), maps and interleaved k-space.
fn coil_subject() -> Subject<'static> {
    let sh = [8, 128, 96, 2];
    let n: usize = sh.iter().product();
    Subject::new(vec![
        ("input".into(), image(complex(1, &sh))),
        ("target".into(), image(complex(2, &sh))),
        ("sensitivity_complex".into(), image(complex(3, &sh))),
        (
            "kspace".into(),
            image(Array::owned(&[16, 128, 96, 2], normals(4, 2 * n)).unwrap()),
        ),
    ])
    .unwrap()
}

/// A real `(4, 256, 128, 2)` float32 image (1 MiB) and its target.
fn real_subject() -> Subject<'static> {
    let sh = [4, 256, 128, 2];
    let n: usize = sh.iter().product();
    Subject::new(vec![
        (
            "input".into(),
            image(Array::owned(&sh, normals(5, n)).unwrap()),
        ),
        (
            "target".into(),
            image(Array::owned(&sh, normals(6, n)).unwrap()),
        ),
    ])
    .unwrap()
}

/// Every entry's name and bytes (an error: its text).
fn run(stage: &dyn Stage, mut s: Subject<'static>, threads: usize) -> Vec<(String, Vec<u8>)> {
    let key = DrawKey {
        root: "7".into(),
        pass: 0,
        sample: "s".into(),
    };
    if let Err(e) = stage.apply(&mut s, &mut StageCtx::new(Ok(key), 0, threads)) {
        return vec![("error".into(), e.to_string().into_bytes())];
    }
    let names: Vec<String> = s.keys().map(str::to_string).collect();
    names
        .into_iter()
        .map(|k| {
            let b = match s.get(&k).unwrap() {
                Entry::Image(i) => i.data().bytes().to_vec(),
                Entry::Array { data, .. } => data.bytes().to_vec(),
                Entry::Meta(m) => format!("{m:?}").into_bytes(),
            };
            (k, b)
        })
        .collect()
}

fn scale(domain: Domain) -> KSpaceNormalization {
    KSpaceNormalization {
        scale: ScaleSpec {
            percentile: 0.99,
            eps: 1e-8,
            log_scaling: true,
            center_fraction: Some(0.25),
            domain,
            patch: PatchDims::Spatial,
        },
        input_reference: false,
    }
}

#[test]
fn project_stages_give_the_same_bytes_at_one_and_four_threads() {
    let s = |v: &[&str]| v.iter().map(|k| k.to_string()).collect::<Vec<_>>();
    let combine = |method| CoilCombine {
        method,
        keys: s(&["input", "target"]),
        sensitivity_key: "sensitivity_complex".into(),
        groups: 1,
        real_input: RealInput::EvenChannelsArePairs,
    };
    let coil: Vec<(&str, Box<dyn Stage>)> = vec![
        (
            "sync",
            Box::new(PhysicsSynchronization {
                source_key: "input".into(),
                kspace_key: "kspace_sync".into(),
            }),
        ),
        (
            "scout",
            Box::new(ScoutAcquisition {
                resolution: (32, 24),
                image_domain: true,
                keys: s(&["input", "kspace"]),
            }),
        ),
        (
            "truncation",
            Box::new(KSpaceTruncation {
                size: (64, 45),
                kspace_dataset: false,
            }),
        ),
        ("kspace_norm", Box::new(scale(Domain::Kspace))),
        ("kspace_norm_acs", Box::new(scale(Domain::AcsWindow))),
        ("combine_rss", Box::new(combine(Method::Rss))),
        ("combine_sense", Box::new(combine(Method::Sense))),
        (
            "espirit",
            Box::new(EspiritSensitivity {
                acs_size: 24,
                kernel_size: 3,
                eigen_threshold: 0.02,
                keys: s(&["input"]),
                strict: true,
                cache: None,
            }),
        ),
    ];
    for (name, stage) in &coil {
        let one = run(stage.as_ref(), coil_subject(), 1);
        assert!(
            one[0].0 != "error",
            "{name}: {:?}",
            String::from_utf8_lossy(&one[0].1)
        );
        assert!(one == run(stage.as_ref(), coil_subject(), 4), "{name}");
    }
    let real: Vec<(&str, Box<dyn Stage>)> = vec![
        (
            "undersample",
            Box::new(ImageUndersampling {
                acceleration: 4.0,
                center_fraction: 0.08,
                mask_type: "radial".into(),
                image_key: "input".into(),
                given: None,
            }),
        ),
        (
            "noise_gate",
            Box::new(NoiseGate {
                keys: s(&["input", "target"]),
                percentile: 20.0,
                mask_value: 0.0,
            }),
        ),
    ];
    for (name, stage) in &real {
        let one = run(stage.as_ref(), real_subject(), 1);
        assert!(
            one[0].0 != "error",
            "{name}: {:?}",
            String::from_utf8_lossy(&one[0].1)
        );
        assert!(one == run(stage.as_ref(), real_subject(), 4), "{name}");
    }
}

#[test]
fn resample_to_reference_gives_the_same_bytes_at_one_and_four_threads() {
    let subject = || {
        let (a, b) = ([4, 256, 128, 2], [4, 200, 160, 3]);
        let n = |s: [usize; 4]| s.iter().product::<usize>();
        Subject::new(vec![
            (
                "input".into(),
                image(Array::owned(&a, normals(7, n(a))).unwrap()),
            ),
            (
                "seg".into(),
                image(Array::owned(&b, normals(8, n(b))).unwrap()),
            ),
        ])
        .unwrap()
    };
    let stage = ResampleToReference {
        name: "seg".into(),
        reference: "input".into(),
        crop_pad: true,
    };
    let one = run(&stage, subject(), 1);
    assert!(one[0].0 != "error" && one[1].1.len() == 4 * 256 * 128 * 2 * 4);
    assert!(one == run(&stage, subject(), 4));
}

#[test]
fn bundle_multi_echo_gives_the_same_bytes_at_one_and_four_threads() {
    let echo = |k| {
        let sh = [3, 160, 192];
        Array::owned(&sh, normals(k, sh.iter().product())).unwrap()
    };
    let stage = BundleMultiEcho {
        echoes: vec![echo(1), echo(2), echo(3)],
        compute: super::super::super::core::dtype::DType::F64,
        te_len: None,
        validate: true,
    };
    let s = || {
        let aux = Array::owned(&[1, 1, 1, 1], vec![0f32]).unwrap();
        Subject::new(vec![("aux".into(), image(aux))]).unwrap()
    };
    let one = run(&stage, s(), 1);
    let err = String::from_utf8_lossy(&one[0].1).into_owned();
    assert!(one.len() == 3 && one[1].0 == "input", "{err}");
    assert_eq!(one[1].1.len(), 3 * (3 * 160 * 192) * 8);
    assert!(one == run(&stage, s(), 4));
}

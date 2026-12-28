//! `FlowSyntheticDataset` against the owner's frozen output (`tests/goldens/flow_golden.npz`,
//! frozen from the retired Python dataset): the phantom and every item key from the owner's own draws (injected),
//! the Rust draws by a two-sample KS test, and the option contract.

use super::super::core::npy::Npy;
use super::super::core::reader::Reader;
use super::super::kernels::synth::flow_phantom::Phantom;
use super::super::rng::{Item as SeedItem, derive_seed};
use super::super::sample::{Array, Meta};
use super::family::{Family, Missing};
use super::flow::{Draws, Flow};
use super::index::Entry;
use super::options::Options;
use super::steps::selector;
use num_complex::Complex;
use std::path::Path;

const GOLDEN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/goldens/flow_golden.npz"
);

fn golden(key: &str) -> Array<'static> {
    let src = Npy::open(Path::new(GOLDEN), &selector(None, key)).expect(key);
    let lay = src.layout();
    let mut a = Array::zeros_of(lay.dtype, &lay.shape).unwrap();
    src.read_into(a.bytes_mut().unwrap()).unwrap();
    a
}

fn g32(key: &str) -> Vec<f32> {
    golden(key).view::<f32>().unwrap().to_vec()
}

fn options(spec: &[f64]) -> Vec<(String, Meta)> {
    let f = |i: usize| Meta::Float(spec[i]);
    let int = |i: usize| Meta::Int(spec[i] as i64);
    [
        ("grid", Meta::List((0..3).map(int).collect())),
        ("voxel_size_mm", Meta::List((3..6).map(f).collect())),
        ("frames", int(6)),
        ("coils", int(7)),
        ("vessels", int(8)),
        ("background_order", int(9)),
        ("acceleration", f(10)),
        ("venc", f(11)),
        ("peak_velocity", f(12)),
        ("noise_std", f(13)),
        ("background_amplitude", f(14)),
        ("center_fraction", f(15)),
        ("sampling_sigma", f(16)),
        ("sampling_pattern", Meta::Str("kt_vd_gaussian".into())),
        ("encoding_scheme", Meta::Str("four_point_reference".into())),
        ("split", Meta::Str("train".into())),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v))
    .collect()
}

fn flow(o: &[(String, Meta)]) -> super::super::core::error::Result<Flow> {
    let opts = Options::new(super::family::spec("flow_synthetic")?, o)?;
    let f = Flow::parse(&opts)?;
    opts.finish()?;
    Ok(f)
}

fn case(c: &str) -> Flow {
    let spec = golden(&format!("flow__{c}__spec"))
        .view::<f64>()
        .unwrap()
        .to_vec();
    flow(&options(&spec)).unwrap()
}

/// Largest absolute difference, and the largest magnitude of `want`.
fn err<T: Copy>(
    got: &[T],
    want: &[T],
    abs: impl Fn(T, T) -> f64,
    mag: impl Fn(T) -> f64,
) -> (f64, f64) {
    assert_eq!(got.len(), want.len());
    let e = got
        .iter()
        .zip(want)
        .map(|(&a, &b)| abs(a, b))
        .fold(0.0, f64::max);
    (e, want.iter().map(|&b| mag(b)).fold(0.0, f64::max))
}

#[test]
fn the_phantom_is_the_owners_from_its_draws() {
    for c in ["a", "b"] {
        let f = case(c);
        let ph = Phantom::of(
            &f.spec,
            &g32(&format!("flow__{c}__u")),
            &g32(&format!("flow__{c}__z")),
        );
        let flat = |v: &[[f32; 3]]| v.iter().flatten().copied().collect::<Vec<f32>>();
        let tex: Vec<f32> = ph.texture.iter().flatten().copied().collect();
        for (name, got) in [
            ("centres", flat(&ph.centres)),
            ("directions", flat(&ph.directions)),
            ("radii", ph.radii.clone()),
            ("peaks", ph.peaks.clone()),
            ("waveform", ph.waveform.clone()),
            ("texture", tex),
            ("background", ph.background.clone()),
            ("common_phase", ph.common.clone()),
            ("coil_centres", flat(&ph.coil_centres)),
            ("coil_phase", ph.coil_phase.clone()),
        ] {
            let want = g32(&format!("flow__{c}__ph_{name}"));
            let (e, m) = err(
                &got,
                &want,
                |a, b| f64::from((a - b).abs()),
                |b| f64::from(b.abs()),
            );
            eprintln!("flow {c} phantom {name}: {e:.2e} of {m:.2e}");
            assert!(
                e <= 4.0 * f64::from(f32::EPSILON) * m.max(1.0),
                "{name}: {e}"
            );
        }
    }
}

#[test]
fn every_key_is_the_owners_from_its_draws() {
    for c in ["a", "b"] {
        let f = case(c);
        let nx = f.spec.grid[0];
        for x in [nx / 4, nx / 2 + 1, (3 * nx) / 4] {
            let p = format!("flow__{c}__x{x}__");
            let d = Draws {
                uniform: g32(&format!("flow__{c}__u")),
                normal: g32(&format!("flow__{c}__z")),
                mask: g32(&format!("flow__{c}__mask_u")),
                noise: g32(&format!("{p}noise")),
            };
            let item = f.assemble(1, x, &d).unwrap();
            for k in &item.order[..12] {
                let (a, _) = item.subject.array(k).unwrap();
                let want = golden(&format!("{p}{k}"));
                assert_eq!(a.shape(), want.shape(), "{k}");
                let (e, m) = if a.dtype().is_complex() {
                    let mag = |z: Complex<f32>| f64::from(crate::kernels::math::exact::cabs(z));
                    err(
                        a.view::<Complex<f32>>().unwrap(),
                        want.view().unwrap(),
                        |u, v| mag(u - v),
                        mag,
                    )
                } else {
                    let abs = |u: f32, v: f32| f64::from((u - v).abs());
                    err(a.view::<f32>().unwrap(), want.view().unwrap(), abs, |v| {
                        f64::from(v.abs())
                    })
                };
                eprintln!("flow {c} x={x} {k}: {e:.2e} of {m:.2e}");
                let exact = [
                    "mask",
                    "vessel_mask",
                    "static_mask",
                    "inlet_mask",
                    "outlet_mask",
                    "venc",
                    "voxel_size_mm",
                ];
                if exact.contains(&k.as_str()) {
                    assert_eq!(e, 0.0, "{k}");
                } else {
                    // Measured <= 1.3 eps32 of the largest value; 8 eps covers SLEEF against
                    // libm (<= 2 ulp per transcendental) through the sums and the FFT.
                    assert!(e <= 8.0 * f64::from(f32::EPSILON) * m, "{k}: {e} of {m}");
                }
            }
            assert_eq!(
                item.order[12..],
                ["encoding_scheme", "subject_id", "slice_index", "n_slices"]
            );
            assert!(
                matches!(item.subject.get("subject_id"), Some(super::super::sample::Entry::Meta(Meta::Str(s))) if s == "train-001")
            );
        }
    }
}

#[test]
fn served_draws_match_the_owner_in_distribution() {
    let f = case("a");
    let stat: Vec<f64> = (0..64i128)
        .map(|s| {
            let key = |name: &str, i: i128| {
                derive_seed(
                    SeedItem::Int(0),
                    "flow_synthetic",
                    &[SeedItem::Str(name), SeedItem::Int(i)],
                )
                .unwrap()
            };
            let d = f
                .draws(key("train", s), key("train.noise", s * 8 + 4))
                .unwrap();
            let item = f.assemble(s as i64, 4, &d).unwrap();
            let t = item
                .subject
                .array("target")
                .unwrap()
                .0
                .view::<Complex<f32>>()
                .unwrap()
                .to_vec();
            t.iter()
                .map(|z| f64::from(crate::kernels::math::exact::cabs(*z)))
                .sum::<f64>()
                / t.len() as f64
        })
        .collect();
    let owner = golden("dist__flow_a_mean_abs_target")
        .view::<f64>()
        .unwrap()
        .to_vec();
    let d = super::tests_pde::ks2(stat, owner.clone());
    let bound = super::tests_pde::ks2_bound(64, owner.len());
    eprintln!("flow KS D = {d:.3} (bound {bound:.3})");
    assert!(d <= bound, "D = {d}");
}

#[test]
fn options_and_entries_are_checked() {
    let spec = golden("flow__a__spec").view::<f64>().unwrap().to_vec();
    let mut o = options(&spec);
    o.push(("train_subjects".into(), Meta::Int(3)));
    assert!(
        flow(&o)
            .err()
            .unwrap()
            .to_string()
            .contains("train_subjects")
    );
    let mut o = options(&spec);
    o[14].1 = Meta::Str("two_point".into());
    assert!(flow(&o).is_err());
    let mut o = options(&spec);
    o[6].1 = Meta::Float(1000.0);
    assert!(flow(&o).err().unwrap().to_string().contains("centre box"));
    let f = flow(&options(&spec)).unwrap();
    let mut e = Entry::new(String::new(), Some(99));
    e.meta = vec![
        ("subject".into(), Meta::Int(0)),
        ("subject_seed".into(), Meta::Int(1)),
        ("noise_seed".into(), Meta::Int(2)),
    ];
    assert!(f.item(0, &e, &Err(Missing::Scope)).is_err());
    e.slice = Some(3);
    let a = f.item(0, &e, &Err(Missing::Scope)).unwrap();
    let b = f.item(0, &e, &Err(Missing::Scope)).unwrap();
    let t = |i: &super::item::Item| {
        i.subject
            .array("target")
            .unwrap()
            .0
            .view::<Complex<f32>>()
            .unwrap()
            .to_vec()
    };
    assert_eq!(t(&a), t(&b));
}

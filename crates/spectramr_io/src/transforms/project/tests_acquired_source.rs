//! [`acquired_source`](super::acquired_source) on the host stages and the device plans: an item
//! that serves its own measurement is acquired from it, an item with one k-space as before, and
//! both sides refuse the same ambiguous items.

use super::super::super::core::dtype::DType;
use super::super::super::masks::loader::Pattern;
use super::super::super::sample::args::Res;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::super::device::{Call, Plan, TensorDesc, describe};
use super::super::stage::Stage;
use super::super::testkit::ctx;
use super::acquired::AcquiredMeasurement;
use super::acquired_source::{SOURCE_KEY, acquired_source};
use super::bookkeeping::KSpaceToInput;
use super::loader_mask::LoaderMask;
use super::physics_mask::PhysicsMasking;
use super::truncation::KSpaceTruncation;
use std::sync::Arc;

const SHAPE: [usize; 4] = [2, 4, 16, 1];

/// A k-space whose every value is `seed` (never zero), so a source is read off one voxel.
fn image(seed: usize) -> Entry<'static> {
    let a = Array::owned(&SHAPE, vec![seed as f32; SHAPE.iter().product()]).unwrap();
    Entry::Image(Image::new(a, None, Kind::Scalar, Domain::Image).unwrap())
}

/// The images `keys`, the `k`-th valued `k + 1`.
fn subject(keys: &[&str]) -> Subject<'static> {
    let e = keys.iter().enumerate();
    Subject::new(e.map(|(k, n)| (n.to_string(), image(k + 1))).collect()).unwrap()
}

fn mask() -> Arc<LoaderMask> {
    Arc::new(LoaderMask::new(4.0, 0.25, false, Pattern::Uniform, 3))
}

fn values(s: &Subject<'_>, key: &str) -> Vec<f32> {
    let x = s.image(key).unwrap().data();
    x.view::<f32>().unwrap().to_vec()
}

fn plan(name: &str, keys: &[&str]) -> Result<Plan, String> {
    let shape: Vec<usize> = [2].iter().chain(&SHAPE).copied().collect();
    let inputs: Vec<(String, TensorDesc)> = keys
        .iter()
        .map(|k| {
            let shape = shape.clone();
            let dtype = DType::F32;
            (k.to_string(), TensorDesc { shape, dtype })
        })
        .collect();
    let axis = vec![("phase_encode_axis".to_string(), Meta::Int(-1))];
    let items = vec![
        if name == "AcquiredMeasurement" {
            axis
        } else {
            vec![]
        };
        2
    ];
    let core: Vec<(String, Res)> = vec![("mask".into(), Res::Core(mask()))];
    let masks = name == "PhysicsInformedMasking";
    let res = if masks {
        vec![core.clone(), core]
    } else {
        vec![]
    };
    let call = Call {
        name,
        inputs: &inputs,
        items: &items,
        meta: &[],
        seeds: None,
        image: "input",
        res: &res,
        prepared: Default::default(),
    };
    let plan = describe(&call).map_err(|e| e.to_string())?;
    Ok(plan.expect("a described stage"))
}

#[test]
fn the_rule_prefers_the_items_own_measurement_and_keeps_the_order_of_every_other_item() {
    let of = |keys: &[&str]| {
        acquired_source("S", |k| keys.contains(&k))
            .map(|s| s.map(|s| s.key))
            .map_err(|e| e.to_string())
    };
    assert_eq!(of(&["input", "target"]), Ok(None));
    assert_eq!(of(&["kspace", "target"]), Ok(Some("kspace")));
    assert_eq!(
        of(&["kspace", "kspace_raw", "mask"]),
        Ok(Some("kspace_raw"))
    );
    assert_eq!(
        of(&["kspace", "measured_kspace"]),
        Ok(Some("measured_kspace"))
    );
    for other in ["kspace_raw", "mask"] {
        let e = of(&["kspace", "measured_kspace", other]).unwrap_err();
        assert!(
            e.contains(&format!("'{other}'")) && e.contains("ambiguous"),
            "{e}"
        );
    }
}

#[test]
fn the_mask_acquires_the_measured_repetition_and_leaves_the_target() {
    let mut s = subject(&["input", "measured_kspace", "target", "kspace"]);
    let stage = PhysicsMasking { mask: mask() };
    stage.apply(&mut s, &mut ctx(true, 1)).unwrap();
    let m = values(&s, "mask");
    assert!(m.contains(&0.0) && m.contains(&1.0));
    let want: Vec<f32> = m.iter().chain(&m).map(|v| 2.0 * v).collect();
    assert_eq!(
        (values(&s, "input"), values(&s, "measured_kspace")),
        (want.clone(), want)
    );
    assert!(values(&s, "target").iter().all(|&v| v == 3.0));
    assert!(values(&s, "kspace").iter().all(|&v| v == 4.0));
    let stamp = s.get(SOURCE_KEY).map(|e| format!("{e:?}"));
    assert!(stamp.unwrap().contains("measured_kspace"));
    // A second mask would act on the masked measurement.
    let e = stage.apply(&mut s, &mut ctx(true, 1)).unwrap_err();
    assert!(e.to_string().contains("already masked"), "{e}");
}

#[test]
fn the_equispaced_lines_are_counted_in_the_measurement_not_in_the_reference() {
    let mut s = subject(&["target", "kspace"]);
    let on = |k: usize| (2..14).contains(&(k % 16));
    let v = (0..SHAPE.iter().product()).map(|k| f32::from(u8::from(on(k))));
    let a = Array::owned(&SHAPE, v.collect()).unwrap();
    let x = Image::new(a, None, Kind::Scalar, Domain::Image).unwrap();
    s.insert("measured_kspace".into(), Entry::Image(x));
    let mask = Arc::new(LoaderMask::new(4.0, 0.25, false, Pattern::Equispaced, 0));
    PhysicsMasking { mask }
        .apply(&mut s, &mut ctx(true, 1))
        .unwrap();
    let m = values(&s, "mask");
    let lines: Vec<usize> = (0..16).filter(|&j| m[j] > 0.0).collect();
    // Line 0 is on the lattice and in `kspace`, not in the measurement.
    assert_eq!(lines, [4, 6, 7, 8, 9, 12]);
}

#[test]
fn an_item_with_one_kspace_carries_no_stamp_and_its_kspace_is_the_target() {
    let mut s = subject(&["kspace"]);
    PhysicsMasking { mask: mask() }
        .apply(&mut s, &mut ctx(true, 1))
        .unwrap();
    assert!(!s.contains(SOURCE_KEY));
    assert_eq!(values(&s, "target"), values(&s, "kspace"));
}

#[test]
fn the_other_acquiring_stages_read_the_measured_repetition() {
    let keys = ["input", "measured_kspace", "target", "kspace"];
    let mut s = subject(&keys);
    KSpaceToInput.apply(&mut s, &mut ctx(true, 1)).unwrap();
    assert_eq!(values(&s, "input")[0], 2.0);
    let mut s = subject(&keys);
    let acquired = AcquiredMeasurement { pe_last: true };
    acquired.apply(&mut s, &mut ctx(true, 1)).unwrap();
    assert_eq!(
        (values(&s, "input")[0], values(&s, "target")[0]),
        (2.0, 3.0)
    );
    // A repetition stack: the measurement never becomes its own reference.
    let mut s = subject(&["input", "measured_kspace"]);
    KSpaceToInput.apply(&mut s, &mut ctx(true, 1)).unwrap();
    assert!(!s.contains("target"));
    let e = PhysicsMasking { mask: mask() }
        .apply(&mut s, &mut ctx(true, 1))
        .unwrap_err();
    assert!(e.to_string().contains("no 'target'"), "{e}");
}

#[test]
fn the_device_plans_read_the_key_the_host_reads() {
    let stages = [
        "PhysicsInformedMasking",
        "_KSpaceToInputTransform",
        "AcquiredMeasurement",
    ];
    for name in stages {
        let p = plan(name, &["input", "measured_kspace", "target", "kspace"]).unwrap();
        assert_eq!(p.reads, ["measured_kspace"], "{name}");
        assert!(p.outputs.iter().all(|o| o.key != "target"), "{name}");
        assert_eq!(plan(name, &["kspace"]).unwrap().reads, ["kspace"], "{name}");
        assert_eq!(
            plan(name, &["kspace", "kspace_raw"]).unwrap().reads,
            ["kspace_raw"]
        );
        let e = plan(name, &["kspace", "measured_kspace", "kspace_raw"]).unwrap_err();
        assert!(e.contains("ambiguous"), "{name}: {e}");
    }
    let stamp = |keys: &[&str]| plan("PhysicsInformedMasking", keys).map(|p| p.host);
    let key = Meta::Str("measured_kspace".into());
    let own = stamp(&["measured_kspace", "target"]).unwrap();
    assert_eq!(own, [(SOURCE_KEY.to_string(), vec![key; 2])]);
    assert!(stamp(&["kspace"]).unwrap().is_empty());
    let e = stamp(&["input", "measured_kspace"]).unwrap_err();
    assert!(e.contains("no 'target'"), "{e}");
    let p = plan("_KSpaceToInputTransform", &["input", "measured_kspace"]).unwrap();
    assert_eq!(p.outputs.len(), 1);
}

#[test]
fn the_truncation_cuts_the_measurement_as_it_cuts_the_input() {
    let mut s = subject(&["input", "measured_kspace"]);
    let cut = KSpaceTruncation {
        size: (4, 8),
        kspace_dataset: true,
    };
    cut.apply(&mut s, &mut ctx(true, 1)).unwrap();
    assert_eq!(values(&s, "input"), vec![1.0; 64]);
    assert_eq!(values(&s, "measured_kspace"), vec![2.0; 64]);
}

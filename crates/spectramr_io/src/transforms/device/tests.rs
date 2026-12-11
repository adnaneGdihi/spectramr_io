//! The descriptions declare the host stage's outputs and refuse what the device cannot run by
//! name, before any backend is involved.

use super::super::super::core::dtype::DType;
use super::super::super::core::meta::Meta;
use super::*;

fn t(shape: &[usize], dtype: DType) -> TensorDesc {
    TensorDesc {
        shape: shape.to_vec(),
        dtype,
    }
}

fn opts(kv: &[(&str, Meta)]) -> Vec<(String, Meta)> {
    kv.iter().map(|(k, v)| ((*k).into(), v.clone())).collect()
}

fn call<'a>(
    name: &'a str,
    inputs: &'a [(String, TensorDesc)],
    items: &'a [Vec<(String, Meta)>],
    meta: &'a [Vec<(String, Meta)>],
) -> Call<'a> {
    Call {
        name,
        inputs,
        items,
        meta,
        seeds: None,
        image: "input",
        res: &[],
    }
}

fn keys(p: &Plan) -> Vec<(&str, Vec<usize>, DType)> {
    p.outputs
        .iter()
        .map(|o| (o.key.as_str(), o.shape.clone(), o.dtype))
        .collect()
}

#[test]
fn acquired_declares_two_copies_and_the_mask_at_the_image_rank() {
    let items = vec![opts(&[("phase_encode_axis", Meta::Int(-1))]); 2];
    for shape in [vec![2, 4, 8, 6, 3], vec![2, 4, 8, 6]] {
        let inputs = [("kspace".to_string(), t(&shape, DType::C64))];
        let p = describe(&call("AcquiredMeasurement", &inputs, &items, &[]))
            .unwrap()
            .unwrap();
        let mut m = shape.clone();
        m[1] = 1;
        assert_eq!(
            keys(&p),
            [
                ("input", shape.clone(), DType::C64),
                ("measured_kspace", shape.clone(), DType::C64),
                ("mask", m, DType::F32),
            ]
        );
        assert_eq!(
            (p.reads.as_slice(), p.status),
            (&["kspace".to_string()][..], true)
        );
    }
}

#[test]
fn acquired_prefers_kspace_raw_and_refuses_odd_real_coils_and_integers() {
    let items = vec![opts(&[("phase_encode_axis", Meta::Int(-2))])];
    let both = [
        ("kspace".to_string(), t(&[1, 2, 4, 4, 1], DType::C64)),
        ("kspace_raw".to_string(), t(&[1, 4, 4, 4, 1], DType::F32)),
    ];
    let p = describe(&call("AcquiredMeasurement", &both, &items, &[]))
        .unwrap()
        .unwrap();
    assert_eq!((p.reads[0].as_str(), p.params[0]), ("kspace_raw", 0.0));
    for (c, dtype, want) in [(3, DType::F32, "odd count"), (2, DType::I16, "not int16")] {
        let x = [("kspace".to_string(), t(&[1, c, 4, 4, 1], dtype))];
        let e = describe(&call("AcquiredMeasurement", &x, &items, &[])).unwrap_err();
        assert!(e.to_string().contains(want), "{e}");
    }
}

fn rep_items(pattern: &str) -> Vec<(String, Meta)> {
    opts(&[
        ("acceleration", Meta::Float(4.0)),
        ("center_fraction", Meta::Float(0.08)),
        ("mode", Meta::Str("complementary".into())),
        ("seed", Meta::Int(3)),
        ("pattern", Meta::Str(pattern.into())),
    ])
}

#[test]
fn rep_declares_the_host_outputs_in_order_and_one_key_pair_per_slice() {
    let x = t(&[2, 3, 8, 32, 2], DType::C64);
    let inputs = [
        ("input".to_string(), x.clone()),
        ("input_alt".to_string(), t(&[2, 1, 8, 32, 2], DType::F32)),
    ];
    let items = vec![rep_items("cartesian_1d"); 2];
    let meta = vec![
        opts(&[("file_id", Meta::Str("a".into()))]),
        opts(&[("file_id", Meta::Int(7))]),
    ];
    let p = describe(&call("ComplementaryRepMasking", &inputs, &items, &meta))
        .unwrap()
        .unwrap();
    let names: Vec<&str> = p.outputs.iter().map(|o| o.key.as_str()).collect();
    assert_eq!(
        names,
        [
            "realised_acceleration",
            "input",
            "input_alt",
            "mask",
            "measured_kspace",
            "loss_mask",
            "support_mask"
        ]
    );
    assert_eq!(p.outputs[0].shape, [2]);
    assert_eq!(p.outputs[3].shape, [2, 1, 8, 32, 2]);
    assert_eq!(p.tables.len(), 2 * 2 * 2 * 8);
}

#[test]
fn rep_refuses_the_2d_patterns_and_a_missing_file_id_by_name() {
    let inputs = [("input".to_string(), t(&[1, 1, 8, 32, 1], DType::C64))];
    let meta = vec![opts(&[("file_id", Meta::Str("a".into()))])];
    let items = vec![rep_items("poisson_disk")];
    let e = describe(&call("ComplementaryRepMasking", &inputs, &items, &meta)).unwrap_err();
    assert!(
        e.to_string().contains("\"poisson_disk\" has no CUDA path"),
        "{e}"
    );
    let items = vec![rep_items("cartesian_1d")];
    let none = vec![opts(&[])];
    let e = describe(&call("ComplementaryRepMasking", &inputs, &items, &none)).unwrap_err();
    assert!(e.to_string().contains("carries none"), "{e}");
}

#[test]
fn a_single_output_stage_is_the_degenerate_plan_and_a_bad_rank_raises() {
    let items = vec![opts(&[])];
    let x = [("input".to_string(), t(&[1, 1, 4, 4], DType::F32))];
    let p = single(&call("Ghosting", &x, &items, &[])).unwrap();
    assert_eq!(keys(&p), [("input", vec![1, 1, 4, 4], DType::F32)]);
    assert!(
        describe(&call("Ghosting", &x, &items, &[]))
            .unwrap()
            .is_none()
    );
    let bad = [("input".to_string(), t(&[4, 4, 4], DType::F32))];
    let e = image5("Ghosting", "input", &bad[0].1).unwrap_err();
    assert!(e.to_string().contains("not a batch of images"), "{e}");
}

#[test]
fn every_stage_that_writes_a_status_names_its_reasons() {
    for name in names() {
        let r = reasons(name);
        assert!(!r.is_empty(), "{name} writes a status and lists no reason");
        assert!(
            r.iter().all(|(c, why)| *c != 0 && !why.is_empty()),
            "{name}"
        );
        for (c, _) in r {
            assert!(message(name, *c, "f").starts_with("f"), "{name} {c}");
        }
    }
    assert!(reasons("Ghosting").is_empty());
}

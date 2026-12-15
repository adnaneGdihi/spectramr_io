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
fn rep_plans_every_grid_pattern_and_refuses_a_missing_file_id_by_name() {
    let inputs = [("input".to_string(), t(&[1, 1, 8, 32, 1], DType::C64))];
    let meta = vec![opts(&[("file_id", Meta::Str("a".into()))])];
    let items = vec![rep_items("poisson_disk")];
    let p = describe(&call("ComplementaryRepMasking", &inputs, &items, &meta))
        .unwrap()
        .unwrap();
    assert_eq!((p.params.len(), p.params[4], p.params[9]), (10, 1.0, 0.0));
    for (pattern, code) in [("radial", 1.0), ("golden_angle", 1.0), ("spiral", 2.0)] {
        let items = vec![rep_items(pattern)];
        let p = describe(&call("ComplementaryRepMasking", &inputs, &items, &meta))
            .unwrap()
            .unwrap();
        assert_eq!((p.params.len(), p.params[4], p.params[9]), (10, 1.0, code));
    }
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

/// Stages whose positive status raises the host's own unprefixed text, byte for byte.
const HOST_TEXT_ERRORS: &[&str] = &["SimulateULFFromQMaps"];

#[test]
fn every_stage_that_writes_a_status_names_its_reasons() {
    for name in HOST_TEXT_ERRORS {
        assert!(
            !reasons(name).is_empty(),
            "{name}: a stale host-text exemption"
        );
    }
    // Keyed on the plan's status (checked in `describe`), not on the row: Crop writes none.
    let planted = Plan {
        status: true,
        ..Plan::default()
    };
    let red = |r: Reasons| {
        owes_reasons("Planted", &planted, r)
            .unwrap_err()
            .to_string()
    };
    assert!(red(&[]).contains("writes a status and lists no reason"));
    assert!(red(&[(1, 5, "a"), (5, 9, "b")]).contains("overlap"));
    assert!(red(&[(0, 2, "a")]).contains("holds 0"));
    assert!(red(&[(-2, 0, "a")]).contains("holds 0"));
    assert!(red(&[(-1, 1, "a")]).contains("holds 0"));
    assert!(red(&[(3, 2, "a")]).contains("is empty"));
    assert!(red(&[(-3, -1, "w"), (-1, -1, "v")]).contains("overlap"));
    owes_reasons("Planted", &Plan::default(), &[]).unwrap();
    owes_reasons("Planted", &planted, &[(4, 9, "b"), (1, 3, "a")]).unwrap();
    owes_reasons("Planted", &planted, &[(-2, -1, "w"), (1, 3, "a")]).unwrap();
    let e = reason("ComplementaryRepMasking", 9)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("ComplementaryRepMasking: status code 9 is in none"),
        "{e}"
    );
    assert!(reason("KeptMeasurementCheck", 2).is_err());
    for name in names() {
        let r = reasons(name);
        owes_reasons(name, &Plan::default(), r).unwrap();
        for &(lo, hi, why) in r {
            assert!(!why.is_empty(), "{name}");
            for c in [lo, hi] {
                assert_eq!(reason(name, c).unwrap(), why);
                let text = message(
                    name,
                    c,
                    &MsgCtx {
                        aux: [0.0; 2],
                        file_id: "f",
                        item: &[],
                        image: "img",
                    },
                );
                // An error names the item; a warning, or an error the host raises unprefixed (its
                // GPU test holds the text equal to the host's), is the host's own text.
                let host_text = c < 0 || HOST_TEXT_ERRORS.contains(&name);
                assert!(host_text || text.starts_with("f"), "{name} {c}: {text}");
                assert!(c > 0 || !text.starts_with("f:"), "{name} {c}: {text}");
            }
        }
    }
    assert!(reasons("Ghosting").is_empty());
}

// Merges append SUBJECT rows from two sides; one op under two spellings would describe twice.
#[test]
fn subject_names_are_distinct_up_to_spelling() {
    let key = |n: &str| {
        n.trim_start_matches('_')
            .trim_end_matches("Transform")
            .to_lowercase()
    };
    let n = names();
    let keys: std::collections::HashSet<_> = n.iter().map(|s| key(s)).collect();
    assert_eq!(keys.len(), n.len(), "{n:?}");
}

// The device's OPS table is the second list a merge appends to; each SUBJECT row needs one body.
#[cfg(feature = "cuda")]
#[test]
fn every_subject_row_has_one_device_body() {
    let ops = crate::backend::cuda::subject::names();
    for n in names() {
        assert_eq!(ops.iter().filter(|o| **o == n).count(), 1, "{n}");
    }
}

// CoilWhitening and SVDCoilCompressionOnInput report the eigendecomposition's two failures under
// the same codes and text; each keeps its own reason wording.
#[test]
fn eigh_status_codes_and_text_per_stage() {
    let ctx = |file_id| MsgCtx {
        aux: [0.0; 2],
        file_id,
        item: &[],
        image: "img",
    };
    for name in ["CoilWhitening", "SVDCoilCompressionOnInput"] {
        assert_eq!(
            message(name, 4, &ctx("f")),
            "f: eigh: the matrix holds a non-finite value"
        );
        assert_eq!(
            message(name, 5, &ctx("f")),
            "f: eigh: QL iteration did not converge"
        );
    }
    assert_eq!(
        reason("CoilWhitening", 4).unwrap(),
        "the noise covariance holds a non-finite value"
    );
    assert_eq!(
        reason("CoilWhitening", 5).unwrap(),
        "the covariance eigendecomposition did not converge"
    );
    assert_eq!(
        reason("SVDCoilCompressionOnInput", 4).unwrap(),
        "a slice's coil Gram holds a non-finite value"
    );
    assert_eq!(
        reason("SVDCoilCompressionOnInput", 5).unwrap(),
        "a slice's Gram eigendecomposition did not converge"
    );
    assert_eq!(
        message("SVDCoilCompressionOnInput", 9, &ctx("f")),
        "f: SVDCoilCompressionOnInput status 9"
    );
    assert_eq!(
        message("CoilWhitening", 9, &ctx("f")),
        "f: CoilWhitening status 9"
    );
}

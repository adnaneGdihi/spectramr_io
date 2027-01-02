//! `SfcConformalFmriKeys`'s description: the keys, shapes and dtypes it declares, the labels it
//! uploads, the status reasons, and the refusals it shares with the host stage.

use super::super::super::core::dtype::DType::{self, C64, F32, F64, I64};
use super::super::super::core::meta::Meta;
use super::sfc_keys::{HEAD, JACOBIAN, NOT_FINITE, PASS, REASONS, REC, TOO_SMALL, UPLOAD, message};
use super::{Call, MsgCtx, Plan, TensorDesc, describe, reason};

fn t(shape: &[usize], dtype: DType) -> (String, TensorDesc) {
    (
        "input".into(),
        TensorDesc {
            shape: shape.to_vec(),
            dtype,
        },
    )
}

fn opts(kv: &[(&str, Meta)]) -> Vec<(String, Meta)> {
    kv.iter().map(|(k, v)| ((*k).into(), v.clone())).collect()
}

fn all() -> Vec<(String, Meta)> {
    opts(&[
        ("conformal_jacobian", Meta::Bool(true)),
        ("cortex_flatten_grid", Meta::Bool(true)),
        ("glm_design_matrix", Meta::Bool(true)),
        ("scanner_id", Meta::Bool(true)),
        ("site_id", Meta::Bool(true)),
        ("field_strength", Meta::Bool(true)),
        ("glm_design_n_timepoints", Meta::Int(16)),
        ("conformal_map", Meta::Str("mobius".into())),
        ("dc_alpha", Meta::Float(0.5)),
        ("conformal_mobius_alpha_re", Meta::Float(0.25)),
        ("conformal_mobius_alpha_im", Meta::Float(-0.5)),
    ])
}

fn labels(k: usize) -> Vec<(String, Meta)> {
    let list = |v: &[&str]| Meta::List(v.iter().map(|s| Meta::Str((*s).into())).collect());
    opts(&[
        ("scanner", list(&["Siemens", "GE"][k % 2..][..1].repeat(3))),
        ("site", list(&["a", "b", "c"])),
        (
            "field_strength",
            Meta::List(vec![Meta::Float(1.5 + k as f64); 3]),
        ),
    ])
}

fn plan(
    inputs: &[(String, TensorDesc)],
    items: &[Vec<(String, Meta)>],
    meta: &[Vec<(String, Meta)>],
) -> super::super::super::core::error::Result<Plan> {
    let call = Call {
        name: "SfcConformalFmriKeys",
        inputs,
        items,
        meta,
        seeds: None,
        image: "input",
        res: &[],
        prepared: Default::default(),
    };
    describe(&call).map(|p| p.expect("a described stage"))
}

fn outs(p: &Plan) -> Vec<(&str, Vec<usize>, DType)> {
    p.outputs
        .iter()
        .map(|o| (o.key.as_str(), o.shape.clone(), o.dtype))
        .collect()
}

#[test]
fn every_key_is_stacked_on_the_batch_axis_in_the_owners_order() {
    let inputs = [t(&[2, 3, 8, 6], F32)];
    let items = vec![all(); 2];
    let meta = [labels(0), labels(1)];
    let p = plan(&inputs, &items, &meta).unwrap();
    assert_eq!(
        outs(&p),
        [
            ("conformal_jacobian", vec![2, 3, 1, 8, 6], F32),
            ("cortex_flatten_grid", vec![2, 3, 64, 64, 2], F32),
            ("design_matrix", vec![2, 3, 16], F32),
            ("scanner_id", vec![2, 3], I64),
            ("site_id", vec![2, 3], I64),
            ("field_strength", vec![2, 3], F32),
        ]
    );
    assert!(p.status && p.reads.is_empty());
    assert_eq!(p.tables.len(), 2 * 3 * (8 + 8 + 4));
    assert_eq!(p.params.len(), HEAD + REC * 6);
    assert_eq!(p.params[..HEAD], [1.0, 0.25, -0.5, 0.25]);
    assert_eq!(p.params[HEAD], JACOBIAN);
}

#[test]
fn the_dtypes_follow_the_reference() {
    for (dt, jac, grid) in [(F64, F64, F64), (C64, F32, C64)] {
        let inputs = [t(&[1, 2, 4, 4], dt)];
        let p = plan(&inputs, &[all()], &[labels(0)]).unwrap();
        let o = outs(&p);
        assert_eq!((o[0].2, o[1].2, o[2].2), (jac, grid, grid), "{dt:?}");
    }
}

#[test]
fn the_ids_are_the_hosts_blake2b_values_stacked_per_item() {
    let inputs = [t(&[2, 3, 4, 4], F32)];
    let items = vec![opts(&[("scanner_id", Meta::Bool(true))]); 2];
    let p = plan(&inputs, &items, &[labels(0), labels(1)]).unwrap();
    let id = |s: &str| super::super::project::sfc_keys_values::stable_id(s).to_le_bytes();
    let want: Vec<u8> = ["Siemens", "Siemens", "Siemens", "GE", "GE", "GE"]
        .iter()
        .flat_map(|s| id(s))
        .collect();
    assert_eq!(p.tables, want);
    assert_eq!(p.params[HEAD], UPLOAD);
    assert!(!p.status);
}

#[test]
fn an_override_is_a_read_and_a_copy() {
    let inputs = [
        t(&[2, 3, 8, 6], F32),
        (
            "_conformal_jacobian_override".into(),
            TensorDesc {
                shape: vec![2, 3, 1, 8, 6],
                dtype: F32,
            },
        ),
    ];
    let items = vec![opts(&[("conformal_jacobian", Meta::Bool(true))]); 2];
    let p = plan(&inputs, &items, &[]).unwrap();
    assert_eq!(p.reads, ["_conformal_jacobian_override"]);
    assert_eq!(outs(&p), [("conformal_jacobian", vec![2, 3, 1, 8, 6], F32)]);
    assert_eq!((p.params[HEAD], p.params[HEAD + 1]), (PASS, 0.0));
    assert!(!p.status);
}

#[test]
fn the_hosts_refusals_come_through() {
    let items = vec![all(); 2];
    let no_ref = [(
        "kspace".into(),
        TensorDesc {
            shape: vec![2, 4],
            dtype: C64,
        },
    )];
    assert!(
        plan(&no_ref, &items, &[labels(0), labels(1)])
            .unwrap_err()
            .to_string()
            .contains("needs a tensor under image")
    );
    let half = [t(&[2, 3, 4, 4], DType::F16)];
    assert!(plan(&half, &items, &[labels(0), labels(1)]).is_err());
    let bare = vec![opts(&[("conformal_jacobian", Meta::Bool(true))]); 2];
    let inputs = [t(&[2, 3, 4, 4], F32)];
    assert!(
        plan(&inputs, &bare, &[])
            .unwrap_err()
            .to_string()
            .contains("no real Jacobian")
    );
    let mixed = [all(), opts(&[("scanner_id", Meta::Bool(true))])];
    assert!(plan(&inputs, &mixed, &[]).is_err());
}

#[test]
fn the_items_must_attach_the_same_keys() {
    let inputs = [t(&[2, 3, 4, 4], F32)];
    let items = vec![opts(&[("field_strength", Meta::Bool(true))]); 2];
    let one = [labels(0), Vec::new()];
    assert!(
        plan(&inputs, &items, &one)
            .unwrap_err()
            .to_string()
            .contains("attach the same keys")
    );
}

#[test]
fn the_status_reasons_name_both_codes_and_the_text_is_the_hosts() {
    assert_eq!(
        reason("SfcConformalFmriKeys", NOT_FINITE).unwrap(),
        REASONS[0].2
    );
    assert_eq!(
        reason("SfcConformalFmriKeys", TOO_SMALL).unwrap(),
        REASONS[1].2
    );
    assert!(reason("SfcConformalFmriKeys", 3).is_err());
    let item = all();
    let ctx = |aux| MsgCtx {
        aux,
        file_id: "f0",
        item: &item,
        image: "input",
    };
    let low = message(TOO_SMALL, &ctx([0.125, 0.0]));
    assert!(
        low.starts_with(
            "f0: conformal_jacobian minimum 0.125 is below dc_alpha / 2 = 0.25 (dc_alpha = 0.5)"
        ),
        "{low}"
    );
    let nan = message(NOT_FINITE, &ctx([3.0, 4.0]));
    assert!(
        nan.contains("(row 3, column 4)") && nan.contains("Mobius"),
        "{nan}"
    );
}

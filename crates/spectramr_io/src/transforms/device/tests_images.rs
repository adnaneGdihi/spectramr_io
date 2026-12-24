//! Which entries of a batch a device stage moves: the host's images, and only on one grid.

use super::super::super::core::dtype::DType;
use super::super::super::core::meta::Meta;
use super::tests::{call, t};
use super::*;

const C64: DType = DType::C64;
const F32: DType = DType::F32;

type Given = Vec<(&'static str, Meta)>;

fn texts(v: &[&str]) -> Meta {
    Meta::List(v.iter().map(|s| Meta::Str((*s).into())).collect())
}

fn ints(v: &[i64]) -> Meta {
    Meta::Tuple(v.iter().map(|&n| Meta::Int(n)).collect())
}

/// `name` over one item whose `typed` entries the collate gave as image dicts.
fn plan(
    name: &str,
    options: &[(&str, Meta)],
    inputs: &[(&str, &[usize], DType)],
    typed: &[&str],
) -> Result<Plan> {
    let inputs: Vec<_> = (inputs.iter())
        .map(|(k, s, d)| ((*k).to_owned(), t(s, *d)))
        .collect();
    let items = [(options.iter())
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect::<Vec<_>>()];
    let kind = |k: &&str| (format!("{k}.type"), Meta::Str("intensity".into()));
    let meta = [typed.iter().map(kind).collect::<Vec<_>>()];
    let call = call(name, &inputs, &items, &meta);
    Ok(describe(&call)?.expect("a device stage"))
}

fn outputs(p: &Plan) -> Vec<&str> {
    p.outputs.iter().map(|o| o.key.as_str()).collect()
}

const IMAGE: [usize; 5] = [1, 2, 12, 10, 3];
const BARE: [usize; 5] = [1, 1, 12, 10, 3];

#[test]
fn a_bare_tensor_beside_image_dicts_is_left_as_the_host_leaves_it() {
    let rows: [(&str, Given, DType, &str); 5] = [
        (
            "KSpaceTruncation",
            vec![
                ("size", ints(&[6, 5])),
                ("kspace_dataset", Meta::Bool(false)),
            ],
            F32,
            "mask",
        ),
        (
            "NoiseGateTransform",
            vec![
                ("keys", texts(&["input", "target"])),
                ("threshold_percentile", Meta::Float(40.0)),
                ("mask_value", Meta::Float(0.0)),
            ],
            F32,
            "target",
        ),
        (
            "SmartGeometricStandardization",
            vec![("target_shape", ints(&[6, 20]))],
            F32,
            "target",
        ),
        (
            "ComplexToRealTransform",
            vec![
                ("keys", texts(&["input", "target"])),
                ("interleave", Meta::Bool(true)),
                ("interleaved_dtype", Meta::Str("float32".into())),
            ],
            C64,
            "target",
        ),
        (
            "CoilCombineTransform",
            vec![
                ("method", Meta::Str("rss_image".into())),
                ("keys", texts(&["input", "target"])),
                ("real_input", Meta::Str("even_channels_are_pairs".into())),
                ("pairing", Meta::Str("slice_interleave".into())),
                ("mount", Meta::Str("chain".into())),
                ("precision", Meta::Str("single".into())),
                ("sensitivity_key", Meta::Str("sensitivity_maps".into())),
                ("channel_groups", Meta::Int(1)),
            ],
            C64,
            "target",
        ),
    ];
    for (name, options, dtype, bare) in rows {
        let inputs: [(&str, &[usize], DType); 2] = [("input", &IMAGE, dtype), (bare, &BARE, dtype)];
        let p = plan(name, &options, &inputs, &["input"]).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(outputs(&p).contains(&"input"), "{name}");
        assert!(
            !outputs(&p).contains(&bare),
            "{name} moves a tensor that is no image"
        );
        // A batch of bare tensors alone says nothing, so each entry may be an image.
        let p = plan(name, &options, &inputs, &[]).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(outputs(&p).contains(&bare), "{name}");
    }
}

#[test]
fn a_gather_refuses_an_image_on_another_grid() {
    let six = ints(&[1, 0, 1, 0, 0, 0]);
    let select = [("include", Meta::None), ("exclude", Meta::None)];
    let pad = [("bounds", six.clone()), ("padding_mode", Meta::Int(0))];
    let rows: [(&str, Given); 4] = [
        ("Crop", [vec![("bounds", six)], select.to_vec()].concat()),
        ("Pad", [pad.to_vec(), select.to_vec()].concat()),
        (
            "SelectMiddleSlice",
            vec![("include", texts(&["input", "target"]))],
        ),
        (
            "_EnsureMinimumSpatialSize",
            vec![("min_size", ints(&[16, 1, 1]))],
        ),
    ];
    let inputs: [(&str, &[usize], DType); 2] =
        [("input", &IMAGE, F32), ("target", &[1, 1, 24, 20, 3], F32)];
    for (name, options) in rows {
        let e = plan(name, &options, &inputs, &["input", "target"]);
        let e = e
            .err()
            .unwrap_or_else(|| panic!("{name} skips it in silence"));
        assert!(matches!(e, Error::Unsupported(_)), "{name}: {e}");
        assert!(
            e.to_string().contains("moves images on one grid"),
            "{name}: {e}"
        );
    }
    let small = [("min_size", ints(&[1, 1, 1]))];
    let p = plan(
        "_EnsureMinimumSpatialSize",
        &small,
        &inputs,
        &["input", "target"],
    )
    .unwrap();
    assert_eq!(outputs(&p), ["input"]);
}

#[test]
fn a_mean_or_median_fill_is_refused_by_name() {
    let select = [("include", Meta::None), ("exclude", Meta::None)];
    for mode in ["mean", "median"] {
        for dtype in [F32, DType::I16] {
            let own = vec![
                ("bounds", ints(&[1, 0, 1, 0, 0, 0])),
                ("padding_mode", Meta::Str(mode.into())),
            ];
            let options = [own, select.to_vec()].concat();
            let e = plan("Pad", &options, &[("input", &IMAGE, dtype)], &["input"]);
            let e = e.expect_err("a fill of NaN is no mean");
            assert!(matches!(e, Error::Unsupported(_)), "{e}");
            assert!(e.to_string().contains("fill has no device body"), "{e}");
        }
    }
}

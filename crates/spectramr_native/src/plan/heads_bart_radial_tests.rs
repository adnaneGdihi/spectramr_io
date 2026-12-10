//! The `bart_kspace_radial` source's recon is its heads: `NufftAdjointRecon` (readout-major,
//! golden angle), `B0FromEcho`, then `CoilCombineTransform` (`rss_image` per echo). Against the
//! adjoint alone: `input`/`target` are the coil RSS of each echo and `b0_map` the owner's formula;
//! the handed metadata leaves the item and the keys follow the owner's order. Planted: a double
//! plan is refused naming the adjoint; with `delta_te` None no `b0_map` is served.

use super::super::datasets::bart_radial::tests::{DIMS, MAP, entry, options, pair};
use super::super::datasets::bart_radial::{LAYOUT_KEY, REPETITION, SIZE_KEY, SLICE};
use super::super::datasets::family::Missing;
use super::super::datasets::item::Item;
use super::super::datasets::sources::{head, parse_with_heads};
use super::super::sample::subject::Meta;
use super::heads::Heads;
use num_complex::Complex;

const DELTA_TE: f64 = 0.00246;

fn opts(precision: &str, delta_te: Meta) -> Vec<(String, Meta)> {
    let mut o = options(&MAP);
    o[1].1 = Meta::Str(precision.into());
    o.push((
        "head.NufftAdjointRecon.density_compensation".into(),
        Meta::Str("radial".into()),
    ));
    o.push(("head.B0FromEcho.delta_te".into(), delta_te));
    o
}

/// The item of block `(1, 1)` with the heads `keep` of the row applied.
fn run(tag: &str, o: &[(String, Meta)], keep: usize) -> Item {
    let path = pair(tag, &DIMS);
    let (family, mut given) = parse_with_heads("bart_kspace_radial", o).unwrap();
    given.truncate(keep);
    let heads = Heads::build("bart_kspace_radial", &given).unwrap();
    let e = entry(&path, &[(SLICE, 1), (REPETITION, 1)]);
    let key = Err(Missing::Scope);
    let mut item = family.item(0, &e, &key).unwrap();
    heads.apply(&mut item, &key).unwrap();
    item
}

#[test]
fn the_row_mounts_the_adjoint_the_b0_then_the_coil_rss() {
    let names: Vec<&str> = head("bart_kspace_radial")
        .unwrap()
        .iter()
        .map(|h| h.stage)
        .collect();
    assert_eq!(
        names,
        ["NufftAdjointRecon", "B0FromEcho", "CoilCombineTransform"]
    );
}

#[test]
fn the_chain_serves_the_coil_rss_per_echo_and_the_owners_b0() {
    let o = opts("single", Meta::Float(DELTA_TE));
    let full = run("heads_chain", &o, 3);
    assert_eq!(full.order, ["input", "target", "kspace", "b0_map"]);
    assert!(!full.subject.contains(SIZE_KEY) && !full.subject.contains(LAYOUT_KEY));
    let adj = run("heads_adjoint", &o, 1);
    let z = adj.subject.image("input").unwrap().data();
    assert_eq!(z.shape(), &[4, 4, 4, 1]);
    let z = z.view::<Complex<f32>>().unwrap();
    let (coils, echoes, hw) = (2, 2, 16);
    for key in ["input", "target"] {
        let got = full.subject.image(key).unwrap().data();
        assert_eq!(got.shape(), &[2, 4, 4, 1]);
        let got = got.view::<f32>().unwrap();
        for e in 0..echoes {
            for p in 0..hw {
                let s: f32 = (0..coils)
                    .map(|c| z[(c * echoes + e) * hw + p].norm_sqr())
                    .sum();
                assert!((got[e * hw + p] - s.sqrt()).abs() <= 1e-5 * s.sqrt().max(1.0));
            }
        }
    }
    let b0 = full.subject.image("b0_map").unwrap().data();
    assert_eq!(b0.shape(), &[1, 4, 4, 1]);
    let b0 = b0.view::<f32>().unwrap();
    for p in 0..hw {
        let cross: Complex<f32> = (0..coils)
            .map(|c| z[(c * echoes + 1) * hw + p] * z[c * echoes * hw + p].conj())
            .sum();
        let want = cross.arg() / (2.0 * std::f32::consts::PI * DELTA_TE as f32);
        assert!((b0[p] - want).abs() <= 1e-4 * want.abs().max(1.0), "{p}");
    }
}

#[test]
fn without_delta_te_no_b0_map_is_served() {
    let item = run("heads_no_b0", &opts("single", Meta::None), 3);
    assert_eq!(item.order, ["input", "target", "kspace"]);
    assert!(!item.subject.contains("b0_map"));
}

#[test]
fn a_double_precision_plan_is_refused_naming_the_adjoint() {
    let (_, given) = parse_with_heads("bart_kspace_radial", &opts("double", Meta::None)).unwrap();
    let e = Heads::build("bart_kspace_radial", &given)
        .err()
        .unwrap()
        .to_string();
    assert!(
        e.contains("dataset \"bart_kspace_radial\" head stage \"NufftAdjointRecon\"")
            && e.contains("precision 'double'"),
        "{e}"
    );
}

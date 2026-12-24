//! Every refusal names the method and what was wrong; the metadata table is consistent.

use super::super::algo::{Algorithm, Takes};
use super::super::check::{Seen, hard, quality, sampling, solver};
use super::super::meta::{
    ArraySpec, Dim, Domain, IMAGE, Input, Limit, Look, OnFail, OutputSpec, QualityReq, SolverMeta,
};
use super::super::methods::solvers;
use super::super::params::{Default, Must, Params};
use super::super::reg::{Pair, l2, wavelet};
use super::super::space::{C32, Lead};
use super::Problem;
use crate::core::meta::Meta;
use crate::sample::args::Ty;

/// Per-item masks of one frame, no weights and no maps.
fn seen(mask: &[f32], plane: (usize, usize), coils: usize) -> Seen<'_> {
    Seen {
        mask,
        weights: None,
        lead: Lead {
            items: mask.len() / (plane.0 * plane.1),
            frames: 1,
        },
        plane,
        coils,
        maps: None,
        arrays: &[],
    }
}

fn refusal(name: &str, change: impl Fn(&mut super::Shape), opts: &[(&str, Meta)]) -> String {
    let mut s = Problem::new((2, 3, 1), (16, 16)).shape();
    change(&mut s);
    let opts: Vec<_> = opts
        .iter()
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect();
    let e = hard(solver(name).unwrap(), &s, &opts).expect_err("must refuse");
    let text = e.to_string();
    assert!(text.contains(name), "{text}");
    text
}

#[test]
fn a_missing_requirement_is_named() {
    let per_image = |m: &&SolverMeta| {
        let sense = m.operator == "sense_cartesian" || !m.takes(Input::Maps);
        m.input_domain == Domain::Kspace && m.coupled.is_empty() && sense
    };
    for m in solvers().filter(per_image) {
        if m.required.contains(&Input::Maps) {
            let t = refusal(m.name, |s| s.maps = false, &[]);
            assert!(t.contains("maps") && t.contains('3'), "{t}");
        }
        // A signal measured in full has no mask, and neither does slice_grappa's plane.
        if m.required.contains(&Input::Mask) {
            assert!(refusal(m.name, |s| s.inputs.clear(), &[]).contains("mask"));
        }
        let odd = Lead {
            items: 3,
            frames: 1,
        };
        assert!(refusal(m.name, |s| s.mask = odd, &[]).contains("mask"));
        assert!(refusal(m.name, |s| s.coils.grid.h = 0, &[]).contains("empty"));
    }
    let t = refusal("l1_image", |s| s.inputs.push(Input::ReferenceImage), &[]);
    assert!(t.contains("does not read x_ref"), "{t}");
    // One coil needs no maps.
    let mut p = Problem::new((1, 1, 1), (16, 16));
    p.maps.clear();
    let mut s = p.shape();
    s.maps = false;
    hard(solver("cg_sense").unwrap(), &s, &[]).unwrap();
}

/// A declared shape has the declared number of dims.
#[test]
fn the_shapes_of_a_methods_arrays_match_their_ranks() {
    let mut seen = 0;
    for m in solvers() {
        for a in m.arrays.iter().filter(|a| !a.shape.is_empty()) {
            let want = a.wanted(&vec![5; m.coupled.len()], (16, 12));
            assert_eq!(want.len(), a.rank, "{} {}", m.name, a.name);
            seen += 1;
        }
    }
    assert!(seen >= 7, "{seen}");
}

#[test]
fn a_bad_option_is_named() {
    let t = refusal("cg_sense", |_| (), &[("iters", Meta::Int(3))]);
    assert!(t.contains("iters") && t.contains("max_iter"), "{t}");
    for (name, k, v) in [
        ("cg_sense", "mu", Meta::Float(-1.0)),
        ("cg_sense", "mu", Meta::Float(f64::NAN)),
        ("cg_sense", "tol", Meta::Float(1e-9)),
        ("cg_sense", "max_iter", Meta::Int(0)),
        ("l1_image", "lipschitz", Meta::Float(0.0)),
        ("cg_sense", "max_iter", Meta::Float(3.5)),
        ("cg_sense", "check_every", Meta::Int(0)),
        ("cg_sense", "lambda_scale", Meta::Str("peak".into())),
        ("l1_wavelet", "wavelet", Meta::Str("db3".into())),
        ("l1_wavelet", "restart", Meta::Int(1)),
    ] {
        let mut opts = vec![(k, v)];
        if name.starts_with("l1") {
            opts.push(("lam", Meta::Float(0.1)));
        }
        let t = refusal(name, |_| (), &opts);
        assert!(t.contains(&format!("{k} must be")), "{t}");
    }
    let t = refusal("l1_image", |_| (), &[]);
    assert!(t.contains("lam is required"), "{t}");
    let lam = [("lam".to_string(), Meta::Float(0.01))];
    let mut s = Problem::new((1, 3, 1), (16, 20)).shape();
    let e = hard(solver("l1_wavelet").unwrap(), &s, &lam).unwrap_err();
    assert!(
        e.to_string().contains("16x20, which admits at most 2"),
        "{e}"
    );
    s.coils.sets = 2;
    let e = hard(solver("l1_image").unwrap(), &s, &lam).unwrap_err();
    assert!(e.to_string().contains("map set"), "{e}");
    assert!(solver("cg").err().unwrap().to_string().contains("cg_sense"));
}

#[test]
fn a_mask_is_binary_and_a_nan_is_refused() {
    let m = solver("cg_sense").unwrap();
    assert!(sampling(m, &[0.0, 1.0], Some(&[0.0, 2.5]), 1).is_ok());
    for (mask, w) in [
        ([0.5, 1.0], None),
        ([0.0, 1.0], Some([-1.0f32, 1.0])),
        ([f32::NAN, 1.0], None),
    ] {
        assert!(sampling(m, &mask, w.as_ref().map(|w| &w[..]), 1).is_err());
    }
    for bad in [f32::NAN, f32::INFINITY] {
        let mut p = Problem::new((2, 2, 1), (16, 16));
        p.y[700] = C32::new(0.0, bad);
        assert!(
            p.solve("cg_sense", &[], 1)
                .unwrap_err()
                .to_string()
                .contains("kspace")
        );
        let mut p = Problem::new((2, 2, 1), (16, 16));
        p.maps[700] = C32::new(bad, 0.0);
        assert!(
            p.solve("cg_sense", &[], 1)
                .unwrap_err()
                .to_string()
                .contains("maps")
        );
    }
}

/// The side lobe of every second line is as high as the peak; a fully sampled grid has none.
#[test]
fn a_coherent_mask_is_measured_and_refused_when_strict() {
    let m = solver("l1_wavelet").unwrap();
    let p = Params::resolve(m.name, m.specs(), &[("lam".into(), Meta::Float(0.1))]).unwrap();
    let look = |mask: &[f32], strict| quality(m, &seen(mask, (32, 32), 4), &p, strict);
    let every = |r: usize, down: bool| -> Vec<f32> {
        (0..1024)
            .map(|e| if down { e / 32 } else { e % 32 })
            .map(|k| f32::from(u8::from(k % r == 0)))
            .collect()
    };
    for down in [false, true] {
        let q = look(&every(2, down), false).unwrap()[0];
        assert!((q.value - 1.0).abs() < 1e-6 && !q.ok());
    }
    let e = look(&every(2, false), true).unwrap_err().to_string();
    assert!(e.contains("l1_wavelet") && e.contains("incoherence"), "{e}");
    let full = look(&every(1, false), true).unwrap()[0];
    assert!(full.value < 1e-6 && full.ok());
    assert!(look(&[0.0; 1024], false).unwrap()[0].value == 1.0);
    // The worst plane of a batch is the one reported.
    let both = [every(1, false), every(2, false)].concat();
    assert!(!look(&both, false).unwrap()[0].ok());
}

/// A requirement that says `Raise` raises without `strict`, and `AtLeast` fails from below.
#[test]
fn a_raising_requirement_raises_on_its_own_side() {
    let count = |l: &Look| f64::from(l.mask.iter().sum::<f32>());
    for (on_fail, raises) in [(OnFail::Warn, false), (OnFail::Raise, true)] {
        let q: &'static [QualityReq] = Box::leak(Box::new([QualityReq {
            on_fail,
            ..QualityReq::new("samples", Limit::AtLeast(3.0), count)
        }]));
        let m = SolverMeta {
            quality: q,
            ..row_of("zero_filled")
        };
        let p = Params::resolve(m.name, m.specs(), &[]).unwrap();
        let look = |mask: &[f32]| quality(&m, &seen(mask, (2, 2), 1), &p, false);
        assert!(look(&[1.0, 1.0, 1.0, 0.0]).unwrap()[0].ok());
        assert_eq!(look(&[1.0, 1.0, 0.0, 0.0]).is_err(), raises);
    }
}

fn row_of(name: &str) -> SolverMeta {
    let m = solver(name).unwrap();
    SolverMeta { ..*m }
}

/// `methods!` turns a false `composes` into a compile error; this is what it is false for.
#[test]
fn an_algorithm_refuses_a_regulariser_it_cannot_take() {
    let differences = Pair {
        g: "l21",
        transform: "finite_differences",
        exact_prox: false,
        quadratic: false,
    };
    let row = |takes, r: Pair| SolverMeta {
        algorithm: Algorithm { name: "a", takes },
        regularisers: Box::leak(Box::new([r])),
        ..row_of("l1_wavelet")
    };
    for (takes, r, fits) in [
        (Takes::ExactProx, wavelet::PAIR, true),
        (Takes::ExactProx, differences, false),
        (Takes::AnyPair, differences, true),
        (Takes::Quadratic, l2::PAIR, true),
        (Takes::Quadratic, wavelet::PAIR, false),
        (Takes::Nothing, l2::PAIR, false),
        (Takes::Maps, l2::PAIR, false),
    ] {
        assert_eq!(row(takes, r).composes(), fits, "{takes:?} {r:?}");
    }
    assert!(solvers().all(SolverMeta::composes));
}

/// A row that solves echo and flip angle together, reads a basis and returns real maps.
#[test]
fn a_row_shapes_its_outputs_and_holds_its_axes_and_arrays() {
    let basis = ArraySpec::complex("basis", 2, "The temporal basis.");
    let real = |name, dims| OutputSpec {
        name,
        real: true,
        unit: "ms",
        dims,
    };
    let m = SolverMeta {
        coupled: &["echo", "flip_angle"],
        arrays: Box::leak(Box::new([basis])),
        outputs: Box::leak(Box::new([
            IMAGE,
            real("t2", &[Dim::Plane]),
            real(
                "c",
                &[Dim::Of("basis", 1), Dim::Count("max_iter"), Dim::Coils],
            ),
        ])),
        ..row_of("cg_sense")
    };
    let mut s = Problem::new((1, 3, 2), (4, 6)).shape();
    s.coils.grid.frames = 10;
    (s.axes, s.mask.frames) = (vec![5, 2], 10);
    s.arrays = vec![("basis".into(), vec![10, 4])];
    let p = hard(&m, &s, &[("max_iter".into(), Meta::Int(7))]).unwrap();
    let dims = m.output_dims(&s, &p).unwrap();
    assert_eq!(dims, [vec![5, 2, 2, 4, 6], vec![4, 6], vec![4, 7, 3]]);
    let refused = |change: &dyn Fn(&mut super::Shape)| {
        let mut bad = s.clone();
        change(&mut bad);
        hard(&m, &bad, &[]).unwrap_err().to_string()
    };
    assert!(refused(&|s| s.axes = vec![10]).contains("flip_angle"));
    assert!(refused(&|s| s.axes = vec![5, 3]).contains("[5, 3]"));
    assert!(refused(&|s| s.arrays.clear()).contains("requires the array basis"));
    assert!(refused(&|s| s.arrays[0].1 = vec![40]).contains("must have 2 dims"));
    assert!(refused(&|s| s.arrays.push(("te".into(), vec![5]))).contains("does not read"));
}

#[test]
fn every_row_is_complete_and_its_defaults_pass_its_own_check() {
    let mut names: Vec<&str> = solvers().map(|m| m.name).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), solvers().count(), "a name twice");
    for m in solvers() {
        let defaults: Vec<(String, Meta)> = m
            .specs()
            .map(|s| match s.default {
                Default::Required => {
                    let v = match s.must {
                        // A required choice has no number to give: its first one.
                        Must::OneOf(names) => Meta::Str(names[0].into()),
                        _ if matches!(s.ty, Ty::Int) => Meta::Int(8),
                        _ if matches!(s.ty, Ty::Bool) => Meta::Bool(true),
                        _ => Meta::Float(0.01),
                    };
                    (s.name.to_string(), v)
                }
                v => (s.name.to_string(), v.meta()),
            })
            .collect();
        let p = Params::resolve(m.name, m.specs(), &defaults).unwrap();
        assert_eq!(p.iter().count(), defaults.len());
        let text = |s: &str| !s.trim().is_empty();
        let SolverMeta { doc, citation, .. } = m;
        assert!(text(doc) && text(citation), "{}", m.name);
        assert!(
            !m.required.iter().any(|i| m.optional.contains(i)),
            "{}",
            m.name
        );
        assert!((1..=3).contains(&m.tier));
        assert!(!m.outputs.is_empty() && !m.workflows.is_empty());
    }
}

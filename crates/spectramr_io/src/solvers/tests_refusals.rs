//! Every refusal names the method and what was wrong; the metadata table is consistent.

use super::super::check::{hard, quality, sampling, solver};
use super::super::meta::{Input, SolverMeta};
use super::super::methods::SOLVERS;
use super::super::params::{Default, Params};
use super::super::space::{C32, Lead};
use super::Problem;
use crate::core::meta::Meta;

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
    for m in SOLVERS {
        let t = refusal(m.name, |s| s.maps = false, &[]);
        assert!(t.contains("maps") && t.contains('3'), "{t}");
        assert!(refusal(m.name, |s| s.inputs.clear(), &[]).contains("mask"));
        let odd = Lead {
            items: 3,
            frames: 1,
        };
        assert!(refusal(m.name, |s| s.mask = odd, &[]).contains("mask"));
        assert!(refusal(m.name, |s| s.coils.grid.h = 0, &[]).contains("empty"));
        assert!(refusal(m.name, |s| s.inputs.push(Input::Basis), &[]).contains("basis"));
    }
    // One coil needs no maps.
    let mut p = Problem::new((1, 1, 1), (16, 16));
    p.maps.clear();
    let mut s = p.shape();
    s.maps = false;
    hard(solver("cg_sense").unwrap(), &s, &[]).unwrap();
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
    assert!(sampling(m, &[0.0, 1.0], Some(&[0.0, 2.5])).is_ok());
    for (mask, w) in [
        ([0.5, 1.0], None),
        ([0.0, 1.0], Some([-1.0f32, 1.0])),
        ([f32::NAN, 1.0], None),
    ] {
        assert!(sampling(m, &mask, w.as_ref().map(|w| &w[..])).is_err());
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
    let plane = (32, 32);
    let every = |r: usize| -> Vec<f32> {
        (0..1024)
            .map(|e| f32::from(u8::from(e % 32 % r == 0)))
            .collect()
    };
    let q = quality(m, &every(2), plane, false).unwrap()[0];
    assert!((q.value - 1.0).abs() < 1e-6 && !q.ok());
    let e = quality(m, &every(2), plane, true).unwrap_err().to_string();
    assert!(e.contains("l1_wavelet") && e.contains("incoherence"), "{e}");
    let full = quality(m, &every(1), plane, true).unwrap()[0];
    assert!(full.value < 1e-6 && full.ok());
    assert!(quality(m, &[0.0; 1024], plane, false).unwrap()[0].value == 1.0);
}

#[test]
fn every_row_is_complete_and_its_defaults_pass_its_own_check() {
    let mut names: Vec<&str> = SOLVERS.iter().map(|m| m.name).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), SOLVERS.len(), "a name twice");
    for m in SOLVERS {
        let defaults: Vec<(String, Meta)> = m
            .specs()
            .map(|s| match s.default {
                Default::Required => (s.name.to_string(), Meta::Float(0.01)),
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
    }
}

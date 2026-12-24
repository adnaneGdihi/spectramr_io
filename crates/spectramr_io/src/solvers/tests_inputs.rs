//! `A^H y` in place of k-space, what the quality checks see, and arrays given per item.

use super::super::check::{Seen, hard, quality, solver};
use super::super::meta::{ArraySpec, Dim, Input, MapView, OutputSpec, SolverMeta};
use super::super::methods::{STATS, Stat};
use super::super::ops::{Operator, sense::Sense};
use super::super::params::Params;
use super::super::run_cpu::solve;
use super::super::space::{C32, Given, Lead, Space};
use super::super::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use super::{ONE, Problem, off};
use crate::core::meta::Meta;

/// `A^H y` of a problem, by its own operator.
fn adjoint(p: &Problem) -> Vec<C32> {
    let s = CpuSpace::new(p.c.grid.items, 1);
    let mask = (CpuWeights::In(&p.mask), p.lead);
    let mut a = Sense::new(&s, p.c, Some(CpuVector::In(&p.maps)), mask).unwrap();
    let mut b = s.vector(a.image_len()).unwrap();
    a.rhs(&s, &CpuVector::In(&p.y), &mut b).unwrap();
    b.get().to_vec()
}

#[test]
fn the_adjoint_stands_in_for_kspace_up_to_the_constant_of_the_objective() {
    let p = Problem::new((2, 3, 1), (16, 16));
    let b = adjoint(&p);
    for name in ["cg_sense", "l1_wavelet", "l1_image"] {
        let mut opts = vec![("tol", Meta::Float(0.0)), ("max_iter", Meta::Int(20))];
        if name != "cg_sense" {
            opts.push(("lam", Meta::Float(0.02)));
        }
        if name == "l1_wavelet" {
            opts.push(("levels", Meta::Int(1)));
        }
        let (want, whole) = p.solve(name, &opts, 1).unwrap();
        let mut shape = p.shape();
        shape.inputs.push(Input::Adjoint);
        let opts: Vec<_> = (opts.into_iter())
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        let q = hard(solver(name).unwrap(), &shape, &opts).unwrap();
        let mut a = p.slices();
        a.y = Given::Adjoint(&b);
        let mut x = vec![C32::default(); want.len()];
        let r = solve(name, &shape, &q, &a, vec![&mut x], 1).unwrap();
        assert_eq!(x, want, "{name}");
        for i in 0..2 {
            let at = |r: &[f64], k: Stat| r[k as usize * r.len() / STATS.len() + i];
            assert!(at(&r, Stat::DataResidual).is_nan());
            // ||M y||^2 / 2, the constant left out.
            let n = p.c.data();
            let own = p.y[i * n..(i + 1) * n].iter().enumerate();
            let constant: f64 = own
                .filter(|(k, _)| p.mask[k % 256] != 0.0)
                .map(|(_, z)| 0.5 * super::wide(z).norm_sqr())
                .sum();
            let gap = at(&whole, Stat::Objective) - at(&r, Stat::Objective);
            assert!(
                (gap - constant).abs() < 1e-5 * constant,
                "{name}: {gap} {constant}"
            );
        }
        assert!(off(&x, &b) > 0.01, "{name} did nothing");
    }
}

#[test]
fn a_method_that_needs_kspace_refuses_the_adjoint() {
    let p = Problem::new((1, 3, 1), (16, 16));
    let mut shape = p.shape();
    shape.inputs.push(Input::Adjoint);
    let e = hard(solver("zero_filled").unwrap(), &shape, &[]).unwrap_err();
    assert!(e.to_string().contains("does not read adjoint"), "{e}");
    let b = Given::Adjoint(1).kspace().unwrap_err();
    assert!(b.to_string().contains("k-space"), "{b}");
}

fn every(r: usize, from: usize, (h, w): (usize, usize)) -> Vec<f32> {
    (0..h * w)
        .map(|e| f32::from(u8::from((e % w) % r == from)))
        .collect()
}

fn seen(mask: &[f32], lead: Lead, coils: usize) -> Seen<'_> {
    Seen {
        mask,
        weights: None,
        lead,
        plane: (32, 32),
        coils,
        maps: None,
        arrays: &[],
    }
}

fn row(name: &str) -> (&'static SolverMeta, Params) {
    let m = solver(name).unwrap();
    let lam = [("lam".to_string(), Meta::Float(0.1))];
    let given = if name.starts_with("l1") {
        &lam[..]
    } else {
        &[]
    };
    (m, Params::resolve(m.name, m.specs(), given).unwrap())
}

/// Weights that keep every fourth line make a full mask as coherent as that pattern.
#[test]
fn a_quality_check_sees_the_weights() {
    let (m, p) = row("l1_image");
    let (full, keep) = (vec![1.0; 1024], every(4, 0, (32, 32)));
    let mut s = seen(&full, ONE, 4);
    assert!(quality(m, &s, &p, true).unwrap()[0].ok());
    s.weights = Some(&keep);
    let e = quality(m, &s, &p, true).unwrap_err().to_string();
    assert!(e.contains("incoherence"), "{e}");
}

/// Frames that repeat one pattern are as coherent as it, and so is a lattice sheared over the
/// frames, though every sample position is then covered; frames drawn apart are not.
#[test]
fn incoherence_is_measured_over_the_frames_together() {
    let (m, p) = row("l1_image");
    let measure = |frames: Vec<Vec<f32>>| {
        let lead = Lead {
            items: 1,
            frames: frames.len(),
        };
        quality(m, &seen(&frames.concat(), lead, 4), &p, false).unwrap()[0].value
    };
    let uniform = |k| every(4, k, (32, 32));
    assert!(measure(vec![uniform(0); 8]) > 0.99);
    assert!(measure((0..8).map(|k| uniform(k % 4)).collect()) > 0.99);
    let random = |seed| -> Vec<f32> {
        let line = super::draw(seed, 32);
        (0..1024)
            .map(|e| f32::from(u8::from(line[e % 32].re > 0.6)))
            .collect()
    };
    let one = measure(vec![random(3)]);
    let apart = measure((3..11).map(random).collect());
    assert!(
        apart < 0.55 && apart < one,
        "{apart} over 8 frames, {one} in one"
    );
}

/// Two coils whose maps at the two aliased pixels have the correlation `rho`: `g = (1 - rho^2)^-1/2`.
#[test]
fn the_g_factor_is_its_closed_form_and_one_coil_cannot_unfold() {
    let (m, p) = row("cg_sense");
    let two = every(2, 0, (32, 32));
    for rho in [0.0f32, 0.6, 0.99] {
        let far = (1.0 - rho * rho).sqrt();
        let coil = |near: f32, off: f32| {
            (0..1024).map(move |e| C32::new(if e % 32 < 16 { near } else { off }, 0.0))
        };
        let maps: Vec<C32> = coil(1.0, rho).chain(coil(0.0, far)).collect();
        let mut s = seen(&two, ONE, 2);
        let view = MapView {
            data: &maps,
            frames: 1,
            sets: 1,
            plane: (32, 32),
        };
        s.maps = Some((view, 1));
        let got = quality(m, &s, &p, false).unwrap()[0];
        let want = 1.0 / f64::from(far);
        assert_eq!(got.name, "g_factor_p95");
        assert!(
            (got.value - want).abs() < 1e-3 * want,
            "{} {want}",
            got.value
        );
        assert_eq!(quality(m, &s, &p, true).is_err(), want > 4.0);
    }
    let eight = every(8, 0, (32, 32));
    let one = seen(&eight, ONE, 1);
    assert_eq!(quality(m, &one, &p, false).unwrap()[0].value, f64::INFINITY);
    assert!(quality(m, &one, &p, true).is_err());
    // Full sampling amplifies nothing; a mask without lines says nothing.
    let full = vec![1.0; 1024];
    assert_eq!(
        quality(m, &seen(&full, ONE, 1), &p, true).unwrap()[0].value,
        1.0
    );
    let dots: Vec<f32> = (0..1024).map(|e| f32::from(u8::from(e % 3 == 0))).collect();
    let q = quality(m, &seen(&dots, ONE, 1), &p, true).unwrap()[0];
    assert!(q.value.is_nan() && q.ok());
}

/// A field map per slice, shared, or for the wrong number of slices.
#[test]
fn an_array_is_given_per_item_or_for_all() {
    let m = SolverMeta {
        arrays: Box::leak(Box::new([
            ArraySpec::real("b0", 2, "The field map.")
                .in_unit("Hz")
                .per_item(),
            ArraySpec::real("te", 1, "Echo times.")
                .in_unit("ms")
                .optional(),
        ])),
        outputs: Box::leak(Box::new([OutputSpec {
            name: "shift",
            real: true,
            unit: "mm",
            dims: &[Dim::Of("b0", 1)],
        }])),
        ..*solver("cg_sense").unwrap()
    };
    let mut s = Problem::new((6, 3, 1), (16, 20)).shape();
    for items in [1, 6] {
        s.arrays = vec![("b0".into(), vec![items, 16, 20])];
        let p = hard(&m, &s, &[]).unwrap();
        assert_eq!(m.output_dims(&s, &p).unwrap(), [vec![20]]);
    }
    for (dims, why) in [(vec![2, 16, 20], "for 2 items"), (vec![16, 20], "2 dims")] {
        s.arrays = vec![("b0".into(), dims)];
        let e = hard(&m, &s, &[]).unwrap_err().to_string();
        assert!(e.contains(why), "{e}");
    }
    s.arrays.clear();
    let e = hard(&m, &s, &[]).unwrap_err().to_string();
    assert!(e.contains("requires the array b0"), "{e}");
}

//! The `equispaced` pattern of both loader masks on zero-padded k-space: M4Raw stores 195 of 256
//! phase-encode lines, 30..225.

use super::super::super::masks::generator::generate;
use super::super::super::masks::loader::{Pattern, plane};
use super::super::super::masks::rep::{Mode, lattice_1d};
use super::super::super::masks::rep_draw::{Draw, Pattern as RepPattern};
use super::super::super::rng::Stream;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::super::stage::Stage;
use super::super::testkit::ctx;
use super::loader_mask::LoaderMask;
use super::physics_mask::PhysicsMasking;
use std::ops::Range;
use std::sync::Arc;

const EYE: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];
const LINES: usize = 256;
const ACQUIRED: Range<usize> = 30..225;

/// `(2C, n1, n2, D)` k-space non-zero on `lines` of the line axis only.
fn kspace(rows: bool, lines: impl Fn(usize) -> bool) -> (Vec<f32>, [usize; 4]) {
    let sh = if rows {
        [4, LINES, 6, 2]
    } else {
        [4, 6, LINES, 2]
    };
    let v = (0..sh.iter().product())
        .map(|k| {
            let (i, j) = ((k / (sh[2] * sh[3])) % sh[1], (k / sh[3]) % sh[2]);
            if lines(if rows { i } else { j }) {
                1.0 + (k % 7) as f32
            } else {
                0.0
            }
        })
        .collect();
    (v, sh)
}

fn stage(r: f64, cf: f64, rows: bool) -> PhysicsMasking {
    PhysicsMasking {
        mask: Arc::new(LoaderMask::new(r, cf, rows, Pattern::Equispaced, 0)),
    }
}

/// The sampled lines and the realised acceleration, or the refusal.
fn sampled(st: &PhysicsMasking, v: Vec<f32>, sh: [usize; 4]) -> Result<(Vec<bool>, f32), String> {
    let img = Image::held(
        Array::owned(&sh, v).unwrap(),
        EYE,
        Kind::Scalar,
        Domain::Image,
    )
    .unwrap();
    let mut s = Subject::new(vec![("kspace".into(), Entry::Image(img))]).unwrap();
    st.apply(&mut s, &mut ctx(true, 1))
        .map_err(|e| e.to_string())?;
    let m = s
        .image("mask")
        .unwrap()
        .data()
        .view::<f32>()
        .unwrap()
        .to_vec();
    let mut lines = vec![None; LINES];
    for (k, &v) in m.iter().enumerate() {
        let (i, j) = ((k / (sh[2] * sh[3])) % sh[1], (k / sh[3]) % sh[2]);
        let l = if st.mask.rows { i } else { j };
        assert_eq!(*lines[l].get_or_insert(v), v, "line {l} is not constant");
    }
    let x = s.image("input").unwrap().data();
    let y = s.image("target").unwrap().data();
    for (k, (&a, &b)) in x
        .view::<f32>()
        .unwrap()
        .iter()
        .zip(y.view::<f32>().unwrap())
        .enumerate()
    {
        assert_eq!(a, b * m[k % m.len()]);
    }
    let Some(Entry::Array { data, .. }) = s.get("realised_acceleration") else {
        panic!("no realised_acceleration")
    };
    let realised = data.view::<f32>().unwrap()[0];
    Ok((
        lines.into_iter().map(|v| v == Some(1.0)).collect(),
        realised,
    ))
}

#[test]
fn every_rth_acquired_line_and_the_whole_band_are_sampled_and_nothing_else() {
    let band = 116..140; // int(256 * 0.094) = 24 lines around 128
    for rows in [true, false] {
        for r in [1usize, 2, 3, 4] {
            let (v, sh) = kspace(rows, |l| ACQUIRED.contains(&l));
            let (on, realised) = sampled(&stage(r as f64, 0.094, rows), v, sh).unwrap();
            for (l, &hit) in on.iter().enumerate() {
                let want = ACQUIRED.contains(&l) && (band.contains(&l) || l % r == 0);
                assert_eq!(hit, want, "rows {rows} R {r} line {l}");
            }
            // The spacing itself, not only the rule: R on each side, one phase through the band.
            let outer: Vec<usize> = (0..LINES).filter(|l| on[*l] && !band.contains(l)).collect();
            for p in outer.windows(2) {
                let across = p[0] < band.start && p[1] >= band.end;
                assert!(
                    if across {
                        (p[1] - p[0]) % r == 0
                    } else {
                        p[1] - p[0] == r
                    },
                    "R {r}: {p:?}"
                );
            }
            let kept = on.iter().filter(|&&v| v).count();
            assert_eq!(realised, (195.0 / kept as f64) as f32);
        }
    }
}

#[test]
fn items_of_one_shape_keep_their_own_window() {
    let st = stage(2.0, 0.094, false);
    for window in [30..225, 29..227, 0..256, 30..225] {
        let (v, sh) = kspace(false, |l| window.contains(&l));
        let (on, _) = sampled(&st, v, sh).unwrap();
        let first = on.iter().position(|&v| v).unwrap();
        let last = on.iter().rposition(|&v| v).unwrap();
        assert_eq!(first, window.start.next_multiple_of(2));
        assert_eq!(last, (window.end - 1) / 2 * 2);
    }
}

#[test]
fn a_line_with_energy_in_one_coil_or_slice_is_acquired() {
    let (mut v, sh) = kspace(false, |l| (40..220).contains(&l));
    // Coil 1's imaginary part, row 3, line 38 and 39, slice 1 (line 38 is on the lattice).
    let block = sh[1] * sh[2] * sh[3];
    for l in [38, 39] {
        v[3 * block + (3 * sh[2] + l) * sh[3] + 1] = 1e-3;
    }
    let (on, _) = sampled(&stage(2.0, 0.094, false), v, sh).unwrap();
    assert!(on[38] && !on[36] && !on[37]);
}

#[test]
fn an_item_whose_lines_cannot_carry_the_lattice_is_refused() {
    let st = stage(2.0, 0.094, false);
    let refused = |lines: &dyn Fn(usize) -> bool| {
        let (v, sh) = kspace(false, lines);
        sampled(&st, v, sh).unwrap_err()
    };
    assert!(refused(&|_| false).contains("no phase-encode line was acquired"));
    assert!(refused(&|l| l % 3 == 0).contains("already undersampled"));
    assert!(refused(&|l| (130..225).contains(&l)).contains("outside the acquired lines"));
    // A NaN voids its line, as in the owner of the rule.
    let (mut v, sh) = kspace(false, |l| ACQUIRED.contains(&l));
    v[60 * sh[3]] = f32::NAN;
    assert!(sampled(&st, v, sh).unwrap_err().contains("gap"));
    // Lines 0 and 250 lie outside the window and there is no centre block.
    let (v, sh) = kspace(false, |l| ACQUIRED.contains(&l));
    let e = sampled(&stage(250.0, 0.0, false), v, sh).unwrap_err();
    assert!(e.contains("nothing would be sampled"), "{e}");
}

#[test]
fn the_step_must_be_a_whole_number() {
    for r in [2.5, 0.5, 0.0, -2.0, f64::NAN, f64::INFINITY] {
        let e = plane(Pattern::Equispaced, (16, 16), true, 0.25, r, 0).unwrap_err();
        assert!(e.to_string().contains("integer acceleration"), "{r}");
        assert!(Pattern::Uniform.check_acceleration(r).is_ok());
    }
}

/// The lattice is the generator's: both come from one rule, and an even band agrees too.
#[test]
fn on_a_fully_acquired_axis_it_is_the_generators_equispaced_mask() {
    for (n, r) in [(256, 2.0), (256, 3.0), (64, 4.0)] {
        let g = generate("equispaced", n, 6, r, 0.125, &Stream::from_owner_seed(1)).unwrap();
        let (m, shots) = plane(Pattern::Equispaced, (n, 6), true, 0.125, r, 9).unwrap();
        assert_eq!((m, shots), (g, 0));
    }
}

/// `ComplementaryRepMasking`'s `(M1, M2)` lines on the supported `lines`.
fn pair(mode: Mode, r: f64, lines: impl Fn(usize) -> bool) -> Result<(Vec<u8>, Vec<u8>), String> {
    let support: Vec<u8> = (0..LINES).map(|l| u8::from(lines(l))).collect();
    Draw {
        pattern: RepPattern::Equispaced,
        name: "equispaced",
        acceleration: r,
        center_fraction: 0.094,
        mode,
        seed: 3,
        file_id: "scan",
        given: None,
    }
    .lines(&support, 4)
    .map_err(|e| e.to_string())
}

#[test]
fn the_repetition_mask_is_the_same_lattice() {
    for r in [2.0, 3.0] {
        let (v, sh) = kspace(false, |l| ACQUIRED.contains(&l));
        let (want, _) = sampled(&stage(r, 0.094, false), v, sh).unwrap();
        let (m1, same) = pair(Mode::Same, r, |l| ACQUIRED.contains(&l)).unwrap();
        let (_, full) = pair(Mode::FullTarget, r, |l| ACQUIRED.contains(&l)).unwrap();
        let (_, rest) = pair(Mode::Complementary, r, |l| ACQUIRED.contains(&l)).unwrap();
        let outer = |m: &[u8]| {
            ACQUIRED
                .filter(|l| m[*l] == 1 && !(116..140).contains(l))
                .count()
        };
        for l in 0..LINES {
            let off = !ACQUIRED.contains(&l);
            assert_eq!(m1[l] == 1, want[l], "R {r} line {l}");
            assert_eq!(same[l], m1[l] | u8::from(off));
            assert_eq!(full[l], 1);
            let shared = m1[l] == 1 && rest[l] == 1;
            assert_eq!(shared, (116..140).contains(&l), "R {r} line {l}");
        }
        if r > 2.0 {
            assert_eq!(outer(&rest), outer(&m1));
        } else {
            assert_eq!(outer(&rest) + outer(&m1), ACQUIRED.len() - 24);
        }
    }
}

#[test]
fn the_repetition_mask_refuses_what_it_cannot_sample() {
    let refused = |r, f: &dyn Fn(usize) -> bool| pair(Mode::Same, r, f).unwrap_err();
    assert!(refused(2.0, &|_| false).contains("no phase-encode line"));
    assert!(refused(2.0, &|l| l % 2 == 0).contains("gap"));
    assert!(refused(2.0, &|l| l >= 130).contains("outside the acquired lines"));
    assert!(refused(2.5, &|_| true).contains("integer acceleration"));
    let support: Vec<u8> = (0..LINES)
        .map(|l| u8::from(ACQUIRED.contains(&l)))
        .collect();
    let e = lattice_1d(&support, 0.0, 250.0).unwrap_err().to_string();
    assert!(e.contains("nothing would be sampled"), "{e}");
    let p = RepPattern::Equispaced;
    assert!(
        p.check(Mode::Independent, 2.0)
            .unwrap_err()
            .to_string()
            .contains("no second draw")
    );
    assert!(p.check(Mode::Same, 2.5).is_err() && p.check(Mode::Same, 2.0).is_ok());
    assert!(RepPattern::Lines.check(Mode::Independent, 2.5).is_ok());
}

//! The `partial_fourier` repetition mask on M4Raw's acquired lines (30..225 of 256, centre 128).

use super::super::lines::{PARTIAL_FOURIER_SIDE, partial_fourier};
use super::super::rep_draw::{Draw, Pattern};
use super::*;
use std::ops::Range;

const N: usize = 256;
const ACQUIRED: Range<usize> = 30..225;

fn support(lines: Range<usize>) -> Vec<u8> {
    (0..N).map(|l| u8::from(lines.contains(&l))).collect()
}

fn pair(p: Partial, mode: Mode, cf: f64, on: &[u8]) -> Result<(Vec<u8>, Vec<u8>)> {
    Draw {
        pattern: Pattern::Partial(p),
        name: NAME,
        acceleration: 1.0,
        center_fraction: cf,
        mode,
        seed: 3,
        file_id: "scan",
        given: None,
    }
    .lines(on, 4)
}

#[test]
fn the_block_is_the_declared_share_of_the_acquired_lines_on_its_side() {
    for (fraction, side, want) in [
        (0.75, "positive", 79..225), // round(195 * 0.75) = 146 lines
        (0.75, "negative", 30..176),
        (0.625, "positive", 103..225), // 122
        (0.625, "negative", 30..152),
        (0.5, "positive", 127..225), // round half to even: 98, one line more than DC's half
        (0.5, "negative", 30..129),  // at least through DC
    ] {
        let p = Partial::new(fraction, side).unwrap();
        let m1 = p.m1(&support(ACQUIRED), 0.0).unwrap();
        assert_eq!(m1, support(want), "{fraction} {side}");
    }
}

#[test]
fn on_a_fully_acquired_axis_it_is_the_family_mask() {
    for (n, fraction) in [(256, 0.625), (33, 0.5), (64, 0.75), (33, 0.8)] {
        let p = Partial::new(fraction, PARTIAL_FOURIER_SIDE).unwrap();
        let mut plane = vec![0u8; 4 * n];
        // A centre patch of one row or column at most: it lies inside the block.
        partial_fourier(4, n, false, fraction, 0.0, &mut plane).unwrap();
        let m1 = p.m1(&vec![1; n], 0.0).unwrap();
        assert!(plane.chunks(n).all(|row| row == m1), "{n} {fraction}");
    }
}

#[test]
fn the_second_mask_follows_its_mode() {
    let on = support(ACQUIRED);
    let p = Partial::new(0.75, "positive").unwrap();
    let (m1, same) = pair(p, Mode::Same, 0.094, &on).unwrap();
    let (_, full) = pair(p, Mode::FullTarget, 0.094, &on).unwrap();
    let (_, rest) = pair(p, Mode::Complementary, 0.094, &on).unwrap();
    assert_eq!(m1, support(79..225));
    for l in 0..N {
        let off = !ACQUIRED.contains(&l);
        assert_eq!(same[l] == 1, m1[l] == 1 || off);
        assert_eq!(full[l], 1);
        // The left-out side and the 24 centre lines.
        assert_eq!(
            rest[l] == 1,
            l < 79 || (116..140).contains(&l) || off,
            "{l}"
        );
    }
}

#[test]
fn what_cannot_be_sampled_is_refused() {
    for f in [0.49, 1.0, 1.2, 0.0, -0.75, f64::NAN, f64::INFINITY] {
        assert!(Partial::new(f, "positive").is_err(), "{f}");
    }
    let e = Partial::new(0.75, "left").unwrap_err().to_string();
    assert!(e.contains("positive") && e.contains("negative"), "{e}");
    let p = Partial::new(0.625, "positive").unwrap();
    let refused = |cf, lines: &[u8]| p.m1(lines, cf).unwrap_err().to_string();
    // The block starts 25 lines below the centre; 0.25 of 256 lines reaches 32 below it.
    assert!(refused(0.25, &support(ACQUIRED)).contains("whole center_fraction block"));
    assert!(refused(0.0, &support(140..225)).contains("does not hold the centre line"));
    assert!(refused(0.0, &support(0..0)).contains("no phase-encode line"));
    let mut gap = support(ACQUIRED);
    gap[50] = 0;
    assert!(refused(0.0, &gap).contains("already undersampled"));
    let pattern = Pattern::Partial(p);
    let why = |mode, r| pattern.check(mode, r).unwrap_err().to_string();
    assert!(why(Mode::Independent, 1.0).contains("no second draw"));
    assert!(why(Mode::Same, 2.0).contains("acceleration 1"));
    assert!(pattern.check(Mode::Same, 1.0).is_ok());
}

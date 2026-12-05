//! The boundary index rules of scipy (`NI_ExtendLine`), ITK (the B-spline mirror) and numpy
//! (`np.pad`) are one rule under a name map: scipy `reflect` = numpy `symmetric`, scipy `mirror` =
//! numpy `reflect`, scipy `nearest` = numpy `edge`, `wrap` and `constant` keep their names, and
//! ITK's mirror is numpy `reflect`. The oracles below are the loops `conv::boundary::extension`
//! and `interp::sample::mirror` ran before they became calls to `math::pad`.

use super::conv::{ExtendMode, extension};
use super::math::gather::FILL;
use super::math::pad::{PadMode, pad_map};

/// `NI_ExtendLine`'s loops (`ni_support.c`) as `conv::boundary::extension` implemented them.
fn ni_extend_line(n: usize, before: usize, after: usize, mode: ExtendMode) -> Vec<Option<usize>> {
    let total = before + n + after;
    let mut b: Vec<Option<usize>> = vec![None; total];
    for i in 0..n {
        b[before + i] = Some(i);
    }
    let (first, last) = (before as isize, (before + n) as isize);
    let mode = if n == 1 && mode == ExtendMode::Mirror {
        ExtendMode::Nearest
    } else {
        mode
    };
    let (mut sb, mut sa) = (before, after);
    let copy = |b: &mut Vec<Option<usize>>, d: isize, s: isize| b[d as usize] = b[s as usize];
    match mode {
        ExtendMode::Constant(_) => {}
        ExtendMode::Nearest => {
            for d in 0..first {
                copy(&mut b, d, first);
            }
            for d in last..total as isize {
                copy(&mut b, d, last - 1);
            }
        }
        ExtendMode::Wrap => {
            let (mut s, mut d) = (last - 1, first - 1);
            while sb > 0 {
                copy(&mut b, d, s);
                (d, s, sb) = (d - 1, s - 1, sb - 1);
            }
            let (mut s, mut d) = (first, last);
            while sa > 0 {
                copy(&mut b, d, s);
                (d, s, sa) = (d + 1, s + 1, sa - 1);
            }
        }
        ExtendMode::Reflect | ExtendMode::Mirror => {
            let k = if mode == ExtendMode::Reflect { 0 } else { 1 };
            let (mut s, mut d) = (first + k, first - 1);
            while sb > 0 && s < last {
                copy(&mut b, d, s);
                (d, s, sb) = (d - 1, s + 1, sb - 1);
            }
            let mut s = last - 1 - k;
            while sb > 0 {
                copy(&mut b, d, s);
                (d, s, sb) = (d - 1, s - 1, sb - 1);
            }
            let (mut s, mut d) = (last - 1 - k, last);
            while sa > 0 && s >= first {
                copy(&mut b, d, s);
                (d, s, sa) = (d + 1, s - 1, sa - 1);
            }
            let mut s = first + k;
            while sa > 0 {
                copy(&mut b, d, s);
                (d, s, sa) = (d + 1, s + 1, sa - 1);
            }
        }
    }
    b
}

/// ITK's mirror step, repeated, as `interp::sample::mirror` implemented it.
fn itk_mirror(mut i: i64, n: usize) -> usize {
    if n == 1 {
        return 0;
    }
    let end = n as i64 - 1;
    loop {
        if i < 0 {
            i = -i;
        }
        if i > end {
            i = 2 * end - i;
        }
        if (0..=end).contains(&i) {
            return i as usize;
        }
    }
}

const SCIPY: [ExtendMode; 5] = [
    ExtendMode::Reflect,
    ExtendMode::Mirror,
    ExtendMode::Nearest,
    ExtendMode::Wrap,
    ExtendMode::Constant(0.0),
];

fn numpy(mode: ExtendMode) -> PadMode {
    match mode {
        ExtendMode::Reflect => PadMode::Symmetric,
        ExtendMode::Mirror => PadMode::Reflect,
        ExtendMode::Nearest => PadMode::Edge,
        ExtendMode::Wrap => PadMode::Wrap,
        ExtendMode::Constant(_) => PadMode::Constant,
    }
}

fn via_numpy(n: usize, before: usize, after: usize, mode: ExtendMode) -> Vec<Option<usize>> {
    pad_map(n, before, after, numpy(mode), 0)
        .unwrap()
        .into_iter()
        .map(|v| (v != FILL).then_some(v as usize))
        .collect()
}

#[test]
fn scipy_extension_is_numpy_padding_under_the_name_map() {
    let mut checked = 0;
    for n in 1..=5 {
        let widths: Vec<usize> = (0..=3 * n).chain([7 * n + 1, 10 * n + 3]).collect();
        for &before in &widths {
            for &after in &widths {
                for mode in SCIPY {
                    let want = ni_extend_line(n, before, after, mode);
                    assert_eq!(
                        via_numpy(n, before, after, mode),
                        want,
                        "{n} {before} {after} {mode:?}"
                    );
                    assert_eq!(
                        extension(n, before, after, mode),
                        want,
                        "{n} {before} {after} {mode:?}"
                    );
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 1000);
}

#[test]
fn itk_mirror_is_numpy_reflect() {
    for n in 1..=5usize {
        let w = 10 * n;
        let map = pad_map(n, w, w, PadMode::Reflect, 0).unwrap();
        for (p, &v) in map.iter().enumerate() {
            let i = p as i64 - w as i64;
            assert_eq!(itk_mirror(i, n), v as usize, "n {n} index {i}");
        }
    }
}

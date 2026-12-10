// The double-double steps of CORE-MATH src/binary64/log1p/log1p.c at commit
// 1fdc53360d9e1d72bb1d3126c5faff6d6a1944df (https://gitlab.inria.fr/core-math/core-math), and
// `round_even` in place of its `roundeven`. The notice of that file follows verbatim.
//
// Copyright (c) 2024-2026 Alexei Sibidanov <sibid@uvic.ca>.
//
// This file is part of the CORE-MATH project
// (https://core-math.gitlabpages.inria.fr/).
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Double-double arithmetic for `log1p64`. `F` selects the hardware fma (only inside a
//! `target_feature(enable = "fma")` caller) or `libm::fma`; both are exact.

use super::log1p64_tables::h;

#[inline(always)]
pub(super) fn fma<const F: bool>(a: f64, b: f64, c: f64) -> f64 {
    if F {
        a.mul_add(b, c)
    } else {
        libm::fma(a, b, c)
    }
}

/// `y` rounded to an integer, ties to even, for `|y| < 2^51`: adding `1.5 * 2^52` leaves no
/// fraction bits, so the sum rounds once in the current (nearest-even) mode.
#[inline(always)]
pub(super) fn round_even(y: f64) -> f64 {
    const S: f64 = h("0x1.8p+52");
    (y + S) - S
}

#[inline(always)]
pub(super) fn fast_two_sum(x: f64, y: f64) -> (f64, f64) {
    let s = x + y;
    (s, y - (s - x))
}

#[inline(always)]
pub(super) fn two_sum(xh: f64, ch: f64) -> (f64, f64) {
    let s = xh + ch;
    let d = s - xh;
    (s, (ch - d) + (xh + (d - s)))
}

#[inline(always)]
pub(super) fn fast_sum(xh: f64, xl: f64, yh: f64, yl: f64) -> (f64, f64) {
    let (sh, sl) = fast_two_sum(xh, yh);
    (sh, (xl + yl) + sl)
}

#[inline(always)]
pub(super) fn sum(xh: f64, xl: f64, ch: f64, cl: f64) -> (f64, f64) {
    let (sh, sl) = two_sum(xh, ch);
    (sh, (xl + cl) + sl)
}

#[inline(always)]
pub(super) fn mul_dd<const F: bool>(xh: f64, xl: f64, ch: f64, cl: f64) -> (f64, f64) {
    let a = ch * xh;
    (a, (cl * xh + ch * xl) + fma::<F>(ch, xh, -a))
}

#[inline(always)]
pub(super) fn mul_ddd<const F: bool>(x: f64, ch: f64, cl: f64) -> (f64, f64) {
    let a = ch * x;
    (a, cl * x + fma::<F>(ch, x, -a))
}

#[inline(always)]
pub(super) fn poly_dd<const F: bool>(xh: f64, xl: f64, c: &[[f64; 2]], l: f64) -> (f64, f64) {
    let n = c.len() - 1;
    let (mut ch, l) = fast_two_sum(c[n][0], l);
    let mut cl = c[n][1] + l;
    for i in (0..n).rev() {
        (ch, cl) = mul_dd::<F>(xh, xl, ch, cl);
        (ch, cl) = fast_sum(c[i][0], c[i][1], ch, cl);
    }
    (ch, cl)
}

#[inline(always)]
pub(super) fn poly_ddd<const F: bool>(x: f64, c: &[[f64; 2]], l: f64) -> (f64, f64) {
    let n = c.len() - 1;
    let (mut ch, l) = fast_two_sum(c[n][0], l);
    let mut cl = c[n][1] + l;
    for i in (0..n).rev() {
        (ch, cl) = mul_ddd::<F>(x, ch, cl);
        (ch, cl) = fast_sum(c[i][0], c[i][1], ch, cl);
    }
    (ch, cl)
}

// A port of CORE-MATH src/binary64/log1p/log1p.c at commit
// 1fdc53360d9e1d72bb1d3126c5faff6d6a1944df (https://gitlab.inria.fr/core-math/core-math). The
// notice of that file follows verbatim.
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

//! `log1p` for float64, correctly rounded (ties to even): CORE-MATH's `cr_log1p` and
//! `as_log1p_refine`, statement for statement. A fast double-double evaluation is returned when
//! its error bound proves the rounding (`lb == ub`); otherwise the triple-double refinement runs.
//!
//! Every `fma` is either the hardware instruction or `libm::fma` (pure Rust, exact); fma is
//! exactly rounded by definition, so both paths return the same bits (`tests_log1p64` forces both).
//! `round_even` replaces `roundeven`, so no step reaches the host libm.

use super::log1p64_dd::{fast_sum, fast_two_sum, fma, mul_dd, mul_ddd, poly_dd, poly_ddd};
use super::log1p64_dd::{round_even, sum, two_sum};
use super::log1p64_tables::{LF, LN, RF, RT, h};

const TINY: f64 = h("-0x1p-54");
const EPS12: f64 = h("0x1.ap-64");
const EPS4: f64 = h("0x1.b6p-52");
const EPS_TAB: f64 = h("0x1.ap-65");
const LN2_1: f64 = h("0x1.62e42fefa4p-1");
const LN2_0: f64 = h("-0x1.8432a1b0e2634p-43");
const LN2_R1: f64 = h("-0x1.8432a1b0e28p-43");
const LN2_R0: f64 = h("0x1.cc01f97b57a08p-87");
const INV_LN2_16: f64 = h("0x1.71547652b82fep+16");
const SC: [f64; 3] = [h("0x1p-1"), h("0x1p-2"), h("0x1p-3")];

#[inline]
pub fn log1p(x: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: the CPU has fma, just detected (std caches the probe)
        return unsafe { log1p_fma(x) };
    }
    log1p_with::<false>(x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
pub(super) fn log1p_fma(x: f64) -> f64 {
    log1p_with::<true>(x)
}

/// `log1p` with `libm::fma`, the path of a CPU without fma.
#[cfg(test)]
pub(super) fn log1p_soft(x: f64) -> f64 {
    log1p_with::<false>(x)
}

#[inline(always)]
fn log1p_with<const F: bool>(x: f64) -> f64 {
    let ix = x.to_bits();
    let ax = ix << 1;
    let (ln1, ln0, eps);
    if ax < 0x7f60_0000_0000_0000 {
        // |x| < 0.0625; tiny x first, so that x * x cannot underflow spuriously
        if ax < 0x7940_0000_0000_0000 {
            return if ax == 0 {
                x
            } else {
                fma::<F>(x.abs(), TINY, x)
            };
        }
        let x2 = x * x;
        if ax < 0x7e60_0000_0000_0000 {
            ln1 = x;
            eps = EPS12 * x;
            ln0 = if ax < 0x7d43_3600_0000_0000 {
                const C: [f64; 2] = [h("-0x1.00000000001d1p-1"), h("0x1.55555555558f7p-2")];
                x2 * (C[0] + x * C[1])
            } else {
                #[rustfmt::skip]
                const C: [f64; 4] = [h("-0x1.ffffffffffffdp-2"), h("0x1.5555555555551p-2"),
                    h("-0x1.000000d5555e1p-2"), h("0x1.99999b442f73fp-3")];
                x2 * ((C[0] + x * C[1]) + x2 * (C[2] + x * C[3]))
            };
        } else {
            #[rustfmt::skip]
            const C: [f64; 12] = [
                h("0x1.5555555555555p-2"), h("-0x1p-2"), h("0x1.9999999999b41p-3"),
                h("-0x1.555555555583bp-3"), h("0x1.24924923f39ep-3"), h("-0x1.fffffffe42e43p-4"),
                h("0x1.c71c75511d70bp-4"), h("-0x1.99999de10510fp-4"), h("0x1.7457e81b175f6p-4"),
                h("-0x1.554fb43e54e0fp-4"), h("0x1.3ed68744f3d18p-4"), h("-0x1.28558ad5a7ac4p-4"),
            ];
            let (x3, x4, hx) = (x2 * x, x2 * x2, -0.5 * x);
            ln1 = fma::<F>(hx, x, x);
            let f = ((C[0] + x * C[1]) + x2 * (C[2] + x * C[3]))
                + x4 * (((C[4] + x * C[5]) + x2 * (C[6] + x * C[7]))
                    + x4 * ((C[8] + x * C[9]) + x2 * (C[10] + x * C[11])));
            ln0 = fma::<F>(hx, x, x - ln1) + x3 * f;
            eps = x3 * EPS4;
        }
    } else {
        #[rustfmt::skip]
        const C: [f64; 6] = [h("-0x1.000000000003dp-1"), h("0x1.5555555554cf5p-2"),
            h("-0x1.ffffffeca2939p-3"), h("0x1.99999a3661724p-3"), h("-0x1.555d345bfe6fdp-3"),
            h("0x1.247b887a6e5edp-3")];
        // 1 + x as t + dt: exact by Sterbenz up to 2^53 (C's comment), then x + 1, then x alone
        let (mut t, mut dt) = if (ix as i64) < 0x4340_0000_0000_0000 && ix < 0xbff0_0000_0000_0000 {
            fast_two_sum(1.0, x)
        } else if ix < 0x4690_0000_0000_0000 {
            (x, 1.0)
        } else if ix < 0x7ff0_0000_0000_0000 {
            (x, 0.0)
        } else if ax > 0xffe0_0000_0000_0000 || ix == 0x7ff0_0000_0000_0000 {
            return x + x; // nan, +inf
        } else if ix == 0xbff0_0000_0000_0000 {
            return f64::NEG_INFINITY;
        } else {
            // x < -1: the nan of C's runtime 0.0 / 0.0 (a folded constant would flip its sign bit)
            return std::hint::black_box(0.0_f64) / 0.0;
        };
        let j = t.to_bits().wrapping_sub(0x3fe6_a000_0000_0000) as i64;
        let (j1, je) = (((j >> 46) & 0x3f) as usize, j >> 52);
        let mut rs = RF[j1].to_bits();
        if je < 1022 {
            rs = rs.wrapping_sub((je as u64) << 52);
        } else {
            rs = rs.wrapping_sub(1021 << 52);
            t *= SC[(je - 1022) as usize];
            dt *= SC[(je - 1022) as usize];
        }
        let rs = f64::from_bits(rs);
        let dh = rs * t;
        let dl = fma::<F>(rs, t, -dh) + rs * dt;
        let (xh, mut xl) = fast_two_sum(dh - 1.0, dl);
        let x2 = xh * xh;
        xl += x2 * ((C[0] + xh * C[1]) + x2 * ((C[2] + xh * C[3]) + x2 * (C[4] + xh * C[5])));
        let je = je as f64;
        (ln1, ln0) = fast_sum(LF[j1][1] + LN2_1 * je, LF[j1][0] + LN2_0 * je, xh, xl);
        eps = EPS_TAB;
    }
    let (lb, ub) = (ln1 + (ln0 - eps), ln1 + (ln0 + eps));
    if lb != ub {
        return refine::<F>(x, lb);
    }
    lb
}

#[inline(always)]
fn refine<const F: bool>(x: f64, a: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if F {
        // SAFETY: F is true only inside log1p_fma, whose caller detected fma
        return unsafe { refine_fma(x, a) };
    }
    refine_soft(x, a)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
#[inline(never)]
fn refine_fma(x: f64, a: f64) -> f64 {
    refine_with::<true>(x, a)
}

#[inline(never)]
fn refine_soft(x: f64, a: f64) -> f64 {
    refine_with::<false>(x, a)
}

/// `log1p(x)` in triple double, rounded once; `a` is the fast path's approximation.
#[inline(always)]
fn refine_with<const F: bool>(x: f64, a: f64) -> f64 {
    #[rustfmt::skip]
    const CZ: [[f64; 2]; 5] = [
        [h("0x1.5555555555555p-2"), h("0x1.5555555555556p-56")],
        [h("-0x1p-2"), h("0x1.25558eff3c1efp-86")],
        [h("0x1.999999999999ap-3"), h("-0x1.999999a91d6cap-57")],
        [h("-0x1.5555555555555p-3"), h("-0x1.588aab185593ap-57")],
        [h("0x1.2492492492492p-3"), h("0x1.28c490abc528fp-57")],
    ];
    #[rustfmt::skip]
    const CZL: [f64; 4] = [h("-0x1.fffffffffc555p-4"), h("0x1.c71c71c7185aap-4"),
        h("-0x1.9999d44449a31p-4"), h("0x1.745d51f1817c7p-4")];
    #[rustfmt::skip]
    const CY: [[f64; 2]; 5] = [
        [1.0, 0.0], [-0.5, 0.0], [h("0x1.5555555555555p-2"), h("0x1.5555555555555p-56")],
        [h("-0x1p-2"), h("-0x1.80007ed9858b7p-107")],
        [h("0x1.999999999999ap-3"), h("-0x1.9999999999991p-57")],
    ];
    #[rustfmt::skip]
    const CL: [f64; 4] = [h("-0x1.5555555555555p-3"), h("0x1.2492492492492p-3"),
        h("-0x1.0000000073334p-3"), h("0x1.c71c71c802f68p-4")];
    let ix = x.to_bits();
    let ax = ix << 1;
    let (mut ln22, mut ln21, mut ln20);
    if ax < 0x7ea0_0000_0000_0000 {
        if ax < 0x7940_0000_0000_0000 {
            return if ax == 0 {
                x
            } else {
                fma::<F>(x.abs(), TINY, x)
            };
        }
        let x2h = x * x;
        let x2l = fma::<F>(x, x, -x2h);
        let (x3h, x3l) = mul_ddd::<F>(x, x2h, x2l);
        let sl = x * ((CZL[0] + x * CZL[1]) + x2h * (CZL[2] + x * CZL[3]));
        let (sh, sl) = poly_ddd::<F>(x, &CZ, sl);
        let (sh, sl) = mul_dd::<F>(sh, sl, x3h, x3l);
        ln22 = x;
        (ln21, ln20) = fast_sum(-0.5 * x2h, -0.5 * x2l, sh, sl);
    } else {
        let i = round_even(a * INV_LN2_16) as i64 + 34952;
        let (j1, j2) = (((i >> 12) & 0xf) as usize, ((i >> 8) & 0xf) as usize);
        let (j3, j4, je) = (((i >> 4) & 0xf) as usize, (i & 0xf) as usize, i >> 16);
        let l = |k: usize| (LN[0][j1][k] + LN[1][j2][k]) + (LN[2][j3][k] + LN[3][j4][k]);
        let (t, mut dt) = if (ix as i64) < 0x4690_0000_0000_0000 && ix < 0xbfe0_0000_0000_0000 {
            let (t, dt) = two_sum(1.0, x);
            (
                t.to_bits(),
                if dt.to_bits() << 1 == 0 {
                    0
                } else {
                    dt.to_bits()
                },
            )
        } else if (ix as i64) >= 0x4690_0000_0000_0000 {
            (ix, 0)
        } else {
            ((1.0 + x).to_bits(), 0)
        };
        let shift = (je as u64) << 52;
        let t = f64::from_bits(t.wrapping_sub(shift));
        let (t12, t34) = (RT[0][j1] * RT[1][j2], RT[2][j3] * RT[3][j4]);
        let th = t12 * t34;
        let tl = fma::<F>(t12, t34, -th);
        let dh = th * t;
        let dl = fma::<F>(th, t, -dh);
        let sh = tl * t;
        let sl = fma::<F>(tl, t, -sh);
        let (xh, xl) = fast_two_sum(dh - 1.0, dl);
        let (mut xh, mut xl) = fast_sum(xh, xl, sh, sl);
        if dt != 0 {
            dt = dt.wrapping_sub(shift);
            let dt = f64::from_bits(dt);
            let ddh = th * dt;
            let ddl = fma::<F>(th, dt, -ddh) + tl * dt;
            (xh, xl) = fast_sum(xh, xl, ddh, ddl);
        }
        let sl = xh * ((CL[0] + xh * CL[1]) + (xh * xh) * (CL[2] + xh * CL[3]));
        let (sh, sl) = poly_dd::<F>(xh, xl, &CY, sl);
        let (sh, sl) = mul_dd::<F>(xh, xl, sh, sl);
        if je != 0 {
            let je = je as f64;
            ln22 = LN2_1 * je + l(2);
            (ln21, ln20) = fast_sum(LN2_R1 * je, LN2_R0 * je, l(1), l(0));
        } else {
            (ln22, ln21, ln20) = (l(2), l(1), l(0));
        }
        (ln21, ln20) = sum(ln21, ln20, sh, sl);
    }
    (ln22, ln21) = fast_two_sum(ln22, ln21);
    (ln21, ln20) = fast_two_sum(ln21, ln20);
    // a zero mantissa in ln21 could hide a midpoint: step it one ulp toward ln20
    let t = ln21.to_bits();
    if t & (u64::MAX >> 12) == 0 {
        let up = (ln20.to_bits() ^ t) >> 63 == 0;
        ln21 = f64::from_bits(if up {
            t.wrapping_add(1)
        } else {
            t.wrapping_sub(1)
        });
    }
    ln22 + ln21
}

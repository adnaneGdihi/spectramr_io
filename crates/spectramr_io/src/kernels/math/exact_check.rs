//! The exact check behind `exact::hypotf` and `exact::hypot`: a candidate too close to a midpoint
//! for its error bound is compared with `sqrt(a^2 + b^2)` in 256-bit integers and rounded to
//! nearest, ties to even.

use std::cmp::Ordering;

/// A binary format: finite non-negative values as `m * 2^e`, their neighbours, even-ness.
pub(super) trait Fmt: Copy + PartialOrd {
    const MANT: i32;
    /// `2^(emax + 1)` as parts: the virtual neighbour above `MAX`, past which values are `inf`.
    const TOP: (u64, i32);
    const INF: Self;
    const MAX: Self;
    fn parts(self) -> (u64, i32);
    fn up(self) -> Self;
    fn down(self) -> Self;
    fn is_max(self) -> bool;
    fn odd(self) -> bool;
}

macro_rules! fmt {
    ($t:ty, $bits:ty, $mant:expr, $bias:expr, $top:expr) => {
        impl Fmt for $t {
            const MANT: i32 = $mant;
            const TOP: (u64, i32) = $top;
            const INF: Self = <$t>::INFINITY;
            const MAX: Self = <$t>::MAX;
            fn parts(self) -> (u64, i32) {
                let b = self.to_bits();
                let frac = (b & ((1 << ($mant - 1)) - 1)) as u64;
                let exp = (b >> ($mant - 1)) as i32;
                if exp == 0 {
                    (frac, 1 - $bias - ($mant - 1))
                } else {
                    (frac | 1 << ($mant - 1), exp - $bias - ($mant - 1))
                }
            }
            fn up(self) -> Self {
                self.next_up()
            }
            fn down(self) -> Self {
                self.next_down()
            }
            fn is_max(self) -> bool {
                self == <$t>::MAX
            }
            fn odd(self) -> bool {
                self.to_bits() & 1 == 1
            }
        }
    };
}
fmt!(f32, u32, 24, 127, (1, 128));
fmt!(f64, u64, 53, 1023, (1, 1024));

/// Correct rounding of `sqrt(x^2 + y^2)` from a candidate `c` within a few ulps of it.
#[cold]
#[inline(never)]
pub(super) fn exact<F: Fmt>(x: F, y: F, c: F) -> F {
    let (x, y) = if x < y { (y, x) } else { (x, y) };
    let (mx, ex) = x.parts();
    let (my, ey) = y.parts();
    if my == 0 {
        return x;
    }
    if ex - ey >= F::MANT / 2 + 2 {
        return x;
    }
    // t^2 = n * 2^(2 ey); a < 2^(53 + 27), so a^2 fits 160 bits
    let n = U256::sq(u128::from(mx) << (ex - ey)).add(U256::sq(u128::from(my)));
    let mut c = if c == F::INF { F::MAX } else { c };
    for _ in 0..8 {
        // the neighbour above MAX is 2^(emax + 1): reaching it rounds to inf
        let up = if c.is_max() { F::TOP } else { c.up().parts() };
        match cmp_mid(n, ey, c.parts(), up) {
            Ordering::Greater => {
                c = above(c);
                if c == F::INF {
                    return c;
                }
                continue;
            }
            Ordering::Equal => return if c.odd() { above(c) } else { c },
            Ordering::Less => {}
        }
        let lo = c.down();
        match cmp_mid(n, ey, lo.parts(), c.parts()) {
            Ordering::Less => c = lo,
            Ordering::Equal => return if c.odd() { lo } else { c },
            Ordering::Greater => return c,
        }
    }
    unreachable!("hypot: the candidate was more than 8 ulps off")
}

fn above<F: Fmt>(c: F) -> F {
    if c.is_max() { F::INF } else { c.up() }
}

/// `sqrt(n) * 2^ey` against the midpoint of `lo = (lm, le)` and `hi = (hm, he)`.
fn cmp_mid(n: U256, ey: i32, (lm, le): (u64, i32), (hm, he): (u64, i32)) -> Ordering {
    let e = le.min(he);
    // (lo + hi) / 2 = m * 2^(e - 1); both sides are below 2^(MANT + 2)
    let m = (u128::from(lm) << (le - e)) + (u128::from(hm) << (he - e));
    let (l, ls) = (n, 2 * ey);
    let (r, rs) = (U256::sq(m), 2 * (e - 1));
    let d = ls - rs;
    let (bl, br) = (l.bits() as i32 + d, r.bits() as i32);
    if bl != br {
        return bl.cmp(&br);
    }
    if d >= 0 {
        l.shl(d as u32).cmp(&r)
    } else {
        l.cmp(&r.shl((-d) as u32))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct U256 {
    hi: u128,
    lo: u128,
}

impl U256 {
    /// `a^2` for `a < 2^127`.
    fn sq(a: u128) -> U256 {
        let (a1, a0) = (a >> 64, a & u128::from(u64::MAX));
        let mid = a0 * a1; // < 2^127
        let (lo, c1) = (a0 * a0).overflowing_add(mid << 65);
        U256 {
            hi: a1 * a1 + (mid >> 63) + u128::from(c1),
            lo,
        }
    }
    fn add(self, o: U256) -> U256 {
        let (lo, c) = self.lo.overflowing_add(o.lo);
        U256 {
            hi: self.hi + o.hi + u128::from(c),
            lo,
        }
    }
    fn bits(self) -> u32 {
        if self.hi != 0 {
            256 - self.hi.leading_zeros()
        } else {
            128 - self.lo.leading_zeros()
        }
    }
    fn shl(self, s: u32) -> U256 {
        match s {
            0 => self,
            1..=127 => U256 {
                hi: self.hi << s | self.lo >> (128 - s),
                lo: self.lo << s,
            },
            _ => U256 {
                hi: self.lo << (s - 128),
                lo: 0,
            },
        }
    }
}

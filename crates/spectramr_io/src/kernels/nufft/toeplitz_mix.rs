//! The products of the Toeplitz tiles: an image by its phase, and the kernels of every pair of copies
//! at one frequency.

use super::toeplitz_tiles::pairs;
use crate::kernels::fft::lanes::Cx;
use crate::kernels::simd::{Line, Vf, floats};

/// `z *= p`, or `conj(p)`.
#[inline(always)]
pub(super) fn turn<V: Vf, const CONJ: bool>(z: &mut [Line], p: &mut [Line]) {
    let n = 2 * V::L;
    for (z, p) in floats(z).chunks_exact_mut(n).zip(floats(p).chunks_exact(n)) {
        // SAFETY: chunks of `2 L`.
        unsafe {
            let (a, b) = (Cx::<V>::load(z.as_ptr()), Cx::<V>::load(p.as_ptr()));
            let v = if CONJ { by_conj(a, b) } else { a.times(b) };
            v.store(z.as_mut_ptr());
        }
    }
}

/// `a conj(b)`.
#[inline(always)]
fn by_conj<V: Vf>(a: Cx<V>, b: Cx<V>) -> Cx<V> {
    Cx(a.0.madd(b.0, a.1.mul(b.1)), a.1.msub(b.0, a.0.mul(b.1)))
}

/// `z_l = sum_m K_{l m} z_m` at every frequency, `K_{m l} = conj(K_{l m})`; `z` is `(s, k0)`.
#[inline(always)]
pub(super) fn mix<V: Vf>(z: &mut [Line], k: &[Line], s: usize, sum: &mut [Line]) {
    let n = 2 * V::L;
    let k0 = 16 * z.len() / (s * n);
    let np = pairs(s);
    assert!(16 * k.len() == k0 * np * n && 16 * sum.len() >= s * n);
    let (z, k) = (floats(z).as_mut_ptr(), k.as_ptr().cast::<f32>());
    let sum = floats(sum).as_mut_ptr();
    for p in 0..k0 {
        // SAFETY: `(l k0 + p) n + n <= s k0 n`, `(p np + pair) n + n <= k0 np n` and `l < s`, the
        // sizes asserted above.
        unsafe {
            let at = |l: usize| z.add((l * k0 + p) * n);
            if s == 1 {
                Cx::<V>::load(at(0))
                    .times(Cx::load(k.add(p * n)))
                    .store(at(0));
                continue;
            }
            let mut pair = k.add(p * np * n);
            for l in 0..s {
                Cx(V::splat(0.0), V::splat(0.0)).store(sum.add(l * n));
            }
            for l in 0..s {
                let own = Cx::<V>::load(at(l));
                let mut acc = Cx::load(sum.add(l * n)).plus(own.times(Cx::load(pair)));
                pair = pair.add(n);
                for m in l + 1..s {
                    let (g, v) = (Cx::load(pair), Cx::<V>::load(at(m)));
                    pair = pair.add(n);
                    acc = acc.plus(v.times(g));
                    let o = sum.add(m * n);
                    by_conj(own, g).plus(Cx::load(o)).store(o);
                }
                acc.store(sum.add(l * n));
            }
            for l in 0..s {
                Cx::<V>::load(sum.add(l * n)).store(at(l));
            }
        }
    }
}

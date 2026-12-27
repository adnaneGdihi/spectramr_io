//! The amplitudes of the states while the graph is built: a state is one [`Block`] per flip profile.

use super::C64;
use super::graph::{A, B, NR, REFERENCES, Z};
use multiversion::multiversion;

type Lanes = [f64; NR];

/// The real and imaginary parts of the slots `A`, `B` and `Z`, over the reference tissues.
pub(super) type Block = [Lanes; 6];
pub(super) const NONE: Block = [[0.0; NR]; 6];

/// Where the coherence `from` of state `src` goes over a period.
#[derive(Clone, Copy, Debug)]
pub(super) struct Hop {
    pub src: usize,
    pub from: usize,
    pub dst: usize,
    pub to: usize,
}

/// `cos^2` and `sin^2` of the half flip angle, its cosine and its sine.
#[derive(Clone, Copy)]
pub(super) struct Turn([Lanes; 4]);

impl Turn {
    pub fn new(flip_deg: f64) -> Self {
        let mut t = [[0.0; NR]; 4];
        for (r, [_, _, b1]) in REFERENCES.iter().enumerate() {
            let (s, c) = (flip_deg * b1).to_radians().sin_cos();
            [t[0][r], t[1][r], t[2][r], t[3][r]] = [0.5 * (1.0 + c), 0.5 * (1.0 - c), c, s];
        }
        Turn(t)
    }
}

/// `(F_K, F_-K, Z_K)` of every state flipped about `phase`; every state holds one block per turn.
/// Any vector width gives the same bits: nothing here is fused or reordered.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2"))]
pub(super) fn rotate(amp: &mut [Block], turns: &[Turn], phase: f64) {
    let e = C64::from_polar(1.0, phase);
    let (ee, ie) = (e * e, C64::new(0.0, 1.0) * e);
    for state in amp.chunks_exact_mut(turns.len()) {
        for (block, Turn([c2, s2, c, s])) in state.iter_mut().zip(turns) {
            let [ar, ai, br, bi, zr, zi] = *block;
            for r in 0..NR {
                // Products with `conj B`, `conj A`, `Z` and `conj Z`.
                let (ear, eai) = (ee.re * br[r] + ee.im * bi[r], ee.im * br[r] - ee.re * bi[r]);
                let (ebr, ebi) = (ee.re * ar[r] + ee.im * ai[r], ee.im * ar[r] - ee.re * ai[r]);
                let (zar, zai) = (ie.re * zr[r] - ie.im * zi[r], ie.re * zi[r] + ie.im * zr[r]);
                let (zbr, zbi) = (ie.re * zr[r] + ie.im * zi[r], ie.im * zr[r] - ie.re * zi[r]);
                block[2 * A][r] = ar[r] * c2[r] + ear * s2[r] - zar * s[r];
                block[2 * A + 1][r] = ai[r] * c2[r] + eai * s2[r] - zai * s[r];
                block[2 * B][r] = br[r] * c2[r] + ebr * s2[r] - zbr * s[r];
                block[2 * B + 1][r] = bi[r] * c2[r] + ebi * s2[r] - zbi * s[r];
                // `conj(e) A - e conj(B)`.
                let dr = (e.re * ar[r] + e.im * ai[r]) - (e.re * br[r] + e.im * bi[r]);
                let di = (e.re * ai[r] - e.im * ar[r]) - (e.im * br[r] - e.re * bi[r]);
                block[2 * Z][r] = zr[r] * c[r] + 0.5 * s[r] * di;
                block[2 * Z + 1][r] = zi[r] * c[r] - 0.5 * s[r] * dr;
            }
        }
    }
}

/// Adds what every hop carries of `amp` to `next`; `decay` is that along z and across it.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2"))]
pub(super) fn carry(amp: &[Block], next: &mut [Block], hops: &[Hop], decay: &[Lanes; 2], n: usize) {
    for h in hops {
        let e = &decay[usize::from(h.from != Z)];
        for (from, to) in amp[h.src * n..][..n]
            .iter()
            .zip(&mut next[h.dst * n..][..n])
        {
            for part in 0..2 {
                let (from, to) = (&from[2 * h.from + part], &mut to[2 * h.to + part]);
                for r in 0..NR {
                    to[r] += from[r] * e[r];
                }
            }
        }
    }
}

/// The largest `|amplitude|` of every slot of every state, in `out`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2"))]
pub(super) fn sizes(amp: &[Block], n: usize, out: &mut Vec<[f64; 3]>) {
    out.clear();
    for state in amp.chunks_exact(n) {
        out.push([A, B, Z].map(|slot| {
            let mut most = [0.0; NR];
            for block in state {
                let (re, im) = (&block[2 * slot], &block[2 * slot + 1]);
                for r in 0..NR {
                    let v = re[r] * re[r] + im[r] * im[r];
                    most[r] = if v > most[r] { v } else { most[r] };
                }
            }
            let most = most.iter().fold(0.0, |m, v| f64::max(m, *v));
            // The root is taken of the few squares that may be the largest; a square below the
            // range of a double tells nothing.
            let least = if most > 1e-200 {
                most * (1.0 - 1e-12)
            } else {
                0.0
            };
            let mut size = 0.0;
            for block in state {
                for (re, im) in block[2 * slot].iter().zip(&block[2 * slot + 1]) {
                    if re * re + im * im >= least {
                        size = f64::max(size, re.hypot(*im));
                    }
                }
            }
            size
        }));
    }
}

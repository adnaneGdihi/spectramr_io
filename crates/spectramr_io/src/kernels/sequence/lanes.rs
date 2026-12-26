//! One period of the state graph for many tissues at once: a state is six rows of `w` lanes, the real
//! and imaginary parts of its three slots, and `w` is a multiple of [`LANES`].

use multiversion::multiversion;

pub(super) const LANES: usize = 8;
type Lanes = [f32; LANES];

/// Taken as 0: diffusion shrinks a state until its numbers, or their products, are subnormal, which a
/// processor works out a hundred times slower. Hence no squares of amplitudes here either.
const GONE: f32 = 1e-12;

/// One route: offsets of the source and target rows, and the diffusion weighting (s/mm^2).
#[derive(Clone, Copy, Debug)]
pub(super) struct Hop {
    pub src: usize,
    pub dst: usize,
    /// Along z, which decays with T1.
    pub stored: bool,
    /// Of `Z_k`, which stands for `Z_-k = Z_k*` too, to the place at 0, which stands for itself:
    /// the sum of the two.
    pub both: bool,
    pub b: f32,
}

/// `exp(-x)` for `x >= 0` to an absolute 2e-7 and never below 2^-60, in a form the compiler vectorises.
#[inline(always)]
fn exp_neg(x: f32) -> f32 {
    const ROUND: f32 = 12_582_912.0;
    let t = -x * std::f32::consts::LOG2_E;
    let t = if t < -60.0 { -60.0 } else { t };
    let z = t + ROUND;
    let f = t - (z - ROUND);
    let p = 0.009_618_129 + f * (0.001_333_355_8 + f * 0.000_154_035_3);
    let p = 1.0 + f * (std::f32::consts::LN_2 + f * (0.240_226_5 + f * (0.055_504_11 + f * p)));
    p * f32::from_bits((z.to_bits().wrapping_sub(ROUND.to_bits()).wrapping_add(127)) << 23)
}

/// The rotation of `propagate::Block::rotate`; `turn` holds `cos^2`, `sin^2` of the half angle and
/// the sine of the flip angle of every lane. `sizes` takes a bound of the
/// amplitudes of every slot, at most 1.5 times the largest.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2"))]
pub(super) fn rotate(amp: &mut [f32], turn: &[Vec<f32>; 3], phase: f64, sizes: &mut Vec<[f32; 3]>) {
    sizes.clear();
    let (s, c) = (phase.sin() as f32, phase.cos() as f32);
    let (er, ei) = (c * c - s * s, 2.0 * c * s);
    let [c2, s2, sn] = turn.each_ref().map(|t| t.as_chunks::<LANES>().0);
    for state in amp.chunks_exact_mut(6 * LANES * c2.len()) {
        let mut rows = state.as_chunks_mut::<LANES>().0.chunks_exact_mut(c2.len());
        let mut row = || rows.next().unwrap_or_default();
        let (ar, ai, br, bi, zr, zi) = (row(), row(), row(), row(), row(), row());
        let mut most: [Lanes; 3] = [[0.0; LANES]; 3];
        for i in 0..c2.len() {
            let (a, b, z) = ((ar[i], ai[i]), (br[i], bi[i]), (zr[i], zi[i]));
            let (c2, s2, sn) = (&c2[i], &s2[i], &sn[i]);
            let mut o = [[0f32; LANES]; 6];
            // With i e^(i phase) = (-s, c).
            for l in 0..LANES {
                let (ar, ai, br, bi, zr, zi) = (a.0[l], a.1[l], b.0[l], b.1[l], z.0[l], z.1[l]);
                let (d, h) = (c2[l] - s2[l], 0.5 * sn[l]);
                o[0][l] = ar * c2[l] + (er * br + ei * bi) * s2[l] + (s * zr + c * zi) * sn[l];
                o[1][l] = ai * c2[l] + (ei * br - er * bi) * s2[l] - (c * zr - s * zi) * sn[l];
                o[2][l] = br * c2[l] + (er * ar + ei * ai) * s2[l] + (s * zr - c * zi) * sn[l];
                o[3][l] = bi * c2[l] + (ei * ar - er * ai) * s2[l] - (c * zr + s * zi) * sn[l];
                o[4][l] = zr * d + ((c * ai - s * ar) + (c * bi - s * br)) * h;
                o[5][l] = zi * d + ((c * br + s * bi) - (s * ai + c * ar)) * h;
            }
            for (s, most) in most.iter_mut().enumerate() {
                for l in 0..LANES {
                    let v = o[2 * s][l].abs() + o[2 * s + 1][l].abs();
                    most[l] = if v > most[l] { v } else { most[l] };
                }
            }
            [ar[i], ai[i], br[i], bi[i], zr[i], zi[i]] = o;
        }
        sizes.push(most.map(|m| m.iter().fold(0f32, |m, v| m.max(*v))));
    }
}

/// Adds what every hop carries of `amp` to `next`: `decay` holds `exp(-dt / T2)` and `exp(-dt / T1)`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2"))]
pub(super) fn carry(
    amp: &[f32],
    next: &mut [f32],
    hops: &[Hop],
    decay: &[Vec<f32>; 2],
    adc: &[f32],
) {
    let adc = adc.as_chunks::<LANES>().0;
    let decay = decay.each_ref().map(|d| d.as_chunks::<LANES>().0);
    let (n, w) = (adc.len(), adc.len() * LANES);
    for hop in hops {
        let (re, im) = amp[hop.src..][..2 * w].as_chunks::<LANES>().0.split_at(n);
        let (or, oi) = next[hop.dst..][..2 * w]
            .as_chunks_mut::<LANES>()
            .0
            .split_at_mut(n);
        let decay = &decay[usize::from(hop.stored)][..n];
        let (gr, gi) = if hop.both { (2.0, 0.0) } else { (1.0, 1.0) };
        for i in 0..n {
            let (d, a, re, im) = (&decay[i], &adc[i], &re[i], &im[i]);
            let (or, oi) = (&mut or[i], &mut oi[i]);
            for l in 0..LANES {
                let e = d[l] * exp_neg(hop.b * a[l]);
                let (re, im) = (gr * re[l] * e, gi * im[l] * e);
                or[l] += if re.abs() > GONE { re } else { 0.0 };
                oi[l] += if im.abs() > GONE { im } else { 0.0 };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_exponential_is_that_of_the_library() {
        for i in 0..40_000 {
            let x = i as f32 * 2e-3;
            assert!((exp_neg(x) - (-x).exp()).abs() <= 2e-7, "{x}");
        }
        assert!(exp_neg(1e9) < 1e-18 && exp_neg(1e9).is_normal());
    }
}

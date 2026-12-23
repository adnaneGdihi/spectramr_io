//! The basis a dictionary is compressed to: the leading eigenvectors of its Gram matrix.

use super::super::space::C32;
use super::jobs::Compress;
use crate::core::error::{Error, Result};
use crate::kernels::linalg::eigh::{C64, Eigh};

/// The most eigenvectors [`basis`] looks for before it decomposes the whole matrix.
const FEW: usize = 64;

/// The `(T, K)` row-major basis of the `K` leading eigenvectors of `gram` (`(T, T)`), and the
/// share of the energy they keep.
pub(super) fn basis(gram: &[C64], t: usize, rule: Compress) -> Result<(Vec<C32>, usize, f64)> {
    let mut eig = Eigh::new(t);
    // The energy of a Gram matrix is its trace, so the leading vectors alone tell what they keep.
    let trace: f64 = (0..t).map(|i| gram[i * t + i].re).sum();
    let most = match rule {
        Compress::Rank(k) => k,
        _ => FEW.min(t),
    };
    let mut vecs = Vec::new();
    let mut found = None;
    if 4 * most <= t && trace > 0.0 {
        let (_, n) = eig.top_subspace(gram, 0.0, most, &mut vecs)?;
        let energy = |v: &[C64]| -> f64 {
            let rows = gram.chunks_exact(t).zip(v);
            rows.map(|(row, a)| {
                let gv: C64 = row.iter().zip(v).map(|(g, v)| g * v).sum();
                (a.conj() * gv).re
            })
            .sum()
        };
        let mut sum = 0.0;
        for (j, v) in vecs.chunks_exact(t).take(n).enumerate() {
            sum += energy(v).max(0.0);
            let enough = match rule {
                Compress::Energy(e) => sum / trace >= e,
                _ => j + 1 == most,
            };
            if enough {
                found = Some((j + 1, (sum / trace).min(1.0)));
                break;
            }
        }
    }
    let (k, kept) = match found {
        Some(found) => found,
        None => {
            let (mut lam, mut v) = (vec![0.0; t], vec![C64::default(); t * t]);
            eig.run(gram, &mut lam, &mut v)?;
            let (k, kept) = rule.rank(&lam);
            vecs = (0..k)
                .flat_map(|j| (0..t).map(move |row| row * t + t - 1 - j))
                .map(|at| v[at])
                .collect();
            (k, kept)
        }
    };
    if k < 2 {
        return Err(Error::Value(
            "the energy rule keeps one singular vector, where every atom ties; raise energy or \
             give rank"
                .into(),
        ));
    }
    let out = (0..t * k)
        .map(|e| vecs[e % k * t + e / k])
        .map(|z| C32::new(z.re as f32, z.im as f32))
        .collect();
    Ok((out, k, kept))
}

#[cfg(test)]
mod tests {
    use super::super::cpu_match::gram;
    use super::*;
    use crate::solvers::tests::draw;

    /// A long dictionary takes the leading vectors alone: the rank, the energy and the projector
    /// of the whole decomposition.
    #[test]
    fn the_leading_basis_is_that_of_the_whole_decomposition() {
        let (t, atoms) = (300, 40);
        let mut dict = draw(3, atoms * t);
        for (n, row) in dict.chunks_mut(t).enumerate() {
            row.iter_mut().for_each(|z| *z *= 0.7f32.powi(n as i32));
        }
        let g = gram(&dict, t, 16, 1).unwrap();
        let (mut lam, mut v) = (vec![0.0; t], vec![C64::default(); t * t]);
        Eigh::new(t).run(&g, &mut lam, &mut v).unwrap();
        for rule in [Compress::Rank(5), Compress::Energy(0.99)] {
            let (b, k, kept) = basis(&g, t, rule).unwrap();
            let (want, share) = rule.rank(&lam);
            assert_eq!(k, want);
            assert!(4 * k < t && (kept - share).abs() < 1e-12);
            let mut off = 0.0f64;
            for (i, j) in (0..t).flat_map(|i| (0..t).map(move |j| (i, j))) {
                let own: C32 = (0..k).map(|c| b[i * k + c] * b[j * k + c].conj()).sum();
                let whole: C64 = (t - k..t).map(|c| v[i * t + c] * v[j * t + c].conj()).sum();
                let d = C64::new(f64::from(own.re), f64::from(own.im)) - whole;
                off = off.max(d.norm_sqr().sqrt());
            }
            assert!(off < 1e-6, "{off}");
        }
    }

    /// Without energy a rule keeps what the whole decomposition gives: its rank, or everything.
    #[test]
    fn a_dictionary_of_zeros_keeps_the_rank_and_no_share() {
        let (t, g) = (40, vec![C64::default(); 1600]);
        for (rule, want) in [(Compress::Rank(5), 5), (Compress::Energy(0.99), t)] {
            let (b, k, kept) = basis(&g, t, rule).unwrap();
            assert!(k == want && kept.is_nan() && b.iter().all(|z| z.re.is_finite()));
        }
    }
}

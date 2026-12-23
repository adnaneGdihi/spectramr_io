//! [`Match`] on host slices: the same chunked products as on the device, through the `linalg`
//! owners (mixing and Gram), which route to MKL under that feature.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, same};
use super::jobs::{Compress, Match};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_owned};
use crate::kernels::linalg::eigh::{C64, Eigh};
use crate::kernels::linalg::gram::gram_threads;
use crate::kernels::linalg::mix::mix_threads;
use crate::kernels::linalg::{Planes, PlanesMut};
use multiversion::multiversion;

const NAN: C32 = C32::new(f32::NAN, f32::NAN);
/// Voxels of one matrix product.
const BLOCK: usize = 1024;
/// Atoms of one matrix product: a block's scores stay in cache.
const ATOMS: usize = 256;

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

/// `y (rows, post) = m (rows, inner) x (inner, post)`.
fn product(
    m: &[C32],
    x: &[C32],
    (rows, inner, post): (usize, usize, usize),
    y: &mut [C32],
    threads: usize,
) -> Result<()> {
    let (x, y) = (Planes::Complex(x), PlanesMut::Complex(y));
    mix_threads(m, false, x, (1, inner, post), rows, y, threads)
}

/// `sum_n d_n d_n^H` over the atoms, `(T, T)`, a chunk at a time.
fn gram(dict: &[C32], t: usize, chunk: usize, threads: usize) -> Result<Vec<C64>> {
    let mut total = vec![C64::default(); t * t];
    let mut part = total.clone();
    for atoms in dict.chunks(chunk * t) {
        let n = atoms.len() / t;
        let columns: Vec<C32> = (0..t)
            .flat_map(|e| atoms.iter().skip(e).step_by(t).copied())
            .collect();
        let x = Planes::Complex(&columns[..]);
        let count = gram_threads(x, (1, t, n), 0..n, None, false, &mut part, threads)?;
        for (total, part) in total.iter_mut().zip(&part) {
            *total += part * count as f64;
        }
    }
    Ok(total)
}

/// The first largest score of each voxel.
#[derive(Clone, Copy)]
struct Best {
    score: f32,
    inverse: f32,
    atom: usize,
    inner: C32,
}

/// Keeps, per voxel, the larger `|<d_n, x_v>| / ||d_n||` of `scores (atoms, voxels)`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn keep(scores: &[C32], inverse: &[f32], first: usize, best: &mut [Best]) {
    for (n, (row, &inverse)) in scores.chunks_exact(best.len()).zip(inverse).enumerate() {
        for (b, &inner) in best.iter_mut().zip(row) {
            let score = inner.norm_sqr().sqrt() * inverse;
            if score > b.score {
                *b = Best {
                    score,
                    inverse,
                    atom: first + n,
                    inner,
                };
            }
        }
    }
}

/// The matched-space atoms of one chunk, `conj(d_n)` or `conj(d_n V)`, `(n, k)`, and `1 / ||d_n||`.
struct Chunk {
    atoms: Vec<C32>,
    inverse: Vec<f32>,
}

impl Chunk {
    fn new(
        dict: &[C32],
        (t, k): (usize, usize),
        adjoint: Option<&[C32]>,
        first: usize,
        threads: usize,
    ) -> Result<Self> {
        let n = dict.len() / t;
        let power = |row: &[C32]| row.iter().map(|z| z.norm_sqr()).sum::<f32>();
        let whole: Vec<f32> = dict.chunks_exact(t).map(power).collect();
        let mut atoms: Vec<C32> = dict.iter().map(C32::conj).collect();
        if let Some(vh) = adjoint {
            // `V`, `(T, K)`: the adjoint of `V^H`.
            let v: Vec<C32> = (0..t * k).map(|i| vh[(i % k) * t + i / k].conj()).collect();
            let mut reduced = vec![C32::default(); n * k];
            product(&atoms, &v, (n, t, k), &mut reduced, threads)?;
            atoms = reduced;
        }
        let mut inverse = Vec::with_capacity(n);
        for (i, (row, &whole)) in atoms.chunks_exact(k).zip(&whole).enumerate() {
            if whole.is_nan() || whole <= 0.0 {
                return Err(Error::Value(format!(
                    "atom {} of the dictionary is zero",
                    first + i
                )));
            }
            // An atom almost outside the subspace would win on its noise: it never matches.
            let size = power(row);
            let inside = size > 1e-6 * whole;
            inverse.push(if inside { 1.0 / size.sqrt() } else { 0.0 });
        }
        Ok(Chunk { atoms, inverse })
    }
}

/// Every chunk of a dictionary, prepared once for [`run`]; no compression.
pub struct Held(Vec<Chunk>);

pub fn prepare(s: &CpuSpace, job: &Match, dict: &[C32]) -> Result<Held> {
    let t = job.samples;
    same("dictionary", dict.len(), job.atoms * t)?;
    let chunks = dict.chunks(job.chunk * t).enumerate();
    let held = chunks.map(|(c, a)| Chunk::new(a, (t, t), None, c * job.chunk, s.threads()));
    Ok(Held(held.collect::<Result<_>>()?))
}

pub fn run(
    s: &CpuSpace,
    job: &Match,
    (dict, table): (&[C32], &[f32]),
    y: &[C32],
    out: &mut [C32],
    held: Option<&Held>,
) -> Result<()> {
    let (t, hw, q) = (job.samples, job.h_w, job.columns);
    let n = s.per_item(y.len())?;
    same("series", n, t * hw)?;
    same("dictionary", dict.len(), job.atoms * t)?;
    same("table", table.len(), job.atoms * q)?;
    same("planes", out.len(), s.per_item(out.len())? * (y.len() / n))?;
    let threads = s.threads();
    let (mut k, mut kept, mut adjoint) = (t, 1.0, None);
    if job.compress != Compress::None {
        let (v, rank, share) = basis(&gram(dict, t, job.chunk, threads)?, t, job.compress)?;
        let vh: Vec<C32> = (0..rank * t)
            .map(|i| v[(i % t) * rank + i / t].conj())
            .collect();
        (k, kept, adjoint) = (rank, share, Some(vh));
    }
    let items = y.len() / n;
    let blocks: Vec<(usize, usize, usize)> = (0..items)
        .flat_map(|item| {
            (0..hw)
                .step_by(BLOCK)
                .map(move |p0| (item, p0, BLOCK.min(hw - p0)))
        })
        .collect();
    // Each block's voxels, projected once: `(k, nv)`.
    let mut voxels = Vec::with_capacity(blocks.len());
    let mut sizes = vec![0.0f32; items * hw];
    for &(item, p0, nv) in &blocks {
        let planes = y[item * n..][..n].chunks_exact(hw);
        let mut x: Vec<C32> = planes
            .flat_map(|plane| plane[p0..p0 + nv].iter().copied())
            .collect();
        // The voxel's whole norm, so what the subspace loses shows in `match`.
        for (i, z) in x.iter().enumerate() {
            sizes[item * hw + p0 + i % nv] += z.norm_sqr();
        }
        if let Some(vh) = &adjoint {
            let mut reduced = vec![C32::default(); k * nv];
            product(vh, &x, (k, t, nv), &mut reduced, threads)?;
            x = reduced;
        }
        voxels.push(x);
    }
    let none = Best {
        score: -1.0,
        inverse: 0.0,
        atom: 0,
        inner: C32::default(),
    };
    let mut best = vec![none; items * hw];
    // Blocks run in parallel, each product on its share of the threads.
    let groups = threads_for(8 * job.atoms * k * items * hw, threads).min(blocks.len().max(1));
    let inner = (threads / groups).max(1);
    let widest = ATOMS * BLOCK.min(hw);
    let mut buffers = vec![vec![C32::default(); widest]; groups];
    for (c, atoms) in dict.chunks(job.chunk * t).enumerate() {
        let first = c * job.chunk;
        let fresh;
        let chunk = match held {
            Some(h) => &h.0[c],
            None => {
                fresh = Chunk::new(atoms, (t, k), adjoint.as_deref(), first, threads)?;
                &fresh
            }
        };
        let rows = chunk.inverse.len();
        let mut rest = &mut best[..];
        let mut tasks = Vec::with_capacity(blocks.len());
        for (&(_, _, nv), x) in blocks.iter().zip(&voxels) {
            let (block, after) = rest.split_at_mut(nv);
            tasks.push((x, block));
            rest = after;
        }
        let per_group = tasks.len().div_ceil(groups).max(1);
        let mut tasks = tasks.into_iter();
        let dealt: Vec<_> = buffers
            .iter_mut()
            .map(|b| (b, tasks.by_ref().take(per_group).collect::<Vec<_>>()))
            .collect();
        try_for_each_owned(dealt, groups, |(scores, tasks)| {
            for (x, best) in tasks {
                let nv = best.len();
                for (sub, inverse) in chunk.inverse[..rows].chunks(ATOMS).enumerate() {
                    let (at, n) = (sub * ATOMS, inverse.len());
                    let scores = &mut scores[..n * nv];
                    product(
                        &chunk.atoms[at * k..][..n * k],
                        x,
                        (n, k, nv),
                        scores,
                        inner,
                    )?;
                    keep(scores, inverse, first + at, best);
                }
            }
            Ok::<(), Error>(())
        })?;
    }
    let per_item = job.planes() * hw;
    for (v, (b, &size)) in best.iter().zip(&sizes).enumerate() {
        let (item, px) = (v / hw, v % hw);
        let maps = &mut out[item * per_item..][..per_item];
        let mut put = |plane: usize, z: C32| maps[plane * hw + px] = z;
        (0..q + 2).for_each(|p| put(p, NAN));
        put(q + 2, C32::default());
        put(q + 3, C32::new(kept as f32, 0.0));
        if size.is_nan() || size <= 0.0 || b.score.is_nan() || b.score <= 0.0 {
            continue;
        }
        for (p, value) in table[b.atom * q..][..q].iter().enumerate() {
            put(p, C32::new(*value, 0.0));
        }
        put(q, b.inner * (b.inverse * b.inverse));
        put(q + 1, C32::new(b.score / size.sqrt(), 0.0));
        put(q + 2, C32::new(1.0, 0.0));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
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

//! [`Match`] on host slices: the same chunked products as on the device, through the `linalg`
//! owners (mixing and Gram), which route to MKL under that feature.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, same};
use super::jobs::{Compress, Match};
use crate::core::error::{Error, Result};
use crate::kernels::linalg::eigh::{C64, Eigh};
use crate::kernels::linalg::gram::gram_threads;
use crate::kernels::linalg::mix::mix_threads;
use crate::kernels::linalg::{Planes, PlanesMut};
use multiversion::multiversion;

const NAN: C32 = C32::new(f32::NAN, f32::NAN);
/// Voxels of one matrix product.
const BLOCK: usize = 1024;

/// The `(T, K)` row-major basis of the `K` leading eigenvectors of `gram` (`(T, T)`), and the
/// share of the energy they keep.
pub(super) fn basis(gram: &[C64], t: usize, rule: Compress) -> Result<(Vec<C32>, usize, f64)> {
    let (mut lam, mut v) = (vec![0.0; t], vec![C64::default(); t * t]);
    Eigh::new(t).run(gram, &mut lam, &mut v)?;
    let (k, kept) = rule.rank(&lam);
    let out = (0..t)
        .flat_map(|row| (0..k).map(move |j| (row, t - 1 - j)))
        .map(|(row, col)| {
            let z = v[row * t + col];
            C32::new(z.re as f32, z.im as f32)
        })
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
        let mut atoms: Vec<C32> = dict.iter().map(C32::conj).collect();
        if let Some(vh) = adjoint {
            // `conj V`, `(T, K)`: the transpose of `V^H`.
            let v: Vec<C32> = (0..t * k).map(|i| vh[(i % k) * t + i / k]).collect();
            let mut reduced = vec![C32::default(); n * k];
            product(&atoms, &v, (n, t, k), &mut reduced, threads)?;
            atoms = reduced;
        }
        let mut inverse = Vec::with_capacity(n);
        for (i, row) in atoms.chunks_exact(k).enumerate() {
            let size: f32 = row.iter().map(|z| z.norm_sqr()).sum();
            if size.is_nan() || size <= 0.0 {
                return Err(Error::Value(format!(
                    "atom {} of the dictionary is zero",
                    first + i
                )));
            }
            inverse.push(1.0 / size.sqrt());
        }
        Ok(Chunk { atoms, inverse })
    }
}

pub fn run(
    s: &CpuSpace,
    job: &Match,
    (dict, table): (&[C32], &[f32]),
    y: &[C32],
    out: &mut [C32],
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
    let per_item = job.planes() * hw;
    for (item, series) in y.chunks_exact(n).enumerate() {
        for p0 in (0..hw).step_by(BLOCK) {
            let nv = BLOCK.min(hw - p0);
            let mut x: Vec<C32> = (series.chunks_exact(hw))
                .flat_map(|plane| plane[p0..p0 + nv].iter().copied())
                .collect();
            if let Some(vh) = &adjoint {
                let mut reduced = vec![C32::default(); k * nv];
                product(vh, &x, (k, t, nv), &mut reduced, threads)?;
                x = reduced;
            }
            let none = Best {
                score: -1.0,
                inverse: 0.0,
                atom: 0,
                inner: C32::default(),
            };
            let mut best = vec![none; nv];
            for (c, atoms) in dict.chunks(job.chunk * t).enumerate() {
                let first = c * job.chunk;
                let chunk = Chunk::new(atoms, (t, k), adjoint.as_deref(), first, threads)?;
                let rows = chunk.inverse.len();
                let mut scores = vec![C32::default(); rows * nv];
                product(&chunk.atoms, &x, (rows, k, nv), &mut scores, threads)?;
                keep(&scores, &chunk.inverse, first, &mut best);
            }
            let maps = &mut out[item * per_item..][..per_item];
            for (v, b) in best.iter().enumerate() {
                let size = x
                    .iter()
                    .skip(v)
                    .step_by(nv)
                    .map(|z| z.norm_sqr())
                    .sum::<f32>();
                let mut put = |plane: usize, z: C32| maps[plane * hw + p0 + v] = z;
                (0..q + 2).for_each(|p| put(p, NAN));
                put(q + 2, C32::default());
                put(q + 3, C32::new(kept as f32, 0.0));
                if size.is_nan() || size <= 0.0 {
                    continue;
                }
                for (p, value) in table[b.atom * q..][..q].iter().enumerate() {
                    put(p, C32::new(*value, 0.0));
                }
                put(q, b.inner * (b.inverse * b.inverse));
                put(q + 1, C32::new(b.score / size.sqrt(), 0.0));
                put(q + 2, C32::new(1.0, 0.0));
            }
        }
    }
    Ok(())
}

//! [`Match`] on the device: chunks of atoms against blocks of voxels by cuBLAS, over a workspace
//! that does not grow with the dictionary.

use super::super::runtime::cublas;
use super::fit::MODULE;
use super::{Arg, CudaSpace, DevVector, DevWeights, Launch, u};
use crate::core::error::{Error, Result};
use crate::kernels::linalg::eigh::C64;
use crate::solvers::fit::{Compress, Match, gram_basis};

/// Voxels of one matrix product.
const BLOCK_V: usize = 4096;

/// The device addresses of one solve's scratch.
struct Scratch {
    atoms: u64,
    reduced: u64,
    voxels: u64,
    projected: u64,
    scores: u64,
    inverse: u64,
    best: u64,
    flag: u64,
    basis: u64,
    adjoint: u64,
    gram: u64,
    part: u64,
    blas: u64,
}

impl CudaSpace {
    fn match_scratch(&self, job: &Match, voxels: usize) -> Result<Scratch> {
        let (t, c) = (job.samples, job.chunk);
        let full = job.compress != Compress::None;
        let own = |n: usize| self.take(if full { n } else { 0 });
        Ok(Scratch {
            atoms: self.take(8 * c * t)?,
            reduced: own(8 * c * t)?,
            voxels: self.take(8 * voxels * t)?,
            projected: own(8 * voxels * t)?,
            scores: self.take(8 * c * voxels)?,
            inverse: self.take(4 * c)?,
            best: self.take(24 * voxels)?,
            flag: self.take(4)?,
            basis: own(8 * t * t)?,
            adjoint: own(8 * t * t)?,
            gram: own(16 * t * t)?,
            part: own(8 * t * t)?,
            blas: self.take(cublas::WORK_BYTES)?,
        })
    }

    fn fit_run(&self, name: &str, n: usize, rows: usize, args: &mut [Arg]) -> Result<()> {
        self.run_in(&MODULE, name, (n, rows), args)
    }

    /// The leading eigenvectors of the dictionary's Gram, uploaded as `V` and `V^H`.
    fn match_basis(&self, l: &Launch, job: &Match, dict: u64, w: &Scratch) -> Result<(usize, f64)> {
        let t = job.samples;
        l.zero(w.gram, 16 * t * t)?;
        for first in (0..job.atoms).step_by(job.chunk) {
            let n = job.chunk.min(job.atoms - first);
            let d = dict + 8 * (first * t) as u64;
            let mut a = [Arg::P(d), Arg::P(w.atoms), u(t), Arg::L(n as u64)];
            self.fit_run("ft_atoms", n, t, &mut a)?;
            cublas::cgemm(
                l,
                self.ordinal,
                (t, t, n),
                (d, t),
                (w.atoms, n),
                (w.part, t),
                w.blas,
            )?;
            let mut a = [Arg::P(w.part), Arg::P(w.gram), Arg::L((t * t) as u64)];
            self.fit_run("ft_add", t * t, 1, &mut a)?;
        }
        // Column-major `G[u, t]`: the row-major conjugate, which is its transpose.
        let host: Vec<f64> = l.read(w.gram, 2 * t * t)?;
        let gram: Vec<C64> = (0..t * t)
            .map(|k| {
                let at = (k % t) * t + k / t;
                C64::new(host[2 * at], host[2 * at + 1])
            })
            .collect();
        let (v, k, kept) = gram_basis(&gram, t, job.compress)?;
        // `v` is row-major `(T, K)`; cuBLAS reads columns.
        let mut columns = v.clone();
        let mut adjoint = v.clone();
        for row in 0..t {
            for j in 0..k {
                columns[j * t + row] = v[row * k + j];
                adjoint[row * k + j] = v[row * k + j].conj();
            }
        }
        l.upload(w.basis, &columns)?;
        l.upload(w.adjoint, &adjoint)?;
        Ok((k, kept))
    }

    pub(super) fn match_dev(
        &self,
        job: &Match,
        (dict, table): (&DevVector, &DevWeights),
        y: &DevVector,
        planes: &DevVector,
    ) -> Result<()> {
        let (t, hw) = (job.samples, job.h_w);
        super::same("series", y.len, self.items * t * hw)?;
        super::same("dictionary", dict.len, job.atoms * t)?;
        super::same("table", table.len, job.atoms * job.columns)?;
        super::same("planes", planes.len, self.items * job.planes() * hw)?;
        let voxels = BLOCK_V.min(hw);
        let w = self.match_scratch(job, voxels)?;
        let Some(l) = &self.l else {
            return Ok(());
        };
        let (k, kept) = match job.compress {
            Compress::None => (t, 1.0),
            _ => self.match_basis(l, job, dict.ptr, &w)?,
        };
        let compressed = job.compress != Compress::None;
        l.zero(w.flag, 4)?;
        for item in 0..self.items {
            for p0 in (0..hw).step_by(voxels) {
                let nv = voxels.min(hw - p0);
                let series = y.ptr + 8 * (item * t * hw) as u64;
                let mut a = [
                    Arg::P(series),
                    Arg::P(w.voxels),
                    u(t),
                    Arg::L(hw as u64),
                    Arg::L(p0 as u64),
                    u(nv),
                ];
                self.fit_run("ft_gather", nv, t, &mut a)?;
                let x = if compressed {
                    let shape = (k, nv, t);
                    let (a, x) = ((w.adjoint, k), (w.voxels, t));
                    cublas::cgemm(l, self.ordinal, shape, a, x, (w.projected, k), w.blas)?;
                    w.projected
                } else {
                    w.voxels
                };
                for first in (0..job.atoms).step_by(job.chunk) {
                    let n = job.chunk.min(job.atoms - first);
                    let d = dict.ptr + 8 * (first * t) as u64;
                    let mut a = [Arg::P(d), Arg::P(w.atoms), u(t), Arg::L(n as u64)];
                    self.fit_run("ft_atoms", n, t, &mut a)?;
                    let atoms = if compressed {
                        let (a, v) = ((w.atoms, n), (w.basis, t));
                        cublas::cgemm(l, self.ordinal, (n, k, t), a, v, (w.reduced, n), w.blas)?;
                        w.reduced
                    } else {
                        w.atoms
                    };
                    let mut a = [
                        Arg::P(atoms),
                        Arg::P(w.inverse),
                        Arg::P(w.flag),
                        u(k),
                        Arg::L(n as u64),
                    ];
                    self.fit_run("ft_norms", n, 1, &mut a)?;
                    let (a, b) = ((atoms, n), (x, k));
                    cublas::cgemm(l, self.ordinal, (n, nv, k), a, b, (w.scores, n), w.blas)?;
                    let mut a = [
                        Arg::P(w.scores),
                        Arg::P(w.inverse),
                        Arg::P(w.best),
                        Arg::L(n as u64),
                        Arg::L(first as u64),
                        u(nv),
                    ];
                    self.fit_run("ft_best", nv, 1, &mut a)?;
                }
                let out = planes.ptr + 8 * (item * job.planes() * hw) as u64;
                let mut a = [
                    Arg::P(w.best),
                    Arg::P(x),
                    Arg::P(table.ptr),
                    Arg::P(out),
                    u(k),
                    u(job.columns),
                    Arg::L(hw as u64),
                    Arg::L(p0 as u64),
                    Arg::F(kept as f32),
                    u(nv),
                ];
                self.fit_run("ft_picked", nv, 1, &mut a)?;
            }
        }
        let flag: Vec<f32> = l.read(w.flag, 1)?;
        if flag[0] != 0.0 {
            return Err(Error::Value("an atom of the dictionary is zero".into()));
        }
        Ok(())
    }
}

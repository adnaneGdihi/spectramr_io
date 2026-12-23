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

/// The device addresses of one match's scratch.
pub struct Scratch {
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
    /// `atoms` and `inverse` hold the whole dictionary, prepared.
    whole: bool,
}

impl CudaSpace {
    /// Atoms of one chunk, and every item's voxels and their best atoms: the dictionary is
    /// prepared once and never held whole.
    pub(super) fn match_scratch(&self, job: &Match) -> Result<Scratch> {
        self.scratch(job, job.chunk, false)
    }

    /// Scratch that holds every atom conjugated with its inverse norm, for matching one
    /// dictionary again and again; a zero atom is the caller's to refuse. No compression.
    pub(super) fn match_held(&self, job: &Match, dict: &DevVector) -> Result<Scratch> {
        let w = self.scratch(job, job.atoms, true)?;
        super::same("dictionary", dict.len, job.atoms * job.samples)?;
        if let Some(l) = &self.l {
            l.zero(w.flag, 4)?;
            for first in (0..job.atoms).step_by(job.chunk) {
                let (t, n) = (job.samples, job.chunk.min(job.atoms - first));
                let (atoms, inverse) = (
                    w.atoms + 8 * (first * t) as u64,
                    w.inverse + 4 * first as u64,
                );
                let d = dict.ptr + 8 * (first * t) as u64;
                let mut a = [Arg::P(d), Arg::P(atoms), u(t), Arg::L(n as u64)];
                self.fit_run("ft_atoms", n, t, &mut a)?;
                let mut a = [
                    Arg::P(atoms),
                    Arg::P(atoms),
                    Arg::P(inverse),
                    Arg::P(w.flag),
                    u(t),
                    u(t),
                    Arg::L(n as u64),
                ];
                self.fit_run("ft_norms", n, 1, &mut a)?;
            }
            self.refuse_zero_atoms(l, &w)?;
        }
        Ok(w)
    }

    fn scratch(&self, job: &Match, held: usize, whole: bool) -> Result<Scratch> {
        let (t, c) = (job.samples, job.chunk);
        let full = job.compress != Compress::None;
        let voxels = self.items * job.h_w;
        let own = |n: usize| self.take(if full { n } else { 0 });
        Ok(Scratch {
            atoms: self.take(8 * held * t)?,
            reduced: own(8 * c * t)?,
            voxels: self.take(8 * voxels * t)?,
            projected: own(8 * voxels * t)?,
            scores: self.take(8 * c * BLOCK_V.min(job.h_w))?,
            inverse: self.take(4 * held)?,
            whole,
            best: self.take(24 * voxels)?,
            flag: self.take(4)?,
            basis: own(8 * t * t)?,
            adjoint: own(8 * t * t)?,
            gram: own(16 * t * t)?,
            part: own(8 * t * t)?,
            blas: self.take(cublas::WORK_BYTES)?,
        })
    }

    fn refuse_zero_atoms(&self, l: &Launch, w: &Scratch) -> Result<()> {
        match l.read::<f32>(w.flag, 1)?[0] == 0.0 {
            true => Ok(()),
            false => Err(Error::Value("an atom of the dictionary is zero".into())),
        }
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

    /// [`CudaSpace::match_in`] over its own scratch, then the refusal of a zero atom: a host
    /// read, so for a setup or a last step.
    pub(super) fn match_dev(
        &self,
        job: &Match,
        atoms: (&DevVector, &DevWeights),
        y: &DevVector,
        planes: &DevVector,
    ) -> Result<()> {
        let w = self.match_scratch(job)?;
        self.match_in(&w, job, atoms, y, planes)?;
        match &self.l {
            Some(l) => self.refuse_zero_atoms(l, &w),
            None => Ok(()),
        }
    }

    /// The match over scratch already held; nothing is allocated, and without compression nothing
    /// is read on the host.
    pub(super) fn match_in(
        &self,
        w: &Scratch,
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
        let Some(l) = &self.l else {
            return Ok(());
        };
        let (k, kept) = match job.compress {
            Compress::None => (t, 1.0),
            _ => self.match_basis(l, job, dict.ptr, w)?,
        };
        let compressed = job.compress != Compress::None;
        // The voxel blocks: their first column in the raw and projected buffers, and width.
        let blocks: Vec<(usize, usize, usize)> = (0..self.items)
            .flat_map(|item| {
                let width = BLOCK_V.min(hw);
                (0..hw)
                    .step_by(width)
                    .map(move |p0| (item, p0, width.min(hw - p0)))
            })
            .collect();
        for &(item, p0, nv) in &blocks {
            let at = 8 * (item * hw + p0) as u64;
            let series = y.ptr + 8 * (item * t * hw) as u64;
            let raw = w.voxels + at * t as u64;
            let mut a = [
                Arg::P(series),
                Arg::P(raw),
                u(t),
                Arg::L(hw as u64),
                Arg::L(p0 as u64),
                u(nv),
            ];
            self.fit_run("ft_gather", nv, t, &mut a)?;
            if compressed {
                let (a, x) = ((w.adjoint, k), (raw, t));
                let out = (w.projected + at * k as u64, k);
                cublas::cgemm(l, self.ordinal, (k, nv, t), a, x, out, w.blas)?;
            }
        }
        l.zero(w.flag, 4)?;
        for first in (0..job.atoms).step_by(job.chunk) {
            let n = job.chunk.min(job.atoms - first);
            let d = dict.ptr + 8 * (first * t) as u64;
            let (mut atoms, mut inverse) = (w.atoms, w.inverse);
            if w.whole {
                (atoms, inverse) = (atoms + 8 * (first * t) as u64, inverse + 4 * first as u64);
            } else {
                let mut a = [Arg::P(d), Arg::P(w.atoms), u(t), Arg::L(n as u64)];
                self.fit_run("ft_atoms", n, t, &mut a)?;
                if compressed {
                    let (a, v) = ((w.atoms, n), (w.basis, t));
                    cublas::cgemm(l, self.ordinal, (n, k, t), a, v, (w.reduced, n), w.blas)?;
                    atoms = w.reduced;
                }
                let mut a = [
                    Arg::P(atoms),
                    Arg::P(w.atoms),
                    Arg::P(inverse),
                    Arg::P(w.flag),
                    u(k),
                    u(t),
                    Arg::L(n as u64),
                ];
                self.fit_run("ft_norms", n, 1, &mut a)?;
            }
            for &(item, p0, nv) in &blocks {
                let at = (item * hw + p0) as u64;
                let x = match compressed {
                    true => w.projected + 8 * at * k as u64,
                    false => w.voxels + 8 * at * t as u64,
                };
                let (a, b) = ((atoms, n), (x, k));
                cublas::cgemm(l, self.ordinal, (n, nv, k), a, b, (w.scores, n), w.blas)?;
                let mut a = [
                    Arg::P(w.scores),
                    Arg::P(inverse),
                    Arg::P(w.best + 24 * at),
                    Arg::L(n as u64),
                    Arg::L(first as u64),
                    u(nv),
                ];
                self.fit_run("ft_best", nv, 1, &mut a)?;
            }
        }
        for &(item, p0, nv) in &blocks {
            let at = (item * hw + p0) as u64;
            let out = planes.ptr + 8 * (item * job.planes() * hw) as u64;
            let mut a = [
                Arg::P(w.best + 24 * at),
                Arg::P(w.voxels + 8 * at * t as u64),
                Arg::P(table.ptr),
                Arg::P(out),
                u(t),
                u(job.columns),
                Arg::L(hw as u64),
                Arg::L(p0 as u64),
                Arg::F(kept as f32),
                u(nv),
            ];
            self.fit_run("ft_picked", nv, 1, &mut a)?;
        }
        Ok(())
    }
}

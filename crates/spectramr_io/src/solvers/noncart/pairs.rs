//! The normal operator of a segmented off-resonance forward by a Toeplitz kernel for each pair of
//! segments: what a call gives, which kernels it needs, and the host's half.

use super::transform::{Spec, distinct, over, rows};
use crate::core::error::Result;
use crate::kernels::nufft::toeplitz::khats;
use crate::kernels::nufft::toeplitz_tiles::{Tiled, pair_list};
use crate::solvers::space::{C32, Lead, Space};
use crate::solvers::space_cpu::{CpuSpace, CpuVector};

/// The most segments the kernels serve; the device's `nc_mix` holds them in arrays of this length.
pub const MOST: usize = 16;

/// The most bytes of kernels a call holds.
const BYTES: usize = 1 << 30;

/// `sum_l b_l(t) N p_l` as the caller has it.
pub struct Segmented<'a> {
    pub l: usize,
    /// `(maps, l, M)`: the interpolators of each field map, and how the maps are shared.
    pub b: &'a [C32],
    pub map: Lead,
    /// `(items, frames, l, h, w)`.
    pub phase: &'a [C32],
}

/// The distinct `(trajectory, weights, field map)` of a call, each with its own kernels.
pub struct Keys {
    pub of: Vec<(usize, usize, usize)>,
    /// The key of each block.
    pub kernel: Vec<usize>,
    /// Coil planes of a block.
    pub planes: usize,
}

impl Keys {
    pub fn new<S: Space + ?Sized>(spec: &Spec<S>, map: Lead) -> Self {
        let (blocks, planes) = match map == Lead::ONE {
            true => spec.blocks(),
            false => (spec.items * spec.frames, spec.coils),
        };
        let (of, kernel) = distinct(blocks, |b| {
            let (t, w) = spec.at(b);
            (t, w, map.at(b / spec.frames, b % spec.frames))
        });
        Keys { of, kernel, planes }
    }

    /// Whether `l` segments' kernels stay within the limits.
    pub fn fit(&self, l: usize, (h, w): (usize, usize)) -> bool {
        l <= MOST && self.of.len() * l * (l + 1) * 16 * h * w <= BYTES
    }
}

pub struct CpuSegments {
    kernels: Vec<Tiled>,
    keys: Keys,
    phase: Vec<C32>,
    /// Elements of the phases of one image, and its coils.
    each: usize,
    coils: usize,
}

impl CpuSpace<'_> {
    pub(super) fn pair_kernels(
        &self,
        spec: &Spec<Self>,
        by: &Segmented,
        keys: Keys,
    ) -> Result<CpuSegments> {
        let (threads, m, l) = (self.threads(), spec.m, by.l);
        let list = pair_list(l);
        let kernels = keys.of.iter().map(|&(t, w, k)| {
            let root = &spec.root.0.get()[m * w..m * (w + 1)];
            let weights: Vec<f32> = root.iter().map(|v| v * v).collect();
            let sample = |i: usize, c: &mut [C32]| {
                let of = |q: usize| &by.b[(k * l + q) * m..][..m];
                for ((c, p), q) in c.iter_mut().zip(of(list[i].0)).zip(of(list[i].1)) {
                    *c = p.conj() * q;
                }
            };
            let traj = rows(spec.traj, t, m);
            let k = khats(spec.geo, traj, Some(&weights), list.len(), sample, threads)?;
            Ok(Tiled::new(spec.geo.image, l, |i| &k[i][..], threads))
        });
        Ok(CpuSegments {
            kernels: kernels.collect::<Result<_>>()?,
            keys,
            phase: by.phase.to_vec(),
            each: l * spec.geo.image_len(),
            coils: spec.coils,
        })
    }

    pub(super) fn by_pairs(
        &self,
        t: &CpuSegments,
        x: &CpuVector,
        out: &mut CpuVector,
    ) -> Result<()> {
        let (x, y) = (x.get(), out.get_mut()?);
        let (blocks, planes) = (t.keys.kernel.len(), t.keys.planes);
        let hw = x.len() / (blocks * planes).max(1);
        over(
            (blocks, planes),
            self.threads(),
            (x, hw),
            (y, hw),
            |at, x, y, n| {
                let phase = |i: usize| Some(&t.phase[(at + i) / t.coils * t.each..][..t.each]);
                t.kernels[t.keys.kernel[at / planes]].apply(phase, x, y, n)
            },
        )
    }
}

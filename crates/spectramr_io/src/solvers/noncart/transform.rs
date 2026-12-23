//! The NUFFT a non-Cartesian operator runs on: what a backend adds to [`Space`] and its host half.
//! Data off the grid is `(items, frames, coils, M)`, coil images `(items, frames, coils, h, w)`.
//! A *block* is what one trajectory and one set of weights serve: everything when both are shared,
//! else one `(item, frame)`.

use super::super::space::{C32, Lead, Space};
use super::super::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use crate::core::error::Result;
use crate::core::scoped_par::try_for_each_run;
use crate::kernels::nufft::toeplitz::khats;
use crate::kernels::nufft::toeplitz_tiles::{Tiled, pairs};
use crate::kernels::nufft::{Geometry, Plan, Toeplitz, adjoint_into, forward_into, pipe_dcf_into};

/// What fixes a [`Ops::Transform`].
pub struct Spec<'a, S: Space + ?Sized> {
    pub geo: Geometry,
    /// `(lead, 2, M)` radians per voxel, row 0 on the image's first axis.
    pub traj: &'a S::Weights,
    pub traj_lead: Lead,
    /// `(lead, M)`, the square root of the weight of the squared error of each sample.
    pub root: (&'a S::Weights, Lead),
    pub items: usize,
    pub frames: usize,
    pub coils: usize,
    pub m: usize,
    /// Whether to build the Toeplitz kernels of the normal operator.
    pub kernels: bool,
}

impl<S: Space + ?Sized> Spec<'_, S> {
    fn shared(&self) -> bool {
        self.traj_lead == Lead::ONE && self.root.1 == Lead::ONE
    }

    /// The blocks and the coil planes of each.
    pub fn blocks(&self) -> (usize, usize) {
        let all = self.items * self.frames;
        if self.shared() {
            (1, all * self.coils)
        } else {
            (all, self.coils)
        }
    }

    /// The distinct trajectory and weights of the blocks, each with one Toeplitz kernel, and the
    /// place of every block's in them.
    pub fn distinct(&self) -> (Vec<(usize, usize)>, Vec<usize>) {
        let mut pairs = Vec::new();
        let place = |b| {
            let p = self.at(b);
            pairs.iter().position(|q| *q == p).unwrap_or_else(|| {
                pairs.push(p);
                pairs.len() - 1
            })
        };
        let of = (0..self.blocks().0).map(place).collect();
        (pairs, of)
    }

    /// The trajectory and the weights of block `b`.
    pub fn at(&self, b: usize) -> (usize, usize) {
        let (i, f) = (b / self.frames, b % self.frames);
        (self.traj_lead.at(i, f), self.root.1.at(i, f))
    }
}

pub trait Ops: super::super::fit::Ops {
    /// The plans (and kernels) of one call.
    type Transform;
    /// The Toeplitz kernels of a segmented off-resonance operator.
    type Segments;

    fn transform(&self, spec: &Spec<Self>) -> Result<Self::Transform>;
    /// `y = N x` over the coil images, or `y = N^H x` over the samples when `adjoint`.
    fn nufft(
        &self,
        t: &mut Self::Transform,
        adjoint: bool,
        x: &Self::Vector,
        y: &mut Self::Vector,
    ) -> Result<()>;
    /// `out = N^H W N x` over the coil images, by the Toeplitz kernels.
    fn toeplitz(
        &self,
        t: &mut Self::Transform,
        x: &Self::Vector,
        out: &mut Self::Vector,
    ) -> Result<()>;
    /// The kernels and the phases of [`Ops::segmented`]: `b` is `(l, M)` and `phase`
    /// `(items, frames, l, h, w)`.
    fn segments(
        &self,
        spec: &Spec<Self>,
        l: usize,
        b: &[C32],
        phase: &[C32],
    ) -> Result<Self::Segments>;
    /// `out = sum_{l m} conj(p_l) N^H (W conj(b_l) b_m) N (p_m x)` over the coil images: the normal
    /// operator of `sum_m b_m N p_m`, by a Toeplitz kernel for each pair.
    fn segmented(
        &self,
        t: &mut Self::Segments,
        x: &Self::Vector,
        out: &mut Self::Vector,
    ) -> Result<()>;
    /// The square root of the Pipe-Menon density weights of each trajectory, `(T, M)`.
    fn density(&self, spec: &Spec<Self>, iterations: usize) -> Result<Self::Weights>;
    /// `x = values`, in a method's setup only.
    fn load(&self, values: &[C32], x: &mut Self::Vector) -> Result<()>;
}

pub struct CpuTransform {
    plans: Vec<Plan>,
    khat: Vec<Tiled>,
    /// The kernel of each block.
    kernel: Vec<usize>,
    /// The trajectory of each block.
    of: Vec<usize>,
    image: (usize, usize),
    planes: usize,
    m: usize,
}

pub struct CpuSegments {
    /// Of each block.
    kernels: Vec<Tiled>,
    phase: Vec<C32>,
    /// Elements of the phases of one image, coils of one and coil planes of a block.
    each: usize,
    coils: usize,
    planes: usize,
}

/// The `(l, m)` of each kernel of `segments`, in the order of [`pairs`].
pub fn pair_list(segments: usize) -> Vec<(usize, usize)> {
    (0..segments)
        .flat_map(|l| (l..segments).map(move |m| (l, m)))
        .collect()
}

impl CpuTransform {
    /// `f(block, planes of x, planes of y, threads)` over all planes, `from` elements to `to`: the
    /// threads share the planes, or work inside one plane after the other where they are more.
    fn each(
        &self,
        threads: usize,
        (x, from): (&[C32], usize),
        (y, to): (&mut [C32], usize),
        f: impl Fn(usize, &[C32], &mut [C32], usize) -> Result<()> + Sync,
    ) -> Result<()> {
        let p = self.planes;
        if self.of.len() * p < threads || to == 0 {
            return (0..self.of.len()).try_for_each(|b| {
                f(
                    b,
                    &x[b * p * from..][..p * from],
                    &mut y[b * p * to..][..p * to],
                    threads,
                )
            });
        }
        try_for_each_run(y, to, threads, |first, run| {
            let (mut at, mut rest) = (first, run);
            while !rest.is_empty() {
                let n = (p - at % p).min(rest.len() / to);
                let (now, later) = rest.split_at_mut(n * to);
                f(at / p, &x[at * from..][..n * from], now, 1)?;
                (at, rest) = (at + n, later);
            }
            Ok(())
        })
    }
}

/// `traj` `(T, 2, M)` as its rows.
fn rows<'a>(traj: &'a CpuWeights, t: usize, m: usize) -> (&'a [f32], &'a [f32]) {
    traj.get()[2 * m * t..2 * m * (t + 1)].split_at(m)
}

impl<'a> Ops for CpuSpace<'a> {
    type Transform = CpuTransform;
    type Segments = CpuSegments;

    fn transform(&self, spec: &Spec<Self>) -> Result<CpuTransform> {
        let (threads, m) = (self.threads(), spec.m);
        let count = spec.traj_lead.items * spec.traj_lead.frames;
        let plans = (0..count)
            .map(|t| {
                let (k0, k1) = rows(spec.traj, t, m);
                Plan::new(spec.geo, k0, k1, threads)
            })
            .collect::<Result<Vec<_>>>()?;
        let (blocks, planes) = spec.blocks();
        let of: Vec<usize> = (0..blocks).map(|b| spec.at(b).0).collect();
        let (pairs, kernel) = spec.distinct();
        let mut khat = Vec::new();
        for (t, w) in pairs.into_iter().filter(|_| spec.kernels) {
            let weights: Vec<f32> = (spec.root.0.get()[m * w..m * (w + 1)].iter())
                .map(|v| v * v)
                .collect();
            let (k0, k1) = rows(spec.traj, t, m);
            let k = Toeplitz::new(spec.geo, k0, k1, Some(&weights), threads)?;
            khat.push(Tiled::new(spec.geo.image, 1, |_| k.khat(), threads));
        }
        Ok(CpuTransform {
            plans,
            khat,
            kernel,
            of,
            image: spec.geo.image,
            planes,
            m,
        })
    }

    fn nufft(
        &self,
        t: &mut CpuTransform,
        adjoint: bool,
        x: &CpuVector<'a>,
        y: &mut CpuVector<'a>,
    ) -> Result<()> {
        let (hw, m) = (t.image.0 * t.image.1, t.m);
        let (from, to) = if adjoint { (m, hw) } else { (hw, m) };
        t.each(
            self.threads(),
            (x.get(), from),
            (y.get_mut()?, to),
            |b, x, y, n| {
                let plan = &t.plans[t.of[b]];
                if adjoint {
                    adjoint_into(plan, x, None, y, n)
                } else {
                    forward_into(plan, x, y, n)
                }
            },
        )
    }

    fn toeplitz(
        &self,
        t: &mut CpuTransform,
        x: &CpuVector<'a>,
        out: &mut CpuVector<'a>,
    ) -> Result<()> {
        let hw = t.image.0 * t.image.1;
        t.each(
            self.threads(),
            (x.get(), hw),
            (out.get_mut()?, hw),
            |b, x, y, n| t.khat[t.kernel[b]].apply(|_| None, x, y, n),
        )
    }

    fn segments(
        &self,
        spec: &Spec<Self>,
        l: usize,
        b: &[C32],
        phase: &[C32],
    ) -> Result<CpuSegments> {
        let (threads, m) = (self.threads(), spec.m);
        let (blocks, planes) = spec.blocks();
        let list = pair_list(l);
        let kernels = (0..blocks).map(|block| {
            let (t, w) = spec.at(block);
            let root = &spec.root.0.get()[m * w..m * (w + 1)];
            let weights: Vec<f32> = root.iter().map(|v| v * v).collect();
            let sample = |i: usize, c: &mut [C32]| {
                let (p, q) = list[i];
                let of = |l: usize| &b[l * m..][..m];
                for ((c, p), q) in c.iter_mut().zip(of(p)).zip(of(q)) {
                    *c = p.conj() * q;
                }
            };
            let traj = rows(spec.traj, t, m);
            let k = khats(spec.geo, traj, Some(&weights), pairs(l), sample, threads)?;
            Ok(Tiled::new(spec.geo.image, l, |i| &k[i][..], threads))
        });
        Ok(CpuSegments {
            kernels: kernels.collect::<Result<_>>()?,
            phase: phase.to_vec(),
            each: l * spec.geo.image_len(),
            coils: spec.coils,
            planes,
        })
    }

    fn segmented(
        &self,
        t: &mut CpuSegments,
        x: &CpuVector<'a>,
        out: &mut CpuVector<'a>,
    ) -> Result<()> {
        let (x, out) = (x.get(), out.get_mut()?);
        let n = x.len() / t.kernels.len();
        for (b, k) in t.kernels.iter().enumerate() {
            let phase = |i: usize| {
                let image = (b * t.planes + i) / t.coils;
                Some(&t.phase[image * t.each..][..t.each])
            };
            k.apply(
                phase,
                &x[b * n..][..n],
                &mut out[b * n..][..n],
                self.threads(),
            )?;
        }
        Ok(())
    }

    fn density(&self, spec: &Spec<Self>, iterations: usize) -> Result<CpuWeights<'a>> {
        let m = spec.m;
        let count = spec.traj_lead.items * spec.traj_lead.frames;
        let mut out = vec![0.0; count * m];
        for (t, row) in out.chunks_mut(m).enumerate() {
            let (k0, k1) = rows(spec.traj, t, m);
            let plan = Plan::new(spec.geo, k0, k1, self.threads())?;
            pipe_dcf_into(&plan, k0, k1, iterations, row)?;
            row.iter_mut().for_each(|v| *v = v.sqrt());
        }
        Ok(CpuWeights::Own(out))
    }

    fn load(&self, values: &[C32], x: &mut CpuVector<'a>) -> Result<()> {
        x.get_mut()?.copy_from_slice(values);
        Ok(())
    }
}

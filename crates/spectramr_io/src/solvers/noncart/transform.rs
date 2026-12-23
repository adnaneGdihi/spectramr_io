//! The NUFFT a non-Cartesian operator runs on: what a backend adds to [`Space`] and its host half.
//! Data off the grid is `(items, frames, coils, M)`, coil images `(items, frames, coils, h, w)`.
//! A *block* is what one trajectory and one set of weights serve: everything when both are shared,
//! else one `(item, frame)`.

use super::super::space::{C32, Lead, Space};
use super::super::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use crate::core::error::Result;
use crate::kernels::nufft::{
    Geometry, Plan, Toeplitz, adjoint_into, apply_khat_into, forward_into, pipe_dcf_into,
};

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
        let one = Lead {
            items: 1,
            frames: 1,
        };
        self.traj_lead == one && self.root.1 == one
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

    /// The trajectory and the weights of block `b`.
    pub fn at(&self, b: usize) -> (usize, usize) {
        let (i, f) = (b / self.frames, b % self.frames);
        (self.traj_lead.at(i, f), self.root.1.at(i, f))
    }
}

pub trait Ops: Space {
    /// The plans (and kernels) of one call.
    type Transform;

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
    /// The square root of the Pipe-Menon density weights of each trajectory, `(T, M)`.
    fn density(&self, spec: &Spec<Self>, iterations: usize) -> Result<Self::Weights>;
    /// Every element of `x` to 1.
    fn ones(&self, x: &mut Self::Vector) -> Result<()>;
    /// The weights on the host, in a method's setup only; `None` while measuring.
    fn host_values(&self, w: &Self::Weights) -> Result<Option<Vec<f32>>>;
    /// `x = values`, in a method's setup only.
    fn load(&self, values: &[C32], x: &mut Self::Vector) -> Result<()>;
}

pub struct CpuTransform {
    plans: Vec<Plan>,
    khat: Vec<Vec<C32>>,
    /// The trajectory of each block.
    of: Vec<usize>,
    image: (usize, usize),
    planes: usize,
    m: usize,
}

/// `traj` `(T, 2, M)` as its rows.
fn rows<'a>(traj: &'a CpuWeights, t: usize, m: usize) -> (&'a [f32], &'a [f32]) {
    traj.get()[2 * m * t..2 * m * (t + 1)].split_at(m)
}

impl<'a> Ops for CpuSpace<'a> {
    type Transform = CpuTransform;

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
        let mut khat = Vec::new();
        for b in 0..if spec.kernels { blocks } else { 0 } {
            let (t, w) = spec.at(b);
            let weights: Vec<f32> = (spec.root.0.get()[m * w..m * (w + 1)].iter())
                .map(|v| v * v)
                .collect();
            let (k0, k1) = rows(spec.traj, t, m);
            khat.push(Toeplitz::new(spec.geo, k0, k1, Some(&weights), threads)?.into_khat());
        }
        Ok(CpuTransform {
            plans,
            khat,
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
        let out = y.get_mut()?;
        for (b, &k) in t.of.iter().enumerate() {
            let x = &x.get()[b * t.planes * from..][..t.planes * from];
            let out = &mut out[b * t.planes * to..][..t.planes * to];
            if adjoint {
                adjoint_into(&t.plans[k], x, None, out, self.threads())?;
            } else {
                forward_into(&t.plans[k], x, out, self.threads())?;
            }
        }
        Ok(())
    }

    fn toeplitz(
        &self,
        t: &mut CpuTransform,
        x: &CpuVector<'a>,
        out: &mut CpuVector<'a>,
    ) -> Result<()> {
        let n = t.planes * t.image.0 * t.image.1;
        let out = out.get_mut()?;
        for (b, khat) in t.khat.iter().enumerate() {
            let x = &x.get()[b * n..][..n];
            apply_khat_into(t.image, khat, x, &mut out[b * n..][..n], self.threads())?;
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

    fn ones(&self, x: &mut CpuVector<'a>) -> Result<()> {
        x.get_mut()?.fill(C32::new(1.0, 0.0));
        Ok(())
    }

    fn host_values(&self, w: &CpuWeights<'a>) -> Result<Option<Vec<f32>>> {
        Ok(Some(w.get().to_vec()))
    }

    fn load(&self, values: &[C32], x: &mut CpuVector<'a>) -> Result<()> {
        x.get_mut()?.copy_from_slice(values);
        Ok(())
    }
}

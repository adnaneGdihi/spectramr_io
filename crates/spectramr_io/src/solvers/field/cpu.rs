//! [`Ops`] on host slices; `field.cu` holds the same arithmetic.

use super::cpu_moments::{self, coord};
use super::kernels::{self, Kernel};
use super::{Dims, Exps, Ops, Pixel, Remap, voxels};
use crate::core::error::Result;
use crate::core::scoped_par::{threads_for, try_for_each_owned};
use crate::kernels::fft::{Conv, Dir, transform_inplace, transform_threads};
use crate::solvers::space::{C32, Coef, Lead, Space};
use crate::solvers::space_cpu::{CpuScalars, CpuSpace, CpuVector, CpuWeights, same};
use std::f64::consts::PI;

#[path = "cpu_lattice.rs"]
pub(super) mod lattice;

/// The source index of destination index `q` of one axis, none where it pads.
fn index(mode: Remap, a: usize, from: Dims, q: usize) -> Option<usize> {
    let n = from[a];
    match mode {
        Remap::Mirror => Some(q.min(2 * n - 1 - q)),
        Remap::Pad(pad) => q.checked_sub(pad[a]).filter(|&p| p < n),
        Remap::Crop(pad) => Some(q + pad[a]),
    }
}

pub(super) fn wrap(v: f64) -> f64 {
    v - 2.0 * PI * ((v + PI) / (2.0 * PI)).floor()
}

fn arg(z: C32) -> f64 {
    f64::from(z.im).atan2(f64::from(z.re))
}

/// `coord^e` of every index of the three axes.
fn powers(d: Dims, e: Exps) -> [Vec<f64>; 3] {
    [0, 1, 2].map(|a| {
        (0..d[a])
            .map(|q| coord(q, d[a]).powi(e[a] as i32))
            .collect()
    })
}

impl CpuSpace<'_> {
    /// `f(item, element, y)` over every element of `y`, `n` per item.
    fn elements(&self, y: &mut CpuVector, f: impl Fn(usize, usize) -> C32 + Sync) -> Result<()> {
        let y = y.get_mut()?;
        let n = self.per_item(y.len())?;
        self.each(y, |i, at, chunk| {
            for (k, v) in chunk.iter_mut().enumerate() {
                *v = f(i, at + k - i * n);
            }
        })
    }

    fn volume_dft(&self, dims: Dims, x: &mut [C32], dir: Dir) -> Result<()> {
        let shape = [x.len() / voxels(dims).max(1), dims[0], dims[1], dims[2]];
        let t = threads_for(32 * x.len(), self.threads);
        transform_threads(None, x, &shape, &[1, 2, 3], dir, Conv::Plain, t)
    }

    fn update(&self, y: &mut CpuVector, f: impl Fn(usize, usize, C32) -> C32 + Sync) -> Result<()> {
        let y = y.get_mut()?;
        let n = self.per_item(y.len())?;
        self.each(y, |i, at, chunk| {
            for (k, v) in chunk.iter_mut().enumerate() {
                *v = f(i, at + k - i * n, *v);
            }
        })
    }
}

impl Ops for CpuSpace<'_> {
    fn remap(
        &self,
        mode: Remap,
        from: Dims,
        to: Dims,
        x: &CpuVector,
        y: &mut CpuVector,
    ) -> Result<()> {
        let (n, m) = (voxels(from), voxels(to));
        let x = x.get();
        same("volumes", self.per_item(x.len())?, n)?;
        self.elements(y, |i, v| {
            let q = [v / (to[1] * to[2]), v / to[2] % to[1], v % to[2]];
            let p = [0, 1, 2].map(|a| index(mode, a, from, q[a]));
            match p {
                [Some(z), Some(y), Some(c)] => x[i * n + (z * from[1] + y) * from[2] + c],
                _ => C32::default(),
            }
        })?;
        same("volume", self.per_item(y.get().len())?, m)
    }

    fn pixel(&self, op: Pixel<Self>, x: &CpuVector, y: &mut CpuVector) -> Result<()> {
        let x = x.get();
        let n = self.per_item(y.get().len())?;
        let at = |i: usize, v: usize| x[i * n + v];
        match op {
            Pixel::Real => self.elements(y, |i, v| C32::new(at(i, v).re, 0.0)),
            Pixel::Imag => self.elements(y, |i, v| C32::new(at(i, v).im, 0.0)),
            Pixel::Phasor(k) => self.elements(y, |i, v| {
                let (sin, cos) = (k * f64::from(at(i, v).re)).sin_cos();
                C32::new(cos as f32, sin as f32)
            }),
            Pixel::Outside(w, lead, plane) => {
                let w = w.get();
                self.elements(y, |i, v| {
                    let p = lead.at(i, v / plane) * plane + v % plane;
                    if w[p] == 0.0 {
                        at(i, v)
                    } else {
                        C32::default()
                    }
                })
            }
            Pixel::Zero => self.elements(y, |i, v| {
                C32::new(f32::from(u8::from(at(i, v) == C32::default())), 0.0)
            }),
            Pixel::Set(c) => self.elements(y, |i, _| C32::new(c.at(i) as f32, 0.0)),
        }
    }

    fn kernel(&self, dims: Dims, kind: &Kernel) -> Result<Self::Weights> {
        self.weights(&kernels::host(dims, kind, self.threads)?)
    }

    fn ball(
        &self,
        d: Dims,
        (members, _, _): (&[usize], [f64; 3], usize),
        _: &mut CpuVector,
    ) -> Result<Self::Weights> {
        let mut k = vec![C32::default(); voxels(d)];
        let value = (1.0 / members.len() as f64) as f32;
        members.iter().for_each(|&i| k[i].re = value);
        // Three axes without a batch one: the faster form for a single volume.
        transform_inplace(&mut k, &d, &[0, 1, 2], Dir::Forward, Conv::Plain)?;
        self.weights(&k.iter().map(|v| v.re).collect::<Vec<_>>())
    }

    fn spectrum(&self, dims: Dims, x: &mut CpuVector) -> Result<()> {
        self.volume_dft(dims, x.get_mut()?, Dir::Forward)
    }

    fn weigh_back(&self, dims: Dims, w: &CpuWeights, x: &mut CpuVector) -> Result<()> {
        let (n, w) = (voxels(dims), w.get());
        let x = x.get_mut()?;
        same("filter", w.len(), n)?;
        same("volumes", x.len() % n.max(1), 0)?;
        let t = threads_for(32 * x.len(), self.threads);
        let planes: Vec<_> = x.chunks_mut(n).collect();
        try_for_each_owned(planes, t, |v| {
            v.iter_mut().zip(w).for_each(|(v, &w)| *v *= w);
            Ok::<_, crate::core::error::Error>(())
        })?;
        self.volume_dft(dims, x, Dir::Inverse)
    }

    fn wrapped_arg(&self, z: &CpuVector, phi: &mut CpuVector) -> Result<()> {
        let z = z.get();
        let n = self.per_item(z.len())?;
        self.elements(phi, |i, v| lattice::held(wrap(arg(z[i * n + v]))))
    }

    fn wrapped_div(&self, dims: Dims, phi: &CpuVector, y: &mut CpuVector) -> Result<()> {
        lattice::wrapped_div(self, dims, phi.get(), y.get_mut()?)
    }

    fn residues(&self, dims: Dims, phi: &CpuVector, y: &mut CpuVector) -> Result<()> {
        lattice::residues(self, dims, phi.get(), y.get_mut()?)
    }

    fn lap_phase(&self, z: &CpuVector, l: &CpuVector, y: &mut CpuVector) -> Result<()> {
        let (z, l) = (z.get(), l.get());
        let n = self.per_item(z.len())?;
        self.elements(y, |i, v| {
            let (z, l) = (z[i * n + v], l[i * n + v]);
            let size = f64::from(z.re).hypot(f64::from(z.im));
            let im = f64::from(l.im) * f64::from(z.re) - f64::from(l.re) * f64::from(z.im);
            C32::new(if size > 0.0 { (im / size) as f32 } else { 0.0 }, 0.0)
        })
    }

    fn mismatch(&self, z: &CpuVector, theta: &CpuVector, y: &mut CpuVector) -> Result<()> {
        let (z, t) = (z.get(), theta.get());
        let n = self.per_item(z.len())?;
        self.elements(y, |i, v| {
            let (sin, cos) = (arg(z[i * n + v]) - f64::from(t[i * n + v].re)).sin_cos();
            C32::new(cos as f32, sin as f32)
        })
    }

    fn congruent(
        &self,
        z: &CpuVector,
        (re, im): (&CpuScalars, &CpuScalars),
        theta: &mut CpuVector,
    ) -> Result<()> {
        let z = z.get();
        let n = self.per_item(z.len())?;
        let offset: Vec<f64> = (0..self.items())
            .map(|i| im.at(i).atan2(re.at(i)))
            .collect();
        self.update(theta, |i, v, t| {
            let phi = arg(z[i * n + v]);
            let turns = ((f64::from(t.re) + offset[i] - phi) / (2.0 * PI)).round_ties_even();
            C32::new((phi + 2.0 * PI * turns) as f32, 0.0)
        })
    }

    fn pack(&self, field: &CpuVector, left: &CpuVector, y: &mut CpuVector) -> Result<()> {
        let (f, l) = (field.get(), left.get());
        let n = self.per_item(f.len())?;
        self.elements(y, |i, v| {
            let (f, l) = (f[i * n + v].re, l[i * n + v].re);
            C32::new(f * l, l)
        })
    }

    fn vsharp_step(
        &self,
        conv: &CpuVector,
        field: &CpuVector,
        left: &mut CpuVector,
        local: &mut CpuVector,
        inside: f64,
    ) -> Result<()> {
        let (left, local) = (left.get_mut()?, local.get_mut()?);
        lattice::vsharp(self, (conv.get(), field.get()), left, local, inside)
    }

    fn moments(
        &self,
        dims: Dims,
        terms: &[Exps],
        (w, lead): (&CpuWeights, Lead),
        x: &CpuVector,
        (g, c): (&[Vec<CpuScalars>], &[CpuScalars]),
    ) -> Result<()> {
        let data = cpu_moments::Data {
            dims,
            w: w.get(),
            lead,
            x: x.get(),
            items: self.items(),
            threads: self.threads,
        };
        for (item, sums) in cpu_moments::sums(&data, terms)?.into_iter().enumerate() {
            let out = g.iter().flatten().chain(c);
            out.zip(sums).for_each(|(o, v)| o.put(item, v));
        }
        Ok(())
    }

    fn gather(&self, scalars: &[&CpuScalars]) -> Result<Option<Vec<f64>>> {
        Ok(Some(scalars.iter().flat_map(|s| s.get()).collect()))
    }

    fn put(&self, values: &[f64], out: &CpuScalars) -> Result<()> {
        values.iter().enumerate().for_each(|(i, &v)| out.put(i, v));
        Ok(())
    }

    fn add_monomial(
        &self,
        dims: Dims,
        e: Exps,
        c: Coef<CpuScalars>,
        x: &mut CpuVector,
    ) -> Result<()> {
        let [z, y, w] = powers(dims, e);
        let plane = dims[1] * dims[2];
        self.update(x, |i, v, a| {
            let m = z[v / plane] * y[v / dims[2] % dims[1]] * w[v % dims[2]];
            C32::new(a.re + (c.at(i) * m) as f32, a.im)
        })
    }
}

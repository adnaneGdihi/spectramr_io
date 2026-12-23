//! [`Ops`] on host slices; `field.cu` holds the same arithmetic.

use super::{Coef, Dims, Exps, Ops, Pixel, Remap, voxels};
use crate::core::error::Result;
use crate::core::scoped_par::{threads_for, try_for_each_owned};
use crate::kernels::fft::{Conv, Dir, transform_threads};
use crate::solvers::space::{C32, Lead, Space};
use crate::solvers::space_cpu::{CpuScalars, CpuSpace, CpuVector, CpuWeights, same};
use std::f64::consts::PI;

#[path = "cpu_lattice.rs"]
mod lattice;

/// The source index of destination index `q` of one axis, none where it pads.
fn index(mode: Remap, a: usize, from: Dims, q: usize) -> Option<usize> {
    let n = from[a];
    match mode {
        Remap::Mirror => Some(q.min(2 * n - 1 - q)),
        Remap::Pad(pad) => q.checked_sub(pad[a]).filter(|&p| p < n),
        Remap::Crop(pad) => Some(q + pad[a]),
    }
}

fn wrap(v: f64) -> f64 {
    v - 2.0 * PI * ((v + PI) / (2.0 * PI)).floor()
}

fn arg(z: C32) -> f64 {
    f64::from(z.im).atan2(f64::from(z.re))
}

fn coord(q: usize, n: usize) -> f64 {
    if n < 2 {
        -1.0
    } else {
        -1.0 + 2.0 * q as f64 / (n - 1) as f64
    }
}

fn monomial(d: Dims, e: Exps, v: usize) -> f64 {
    let q = [v / (d[1] * d[2]), v / d[2] % d[1], v % d[2]];
    (0..3)
        .map(|a| coord(q[a], d[a]).powi(e[a] as i32))
        .product()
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

    fn host_threads(&self) -> Option<usize> {
        Some(self.threads)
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

    fn moment(
        &self,
        dims: Dims,
        (p, q): (Exps, Exps),
        (w, lead): (&CpuWeights, Lead),
        x: Option<&CpuVector>,
        out: &CpuScalars,
    ) -> Result<()> {
        let (w, x) = (w.get(), x.map(CpuVector::get));
        let (n, plane) = (voxels(dims), dims[1] * dims[2]);
        self.reduce(n * self.items(), out, |r| {
            let item = r.start / n;
            r.map(|e| {
                let v = e - item * n;
                let root = f64::from(w[lead.at(item, v / plane) * plane + v % plane]);
                let value = x.map_or(1.0, |x| f64::from(x[e].re));
                root * root * monomial(dims, p, v) * monomial(dims, q, v) * value
            })
            .sum()
        })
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
        self.update(x, |i, v, a| {
            C32::new(a.re + (c.at(i) * monomial(dims, e, v)) as f32, a.im)
        })
    }
}

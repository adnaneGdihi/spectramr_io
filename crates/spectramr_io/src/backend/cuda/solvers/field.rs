//! The device half of `solvers/field`: its operations and the kernels of `field.cu`. The volume
//! filter is one in-place 3-D cuFFT pair with `sv_weigh` between.

use super::{Arg, CudaSpace, DevScalars, DevVector, DevWeights, Module, coef, lead, same, u};
use crate::backend::cuda::runtime::plan;
use crate::core::error::Result;
use crate::solvers::field::kernels::{self, Kernel};
use crate::solvers::field::products;
use crate::solvers::field::{Dims, Exps, Ops, Pixel, Remap};
use crate::solvers::space::{Coils, Grid, Lead};

/// The sums of one row: 7 powers of `w r^2` and 7 of `w r^2 x`.
const ROW_SUMS: u32 = 14;

static MODULE: Module = Module {
    name: "solvers_field.cu",
    source: concat!(
        include_str!("../runtime/fconst.cuh"),
        include_str!("../runtime/reduce.cuh"),
        include_str!("common.cuh"),
        include_str!("field.cu")
    ),
    kernels: &[
        "sf_remap",
        "sf_pixel",
        "sf_arg_wrapped",
        "sf_div",
        "sf_residues",
        "sf_lap",
        "sf_mismatch",
        "sf_congruent",
        "sf_vsharp",
        "sf_pack",
        "sf_moment_rows",
        "sf_moment_planes",
        "sf_moment_totals",
        "sf_add_monomial",
        "sf_kernel",
        "sf_ball",
        "sf_real",
    ],
};

fn voxels(d: Dims) -> usize {
    d[0] * d[1] * d[2]
}

/// Three `u32` arguments.
fn triple(d: [usize; 3]) -> [Arg; 3] {
    [u(d[0]), u(d[1]), u(d[2])]
}

impl CudaSpace {
    /// The unnormalised 3-D DFT of every item's volume in place.
    fn volume_dft(&self, d: Dims, x: u64, inverse: bool) -> Result<()> {
        let dims: &[usize] = if d[0] == 1 { &d[1..] } else { &d };
        let Some(l) = &self.l else {
            return self.fft_room(dims, self.items);
        };
        let work = self.library_work();
        plan::fftn(l, self.ordinal, dims, self.items, (x, x), work, inverse)
    }

    /// Runs `name` of this lane over `n` elements of every item.
    fn each(&self, name: &str, n: usize, args: &mut [Arg]) -> Result<()> {
        self.run_in(&MODULE, name, (n, self.items), args)
    }
}

impl Ops for CudaSpace {
    fn remap(
        &self,
        mode: Remap,
        from: Dims,
        to: Dims,
        x: &DevVector,
        y: &mut DevVector,
    ) -> Result<()> {
        let (m, n) = (voxels(from), voxels(to));
        same("volumes", x.len, self.items * m)?;
        same("volumes", y.len, self.items * n)?;
        let (mode, pad) = match mode {
            Remap::Mirror => (0, [0; 3]),
            Remap::Pad(pad) => (1, pad),
            Remap::Crop(pad) => (2, pad),
        };
        let ([fd, fh, fw], [pd, ph, pw]) = (triple(from), triple(pad));
        let mut a = [
            Arg::P(x.ptr),
            Arg::P(y.ptr),
            Arg::U(mode),
            fd,
            fh,
            fw,
            u(to[1]),
            u(to[2]),
            pd,
            ph,
            pw,
            Arg::L(m as u64),
            Arg::L(n as u64),
            u(self.items),
        ];
        self.each("sf_remap", n, &mut a)
    }

    fn pixel(&self, op: Pixel<Self>, x: &DevVector, y: &mut DevVector) -> Result<()> {
        let n = self.per_item(y.len)?;
        let none = DevScalars { ptr: 0 };
        let (mut w, mut l, mut plane, mut c) = (0, Lead::ONE, 1, None);
        let mode = match op {
            Pixel::Real => 0,
            Pixel::Imag => 1,
            Pixel::Phasor(k) => {
                c = Some((None, k));
                2
            }
            Pixel::Outside(weights, lead, size) => {
                (w, l, plane) = (weights.ptr, lead, size);
                3
            }
            Pixel::Set(v) => {
                c = Some((v.s, v.k));
                4
            }
            Pixel::Zero => 5,
        };
        let (s, k) = c.unwrap_or((Some(&none), 0.0));
        // `set` reads no source.
        if mode != 4 {
            same("pixels", x.len, y.len)?;
        }
        let [li, lf] = lead(l);
        let mut a = [
            Arg::U(mode),
            Arg::P(x.ptr),
            Arg::P(y.ptr),
            Arg::P(w),
            li,
            lf,
            Arg::L(plane as u64),
            Arg::P(s.map_or(0, |s| s.ptr)),
            Arg::D(k),
            Arg::L(n as u64),
            u(self.items),
        ];
        self.each("sf_pixel", n, &mut a)
    }

    fn kernel(&self, d: Dims, kind: &Kernel) -> Result<DevWeights> {
        let n = voxels(d);
        let zero = ([1.0; 3], [0.0; 3]);
        let (mode, (voxel, b), k, clip) = match *kind {
            Kernel::MinusDifferences => (0, zero, 0.0, false),
            Kernel::MinusInverse => (1, zero, 0.0, false),
            Kernel::Inverse => (2, zero, 0.0, false),
            Kernel::Dipole { voxel, b } => (3, (voxel, b), 0.0, false),
            Kernel::Truncated {
                voxel,
                b,
                threshold,
                clip,
            } => (4, (voxel, b), threshold, clip),
            Kernel::L2 { voxel, b, beta } => (5, (voxel, b), beta, false),
        };
        let tables = [kernels::terms(d), kernels::freqs(d, voxel)];
        let at = self.tables(&tables.concat().concat())?;
        let out = self.weights_of(n)?;
        let [dd, dh, dw] = triple(d);
        let [b0, b1, b2] = b.map(Arg::D);
        let mut a = [
            Arg::U(mode),
            Arg::P(at),
            dd,
            dh,
            dw,
            b0,
            b1,
            b2,
            Arg::U(kernels::tilted(b).into()),
            Arg::D(k),
            Arg::U(clip.into()),
            Arg::P(out.ptr),
            Arg::L(n as u64),
        ];
        self.run_in(&MODULE, "sf_kernel", (n, 1), &mut a)?;
        Ok(out)
    }

    fn ball(
        &self,
        d: Dims,
        (members, voxel, r): (&[usize], [f64; 3], usize),
        scratch: &mut DevVector,
    ) -> Result<DevWeights> {
        let n = voxels(d);
        same("volumes", scratch.len, self.items * n)?;
        // The squared distance along each axis, infinite beyond the radius.
        let squared = [0, 1, 2].map(|a| {
            let side = |i: usize| i.min(d[a] - i) as f64 * voxel[a];
            (0..d[a])
                .map(|i| {
                    let v = side(i);
                    if v * v <= (r * r) as f64 + 1e-6 {
                        v * v
                    } else {
                        f64::INFINITY
                    }
                })
                .collect::<Vec<_>>()
        });
        let at = self.tables(&squared.concat())?;
        let out = self.weights_of(n)?;
        let [dd, dh, dw] = triple(d);
        let mut a = [
            Arg::P(at),
            dd,
            dh,
            dw,
            Arg::D((r * r) as f64 + 1e-6),
            Arg::D(1.0 / members.len() as f64),
            Arg::P(scratch.ptr),
            Arg::L(n as u64),
        ];
        self.run_in(&MODULE, "sf_ball", (n, 1), &mut a)?;
        match &self.l {
            Some(l) => {
                let io = (scratch.ptr, scratch.ptr);
                plan::fftn(l, self.ordinal, &d, 1, io, self.library_work(), false)?
            }
            None => self.fft_room(&d, 1)?,
        }
        let mut a = [Arg::P(scratch.ptr), Arg::P(out.ptr), Arg::L(n as u64)];
        self.run_in(&MODULE, "sf_real", (n, 1), &mut a)?;
        Ok(out)
    }

    fn spectrum(&self, d: Dims, x: &mut DevVector) -> Result<()> {
        same("volumes", x.len, self.items * voxels(d))?;
        self.volume_dft(d, x.ptr, false)
    }

    fn weigh_back(&self, d: Dims, w: &DevWeights, x: &mut DevVector) -> Result<()> {
        let n = voxels(d);
        same("volumes", x.len, self.items * n)?;
        let c = Coils {
            grid: Grid {
                items: self.items,
                frames: d[0],
                h: d[1],
                w: d[2],
            },
            sets: 1,
            coils: 1,
            maps: Lead::ONE,
        };
        let shared = Lead {
            items: 1,
            frames: d[0],
        };
        self.weigh_by(&c, (w, shared), (1.0 / n as f64) as f32, x)?;
        self.volume_dft(d, x.ptr, true)
    }

    fn wrapped_arg(&self, z: &DevVector, phi: &mut DevVector) -> Result<()> {
        same("pixels", z.len, phi.len)?;
        let n = self.per_item(z.len)?;
        let mut a = [
            Arg::P(z.ptr),
            Arg::P(phi.ptr),
            Arg::L(n as u64),
            u(self.items),
        ];
        self.each("sf_arg_wrapped", n, &mut a)
    }

    fn wrapped_div(&self, d: Dims, phi: &DevVector, y: &mut DevVector) -> Result<()> {
        self.lattice("sf_div", d, phi, y)
    }

    fn residues(&self, d: Dims, phi: &DevVector, y: &mut DevVector) -> Result<()> {
        self.lattice("sf_residues", d, phi, y)
    }

    fn lap_phase(&self, z: &DevVector, l: &DevVector, y: &mut DevVector) -> Result<()> {
        self.triad("sf_lap", z, l, y)
    }

    fn mismatch(&self, z: &DevVector, theta: &DevVector, y: &mut DevVector) -> Result<()> {
        self.triad("sf_mismatch", z, theta, y)
    }

    fn congruent(
        &self,
        z: &DevVector,
        (re, im): (&DevScalars, &DevScalars),
        theta: &mut DevVector,
    ) -> Result<()> {
        same("pixels", z.len, theta.len)?;
        let n = self.per_item(z.len)?;
        let mut a = [
            Arg::P(z.ptr),
            Arg::P(re.ptr),
            Arg::P(im.ptr),
            Arg::P(theta.ptr),
            Arg::L(n as u64),
            u(self.items),
        ];
        self.each("sf_congruent", n, &mut a)
    }

    fn pack(&self, field: &DevVector, left: &DevVector, y: &mut DevVector) -> Result<()> {
        self.triad("sf_pack", field, left, y)
    }

    fn vsharp_step(
        &self,
        conv: &DevVector,
        field: &DevVector,
        left: &mut DevVector,
        local: &mut DevVector,
        inside: f64,
    ) -> Result<()> {
        for v in [field, &*left, &*local] {
            same("volumes", conv.len, v.len)?;
        }
        let n = self.per_item(conv.len)?;
        let mut a = [
            Arg::P(conv.ptr),
            Arg::P(field.ptr),
            Arg::P(left.ptr),
            Arg::P(local.ptr),
            Arg::D(inside),
            Arg::L(n as u64),
            u(self.items),
        ];
        self.each("sf_vsharp", n, &mut a)
    }

    fn moments(
        &self,
        d: Dims,
        terms: &[Exps],
        (w, l): (&DevWeights, Lead),
        x: &DevVector,
        (g, c): (&[Vec<DevScalars>], &[DevScalars]),
    ) -> Result<()> {
        let n = voxels(d);
        same("weights", w.len, l.items * l.frames * d[1] * d[2])?;
        same("volumes", x.len, self.items * n)?;
        // Sums along each row, then over the rows of each plane, then over the planes: the host's
        // order (`solvers/field/cpu_moments.rs`).
        let (distinct, of) = products(terms);
        let exps: Vec<u32> = (distinct.iter().map(|m| [m[0], m[1], m[2], 0]))
            .chain(terms.iter().map(|m| [m[0], m[1], m[2], ROW_SUMS / 2]))
            .flatten()
            .collect();
        let (planes, count) = (d[0], distinct.len() + terms.len());
        let order = terms.iter().flatten().copied().max().unwrap_or(0);
        let outputs: Vec<u64> = g.iter().flatten().chain(c).map(|s| s.ptr).collect();
        same("moments", outputs.len(), of.len() + terms.len())?;
        let targets: Vec<u64> = (outputs.iter())
            .zip(of.iter().copied().chain(distinct.len()..count))
            .flat_map(|(&at, m)| [at, m as u64])
            .collect();

        let rows = self.take(8 * self.items * planes * d[1] * ROW_SUMS as usize)?;
        let sums = self.take(8 * self.items * planes * count)?;
        let table = self.take(4 * exps.len())?;
        let into = self.take(8 * targets.len())?;
        if let Some(l) = &self.l {
            l.upload(table, &exps)?;
            l.upload(into, &targets)?;
        }
        let [li, lf] = lead(l);
        let [dd, dh, dw] = triple(d);
        let mut a = [
            Arg::P(w.ptr),
            li,
            lf,
            Arg::P(x.ptr),
            dd,
            dh,
            dw,
            Arg::U(2 * order + 1),
            u(self.items),
            Arg::P(rows),
        ];
        self.each("sf_moment_rows", planes * d[1], &mut a)?;
        let [dd, dh, _] = triple(d);
        let mut a = [
            Arg::P(rows),
            Arg::P(table),
            u(count),
            dd,
            dh,
            u(self.items),
            Arg::P(sums),
        ];
        self.each("sf_moment_planes", planes * count, &mut a)?;
        let [dd, _, _] = triple(d);
        let mut a = [
            Arg::P(sums),
            Arg::P(into),
            u(outputs.len()),
            u(count),
            dd,
            u(self.items),
        ];
        self.each("sf_moment_totals", outputs.len(), &mut a)
    }

    fn gather(&self, scalars: &[&DevScalars]) -> Result<Option<Vec<f64>>> {
        let (bytes, n) = (8 * self.items, self.items * scalars.len());
        let at = self.take(8 * n)?;
        let Some(l) = &self.l else {
            return Ok(None);
        };
        // Device copies are queued; only the read waits.
        for (i, s) in scalars.iter().enumerate() {
            l.copy(at + (i * bytes) as u64, s.ptr, bytes)?;
        }
        l.read(at, n).map(Some)
    }

    fn put(&self, values: &[f64], out: &DevScalars) -> Result<()> {
        same("items", values.len(), self.items)?;
        match &self.l {
            Some(l) => l.upload(out.ptr, values),
            None => Ok(()),
        }
    }

    fn add_monomial(
        &self,
        d: Dims,
        e: Exps,
        c: crate::solvers::space::Coef<DevScalars>,
        x: &mut DevVector,
    ) -> Result<()> {
        let n = voxels(d);
        same("volumes", x.len, self.items * n)?;
        let [s, k] = coef(c);
        let [dd, dh, dw] = triple(d);
        let [a, b, cc] = e.map(Arg::U);
        let mut args = [
            s,
            k,
            Arg::P(x.ptr),
            dd,
            dh,
            dw,
            a,
            b,
            cc,
            Arg::L(n as u64),
            u(self.items),
        ];
        self.each("sf_add_monomial", n, &mut args)
    }
}

impl CudaSpace {
    /// Small host tables of a kernel on the device.
    fn tables(&self, values: &[f64]) -> Result<u64> {
        let at = self.take(8 * values.len())?;
        if let Some(l) = &self.l {
            l.upload(at, values)?;
        }
        Ok(at)
    }

    fn lattice(&self, name: &str, d: Dims, z: &DevVector, y: &mut DevVector) -> Result<()> {
        let n = voxels(d);
        same("volumes", z.len, self.items * n)?;
        same("volumes", y.len, z.len)?;
        let [dd, dh, dw] = triple(d);
        let mut a = [
            Arg::P(z.ptr),
            Arg::P(y.ptr),
            dd,
            dh,
            dw,
            Arg::L(n as u64),
            u(self.items),
        ];
        self.each(name, n, &mut a)
    }

    fn triad(&self, name: &str, a: &DevVector, b: &DevVector, y: &mut DevVector) -> Result<()> {
        same("pixels", a.len, y.len)?;
        same("pixels", b.len, y.len)?;
        let n = self.per_item(y.len)?;
        let mut args = [
            Arg::P(a.ptr),
            Arg::P(b.ptr),
            Arg::P(y.ptr),
            Arg::L(n as u64),
            u(self.items),
        ];
        self.each(name, n, &mut args)
    }
}

/// Every `Module` of this file, for the compile gate.
#[cfg(test)]
pub(super) const MODULES: &[&super::Module] = &[&MODULE];

/// How close each method of the lane is to the host, with the test that holds it there.
#[cfg(test)]
pub(super) const PRECISION: &[super::Row] = {
    use crate::backend::cuda::precision_tests::Class::RelPeak;
    const T: &str = "test_solvers_field_cuda.py";
    &[
        ("solver:qsm_tkd", RelPeak(5e-5), T),
        ("solver:qsm_l2", RelPeak(5e-5), T),
        ("solver:qsm_tv", RelPeak(1e-3), "test_solvers_phase2.py"),
        ("solver:medi", RelPeak(1e-3), "test_solvers_phase2.py"),
        (
            "solver:b0_tikhonov",
            RelPeak(1e-3),
            "test_solvers_phase2.py",
        ),
        ("solver:unwrap_ls", RelPeak(5e-5), T),
        ("solver:unwrap_ls_3d", RelPeak(5e-5), T),
        ("solver:pc_unwrap", RelPeak(5e-5), T),
        ("solver:pdf", RelPeak(5e-5), T),
        ("solver:vsharp", RelPeak(5e-5), T),
        ("solver:pc_background", RelPeak(5e-5), T),
        ("solver:pc_background_3d", RelPeak(5e-5), T),
    ]
};

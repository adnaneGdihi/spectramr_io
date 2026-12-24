//! [`Space`] for [`CudaSpace`]: each operation checks its lengths and enqueues one or two kernels.

use super::{Arg, CudaSpace, DevScalars, DevVector, DevWeights, coef, lead, same, u};
use crate::core::error::Result;
use crate::kernels::wavelet::Bank;
use crate::rng::Stream;
use crate::solvers::space::{Coef, Coils, Corner, Lead, Norm, Op, Space, apart, num};

type S<'a> = Coef<'a, DevScalars>;

impl Space for CudaSpace {
    type Vector = DevVector;
    type Scalars = DevScalars;
    type Weights = DevWeights;

    const HOST: bool = false;

    fn items(&self) -> usize {
        self.items
    }

    fn vector(&self, n: usize) -> Result<DevVector> {
        let len = self.items * n;
        let mut v = DevVector {
            ptr: self.take(8 * len)?,
            len,
        };
        self.zero(&mut v)?;
        Ok(v)
    }

    fn scalars(&self, v: f64) -> Result<DevScalars> {
        let s = DevScalars {
            ptr: self.take(8 * self.items)?,
        };
        self.map(Op::Add, num(v), num(0.0), &s)?;
        Ok(s)
    }

    fn fill_scalars(&self, s: &DevScalars, values: &[f64]) -> Result<()> {
        same("scalars", values.len(), self.items)?;
        match &self.l {
            Some(l) => l.upload(s.ptr, values),
            None => Ok(()),
        }
    }

    fn weights(&self, values: &[f32]) -> Result<DevWeights> {
        let w = self.weights_of(values.len())?;
        if let Some(l) = &self.l {
            l.upload(w.ptr, values)?;
        }
        Ok(w)
    }

    fn zero(&self, x: &mut DevVector) -> Result<()> {
        match &self.l {
            Some(l) if x.len > 0 => l.zero(x.ptr, 8 * x.len),
            _ => Ok(()),
        }
    }

    fn copy(&self, x: &DevVector, y: &mut DevVector) -> Result<()> {
        same("copy", x.len, y.len)?;
        match &self.l {
            Some(l) if x.len > 0 => l.copy(y.ptr, x.ptr, 8 * x.len),
            _ => Ok(()),
        }
    }

    fn axpby(&self, a: S, x: &DevVector, b: S, y: &mut DevVector) -> Result<()> {
        same("axpby", x.len, y.len)?;
        let n = self.per_item(x.len)?;
        self.sum(a, x.ptr, b, y.ptr, y.ptr, n)
    }

    fn axpbz(&self, a: S, x: &DevVector, b: S, z: &DevVector, y: &mut DevVector) -> Result<()> {
        same("axpbz", x.len, y.len)?;
        same("axpbz", z.len, y.len)?;
        self.sum(a, x.ptr, b, z.ptr, y.ptr, self.per_item(x.len)?)
    }

    fn scale(&self, a: S, x: &mut DevVector) -> Result<()> {
        let n = self.per_item(x.len)?;
        let [s, k] = coef(a);
        let mut a = [s, k, Arg::P(x.ptr), Arg::L(n as u64), u(self.items)];
        self.run("sv_scale", (n, self.items), &mut a)
    }

    fn extrapolate(
        &self,
        new: &DevVector,
        old: &DevVector,
        m: S,
        out: &mut DevVector,
    ) -> Result<()> {
        same("extrapolate", new.len, out.len)?;
        same("extrapolate", old.len, out.len)?;
        let n = self.per_item(out.len)?;
        let [s, k] = coef(m);
        let (p, q, o) = (Arg::P(new.ptr), Arg::P(old.ptr), Arg::P(out.ptr));
        let mut a = [p, q, s, k, o, Arg::L(n as u64), u(self.items)];
        self.run("sv_extra", (n, self.items), &mut a)
    }

    fn blank(&self, keep: &DevScalars, x: &mut DevVector) -> Result<()> {
        let n = self.per_item(x.len)?;
        let mut a = [
            Arg::P(keep.ptr),
            Arg::P(x.ptr),
            Arg::L(n as u64),
            u(self.items),
        ];
        self.run("sv_blank", (n, self.items), &mut a)
    }

    fn hold(&self, active: &DevScalars, old: &DevVector, x: &mut DevVector) -> Result<()> {
        same("hold", old.len, x.len)?;
        let n = self.per_item(x.len)?;
        let (a, o, x) = (Arg::P(active.ptr), Arg::P(old.ptr), Arg::P(x.ptr));
        let mut a = [a, o, x, Arg::L(n as u64), u(self.items)];
        self.run("sv_hold", (n, self.items), &mut a)
    }

    fn soft(&self, t: S, plane: (usize, usize), corner: Corner, x: &mut DevVector) -> Result<()> {
        self.shrink((t, false), plane, corner, x)
    }

    fn clip(&self, r: S, plane: (usize, usize), corner: Corner, x: &mut DevVector) -> Result<()> {
        self.shrink((r, true), plane, corner, x)
    }

    fn noise(&self, seed: u64, x: &mut DevVector) -> Result<()> {
        let n = self.per_item(x.len)?;
        let Some(l) = &self.l else {
            return Ok(());
        };
        if n == 0 {
            return Ok(());
        }
        let mut draw = vec![0f32; 2 * n];
        Stream::from_owner_seed(seed).fill_normal_f32(0, &mut draw)?;
        l.upload(x.ptr, &draw)?;
        (1..self.items).try_for_each(|i| l.copy(x.ptr + (8 * n * i) as u64, x.ptr, 8 * n))
    }

    fn dot(&self, x: &DevVector, y: &DevVector, out: &DevScalars) -> Result<()> {
        same("dot", x.len, y.len)?;
        let n = self.per_item(x.len)?;
        let a = [
            Arg::P(x.ptr),
            Arg::P(y.ptr),
            Arg::L(n as u64),
            u(self.items),
        ];
        self.reduce("sv_dot", n, false, &a, out)
    }

    fn relax(
        &self,
        step: &DevScalars,
        z: &DevVector,
        b: &DevVector,
        v: &mut DevVector,
    ) -> Result<()> {
        same("relax", z.len, v.len)?;
        same("relax", b.len, v.len)?;
        let n = self.per_item(v.len)?;
        let [s, z, b, v] = [step.ptr, z.ptr, b.ptr, v.ptr].map(Arg::P);
        let mut a = [s, z, b, v, Arg::L(n as u64), u(self.items)];
        self.run("sv_relax", (n, self.items), &mut a)
    }

    fn dot_diff(
        &self,
        (a, b): (&DevVector, &DevVector),
        (c, d): (&DevVector, &DevVector),
        out: &DevScalars,
    ) -> Result<()> {
        for v in [b, c, d] {
            same("dot_diff", a.len, v.len)?;
        }
        let n = self.per_item(a.len)?;
        let [a, b, c, d] = [a, b, c, d].map(|v| Arg::P(v.ptr));
        let args = [a, b, c, d, Arg::L(n as u64), u(self.items)];
        self.reduce("sv_diff", n, false, &args, out)
    }

    fn measure(
        &self,
        norm: Norm,
        (h, w): (usize, usize),
        corner: Corner,
        x: &DevVector,
        out: &DevScalars,
    ) -> Result<()> {
        same("planes", x.len % (h * w).max(1), 0)?;
        let n = self.per_item(x.len)?;
        let a = [
            Arg::P(x.ptr),
            Arg::U(norm as u32),
            u(h),
            u(w),
            u(corner.0),
            u(corner.1),
            Arg::L(n as u64),
            u(self.items),
        ];
        self.reduce("sv_norm", n, norm == Norm::Peak, &a, out)
    }

    fn map(&self, op: Op, a: S, b: S, out: &DevScalars) -> Result<()> {
        let ([sa, ka], [sb, kb]) = (coef(a), coef(b));
        let o = Arg::P(out.ptr);
        let mut a = [Arg::U(op as u32), sa, ka, sb, kb, o, u(self.items)];
        self.run("sv_map", (self.items, 1), &mut a)
    }

    fn read(&self, s: &DevScalars) -> Result<Option<Vec<f64>>> {
        match &self.l {
            Some(l) => l.read(s.ptr, self.items).map(Some),
            None => Ok(None),
        }
    }

    fn fft2c(
        &self,
        plane: (usize, usize),
        inverse: bool,
        x: &mut DevVector,
        tmp: &mut DevVector,
    ) -> Result<()> {
        self.centred(plane, inverse, x, tmp)
    }

    fn filter(&self, c: &Coils, w: (&DevWeights, Lead), y: &mut DevVector) -> Result<()> {
        let (plane, planes) = ((c.grid.h, c.grid.w), self.items * c.grid.frames * c.coils);
        self.dft(plane, planes, y.ptr, false)?;
        self.weigh_by(c, w, (1.0 / c.grid.plane() as f64) as f32, y)?;
        self.dft(plane, planes, y.ptr, true)
    }

    fn gram(
        &self,
        c: &Coils,
        maps: Option<&DevVector>,
        w: (&DevWeights, Lead),
        x: &DevVector,
        (y, out): (&mut DevVector, &mut DevVector),
    ) -> Result<()> {
        let parts = |y: &mut _, out: &mut _| apart(self, c, maps, w, x, (y, out));
        self.fused(c, maps, w, x, (y, out), parts)
    }

    fn dft_order(
        &self,
        (w, l): (&DevWeights, Lead),
        (h, wd): (usize, usize),
        square: bool,
    ) -> Result<DevWeights> {
        let planes = l.items * l.frames;
        same("weights", w.len, planes * h * wd)?;
        let mut out = self.weights_of(w.len)?;
        let (src, dst) = (Arg::P(w.ptr), Arg::P(out.ptr));
        let mut a = [src, dst, u(h), u(wd), Arg::U(square.into()), u(planes)];
        self.run("sv_order", (h * wd, planes), &mut a)?;
        out.gram = self.gram_plan(&out, (h, wd), planes)?.map(Box::new);
        Ok(out)
    }

    fn weigh(&self, c: &Coils, w: (&DevWeights, Lead), y: &mut DevVector) -> Result<()> {
        self.weigh_by(c, w, 1.0, y)
    }

    fn expand(&self, c: &Coils, maps: &DevVector, x: &DevVector, y: &mut DevVector) -> Result<()> {
        same("image", x.len, self.items * c.image())?;
        same("coil data", y.len, self.items * c.data())?;
        let planes = self.items * c.grid.frames * c.coils;
        self.coils("sv_expand", c, (maps, x.ptr, y.ptr), planes)
    }

    fn combine(&self, c: &Coils, maps: &DevVector, y: &DevVector, x: &mut DevVector) -> Result<()> {
        same("image", x.len, self.items * c.image())?;
        same("coil data", y.len, self.items * c.data())?;
        let planes = self.items * c.grid.frames * c.sets;
        self.coils("sv_combine", c, (maps, y.ptr, x.ptr), planes)
    }

    fn map_power(&self, c: &Coils, maps: &DevVector, out: &DevScalars) -> Result<()> {
        let hw = c.grid.plane();
        same("coil maps", maps.len, c.maps_len())?;
        let [li, lf] = lead(c.maps);
        let a = [
            Arg::P(maps.ptr),
            Arg::L(hw as u64),
            u(c.grid.frames),
            li,
            lf,
            u(c.sets),
            u(c.coils),
            u(self.items),
        ];
        self.reduce("sv_power", c.grid.n(), true, &a, out)
    }

    fn weight_peak(
        &self,
        (w, l): (&DevWeights, Lead),
        (h, wd): (usize, usize),
        out: &DevScalars,
    ) -> Result<()> {
        let n = l.frames * h * wd;
        same("weights", w.len, l.items * n)?;
        let a = [Arg::P(w.ptr), u(l.items), Arg::L(n as u64), u(self.items)];
        self.reduce("sv_wpeak", n, true, &a, out)
    }

    fn wavelet(
        &self,
        bank: &Bank,
        taps: &DevWeights,
        plane: (usize, usize),
        inverse: bool,
        x: &mut DevVector,
        tmp: &mut DevVector,
    ) -> Result<()> {
        self.levels(bank, taps, (plane, inverse), (x, tmp))
    }
}
